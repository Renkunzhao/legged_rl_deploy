#!/usr/bin/env python3
"""C++ sim2sim comparison of G1 walking policies on flat ground and the 85-node V2 trampoline.

One headless ``unitree_mujoco`` + one ``legged_rl_deploy_node`` per (policy, surface) run,
each recording its own MP4 (``--record-video``). Every run replays the same scripted
velocity sequence (physical units); stick values are converted per policy because the two
deploy configs map the stick differently (flat: stick = velocity; trampoline: scaled).

Episode: reset (hoist on) -> L2+A FixStand -> START policy -> /start_episode (hoist ramps
off over 0.5 s) -> scripted commands. Scoring is client side at 50 Hz from /sportmodestate
(IMU-site world position/velocity) and /lowstate (IMU quaternion/gyro, joint q/dq/tau_est).

Offline diagnostic only, not proof of hardware safety.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_go.msg import SportModeState
from unitree_hg.msg import LowState

BUNDLE = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("WORKSPACE", "/home/rkz/code/unitree_ws"))
sys.path.insert(0, str(WORKSPACE / "src/legged_rl_deploy/eval"))

from core.driver import ControllerDriver  # noqa: E402
from core.env import validate_simulation_environment  # noqa: E402
from core.errors import TrialFailure  # noqa: E402
from core.metrics import body_tilt, rotation  # noqa: E402
from core.node import EvaluationNode  # noqa: E402
from core.util import positive_float, utc_now  # noqa: E402

LIMITS = {"flat": ((-0.5, -0.5, -1.0), (1.0, 0.5, 1.0)), "tramp": ((-0.4, -0.3, -0.6), (0.6, 0.3, 0.6))}
POLICIES = {
    # name: (config, stick gain [vx, vy, wz] = velocity per unit stick)
    "flat": ("src/legged_rl_deploy/policies/g1/velocity/unitree_rl_mjlab/config.yaml", (1.0, 1.0, 1.0)),
    "tramp": ("src/legged_rl_deploy/policies/g1/velocity/trampoline_v2_h5/config.yaml", (0.6, 0.3, 0.6)),
}
SURFACES = {"flat": "scene_29dof.xml", "tramp": "scene_29dof_trampoline.xml"}
# (t0, t1, vx, vy, wz, label) relative to policy START; all inside both policies' ranges.
SCRIPT = [
    # Physical commands; each policy's own deploy clip limits them (trampoline policy:
    # vx [-0.4, 0.6], vy +-0.3, wz +-0.6). The flat policy ignores |cmd| below ~0.5 m/s or
    # ~1 rad/s (probed 2026-12-19), so the script uses values both policies act on.
    (0.0, 3.0, 0.0, 0.0, 0.0, "stand"),
    (3.0, 5.0, 0.6, 0.0, 0.0, "forward 0.6"),
    (5.0, 6.5, 0.0, 0.0, 0.0, "stand"),
    (6.5, 9.0, -0.5, 0.0, 0.0, "backward 0.5"),
    (9.0, 10.5, 0.0, 0.0, 0.0, "stand"),
    (10.5, 12.5, 0.0, 0.5, 0.0, "left 0.5"),
    (12.5, 14.5, 0.0, -0.5, 0.0, "right 0.5"),
    (14.5, 16.0, 0.0, 0.0, 0.0, "stand"),
    (16.0, 20.0, 0.0, 0.0, 1.0, "turn left 1.0"),
    (20.0, 24.0, 0.0, 0.0, -1.0, "turn right 1.0"),
    (24.0, 25.5, 0.0, 0.0, 0.0, "stand"),
    (25.5, 30.5, 0.6, 0.0, 1.0, "arc 0.6 + 1.0"),
    (30.5, 34.0, 0.0, 0.0, 0.0, "stand"),
]
PROBE = [
    (0.0, 3.0, 0.0, 0.0, 0.0, "stand"),
    (3.0, 5.0, 0.3, 0.0, 0.0, "forward 0.3"),
    (5.0, 7.0, -0.5, 0.0, 0.0, "backward 0.5"),
    (7.0, 9.0, 0.0, 0.5, 0.0, "left 0.5"),
    (9.0, 11.0, 0.0, -0.5, 0.0, "right 0.5"),
    (11.0, 13.5, 0.0, 0.0, 1.0, "turn left 1.0"),
    (13.5, 16.0, 0.0, 0.0, -1.0, "turn right 1.0"),
    (16.0, 18.0, 0.0, 0.0, 0.0, "stand"),
]
G1_SLOTS = list(range(29))
FALL_TILT_RAD = 1.0
FALL_Z_M = 0.35
RIM_M = 1.93


class WalkNode(EvaluationNode):
    def __init__(self, args):
        super().__init__(args.heartbeat_hz, args.status_timeout, "g1_walk_eval")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.low = self.sport = None
        self.low_at = self.sport_at = None
        self.create_subscription(LowState, "/lowstate", self._on_low, qos)
        self.create_subscription(SportModeState, "/sportmodestate", self._on_sport, qos)

    def _on_low(self, msg):
        self.low, self.low_at = msg, time.monotonic()

    def _on_sport(self, msg):
        self.sport, self.sport_at = msg, time.monotonic()

    def extra_freshness(self):
        return {"/lowstate": self.low_at, "/sportmodestate": self.sport_at}

    def sim_time(self):
        return self.sport.stamp.sec + 1e-9 * self.sport.stamp.nanosec

    def set_stick(self, lx, ly, rx):
        self.command.lx, self.command.ly, self.command.rx = float(lx), float(ly), float(rx)
        self.command.ry, self.command.keys = 0.0, 0
        if self.publishing_enabled:
            self.command_publisher.publish(self.command)


def command_at(el):
    for t0, t1, vx, vy, wz, label in SCRIPT:
        if t0 <= el < t1:
            return vx, vy, wz, label
    return 0.0, 0.0, 0.0, "stand"


def run_episode(node, driver, gains, args, rim=True):
    node.t_pre_reset = node.sim_time()
    reset = node.call_reset(args.service_timeout, base_x_offset=0.0, base_y_offset=0.0,
                            base_yaw_offset=0.0)
    node.pump(args.settle)
    driver.normalize_to_fixed_stand()
    node.pump(args.fix_stand_hold)
    driver.enter_policy()
    driver.arm_episode(reset.episode_id)
    t_start = node.sim_time()
    pos0 = np.array(node.sport.position, dtype=float)
    rows, last_t, fell, reason = [], -1.0, None, None
    duration = SCRIPT[-1][1]
    while rclpy.ok():
        node.spin_once(0.003)
        node.assert_fresh()
        t = node.sim_time()
        if t - last_t < 0.02 - 1e-6:
            continue
        last_t = t
        el = t - t_start
        vx, vy, wz, _ = command_at(el)
        clip = lambda x: max(-1.0, min(1.0, x))
        node.set_stick(clip(-vy / gains[1]), clip(vx / gains[0]), clip(-wz / gains[2]))
        low, sport = node.low, node.sport
        quat = np.array(low.imu_state.quaternion, dtype=float)
        rot = rotation(quat)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        vw = np.array(sport.velocity, dtype=float)
        vb = np.array([math.cos(yaw) * vw[0] + math.sin(yaw) * vw[1],
                       -math.sin(yaw) * vw[0] + math.cos(yaw) * vw[1]])
        gyro_z = float(rot[2] @ np.array(low.imu_state.gyroscope, dtype=float))  # world yaw rate
        pos = np.array(sport.position, dtype=float)
        tau = np.array([low.motor_state[s].tau_est for s in G1_SLOTS])
        dq = np.array([low.motor_state[s].dq for s in G1_SLOTS])
        tilt = body_tilt(quat)
        r = float(np.hypot(pos[0], pos[1]))
        g = gains
        rx_v = (max(-1, min(1, vx / g[0])) * g[0], max(-1, min(1, vy / g[1])) * g[1], max(-1, min(1, wz / g[2])) * g[2])
        lim = node.cmd_limits
        vx_r, vy_r, wz_r = (min(max(v, lo), hi) for v, lo, hi in zip(rx_v, lim[0], lim[1]))
        rows.append([el, vx_r, vy_r, wz_r, vb[0], vb[1], gyro_z, pos[0], pos[1], pos[2], vw[2], tilt, r,
                     float(np.abs(tau * dq).sum())] + tau.tolist())
        if fell is None and (tilt > FALL_TILT_RAD or pos[2] < FALL_Z_M or (rim and r > RIM_M)):
            fell, reason = el, ("off_bed" if rim and r > RIM_M else "fell")
        if el >= duration or (fell is not None and el > fell + 2.0):
            break
    node.set_stick(0, 0, 0)
    trace = np.array(rows)
    return t_start, trace, fell, reason, pos0


def summarize(trace, fell, reason):
    el = trace[:, 0]
    segs = []
    for t0, t1, vx, vy, wz, label in SCRIPT:
        m = (el >= t0 + 1.0) & (el < t1)  # skip 1 s transient
        if fell is not None:
            m &= el < fell
        if m.sum() < 5:
            segs.append({"segment": label, "valid": False})
            continue
        # error vs the command each policy actually receives (stick +-1, then its deploy clip)
        exy = np.hypot(trace[m, 4] - trace[m, 1], trace[m, 5] - trace[m, 2])
        segs.append({
            "segment": label, "cmd": [vx, vy, wz],
            "vx_mean": round(float(trace[m, 4].mean()), 3), "vy_mean": round(float(trace[m, 5].mean()), 3),
            "wz_mean": round(float(trace[m, 6].mean()), 3),
            "err_xy_mean": round(float(exy.mean()), 3),
            "err_wz_mean": round(float(np.abs(trace[m, 6] - trace[m, 3]).mean()), 3),
            "cmd_received": [round(float(trace[m, k].mean()), 3) for k in (1, 2, 3)],
            "tilt_max_deg": round(math.degrees(float(trace[m, 11].max())), 2),
            "pelvis_vz_std": round(float(trace[m, 10].std()), 3),
        })
    alive = el < fell if fell is not None else np.ones_like(el, bool)
    walk = alive & (el >= 3.0)
    tau = np.abs(trace[:, 14:])
    return {
        "fell_at_s": None if fell is None else round(fell, 2), "fail_reason": reason,
        "max_radius_m": round(float(trace[alive, 12].max()), 3),
        "final_radius_m": round(float(trace[alive, 12][-1]), 3),
        "pelvis_z_mean_m": round(float(trace[walk, 9].mean()), 3),
        "pelvis_vz_std": round(float(trace[walk, 10].std()), 3),
        "tilt_max_deg": round(math.degrees(float(trace[walk, 11].max())), 2),
        "tilt_mean_deg": round(math.degrees(float(trace[walk, 11].mean())), 2),
        "mech_power_abs_mean_W": round(float(trace[walk, 13].mean()), 1),
        "tau_peak_legs_Nm": round(float(tau[walk][:, :12].max()), 1),
        "tau_peak_knee_Nm": round(float(tau[walk][:, [3, 9]].max()), 1),
        "err_xy_mean_moving": round(float(np.mean([s["err_xy_mean"] for s in segs if s.get("valid", True) and s["segment"] != "stand"])), 3),
        "err_wz_mean_moving": round(float(np.mean([s["err_wz_mean"] for s in segs if s.get("valid", True) and s["segment"] != "stand"])), 3),
        "segments": segs,
    }


def spawn(cmd, log):
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log.open("w"),
                            stderr=subprocess.STDOUT, start_new_session=True, cwd=WORKSPACE)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", nargs="+", default=["flat@flat", "tramp@flat", "flat@tramp", "tramp@tramp"],
                   help="policy@surface")
    p.add_argument("--sim-config", default="src/unitree_mujoco/simulate/config/g1_trampoline.yaml")
    p.add_argument("--sim-eval", default=str(BUNDLE / "eval/eval_g1_walk.yaml"))
    p.add_argument("--settle", type=positive_float, default=1.0)
    p.add_argument("--fix-stand-hold", type=positive_float, default=2.0)
    p.add_argument("--heartbeat-hz", type=positive_float, default=50.0)
    p.add_argument("--status-timeout", type=positive_float, default=1.0)
    p.add_argument("--transition-timeout", type=positive_float, default=10.0)
    p.add_argument("--service-timeout", type=positive_float, default=10.0)
    p.add_argument("--button-hold", type=positive_float, default=0.1)
    p.add_argument("--startup-timeout", type=positive_float, default=60.0)
    p.add_argument("--probe", action="store_true", help="larger-command probe script")
    args = p.parse_args()
    if args.probe:
        SCRIPT[:] = PROBE
    validate_simulation_environment()
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    rclpy.init()
    results = []
    try:
        for run in args.runs:
            pol, surf = run.split("@")
            cfg, gains = POLICIES[pol]
            tag = f"{pol}_policy_on_{surf}"
            video = args.output / f"{tag}.raw.mp4"
            sim = spawn(["ros2", "run", "unitree_mujoco", "unitree_mujoco", "--config",
                         str(WORKSPACE / args.sim_config), "-s", SURFACES[surf], "--eval", args.sim_eval,
                         "--no-viewer", "--no-joystick", "--record-video", str(video)],
                        args.output / f"{tag}.sim.log")
            deploy = spawn(["ros2", "run", "legged_rl_deploy", "legged_rl_deploy_node", "lo", cfg,
                            "--ros-args", "-p", "evaluation_mode:=true"], args.output / f"{tag}.deploy.log")
            node = WalkNode(args)
            node.publishing_enabled = True
            node.cmd_limits = LIMITS[pol]
            t_end = None
            try:
                node.wait_for_preflight(args.startup_timeout)
                driver = ControllerDriver(node, args)
                t_start, trace, fell, reason, _ = run_episode(node, driver, gains, args, rim=(surf == "tramp"))
                t_end = node.sim_time()
                np.save(args.output / f"{tag}.trace.npy", trace)
                res = {"run": tag, "policy": pol, "surface": surf, "t_start_sim": round(t_start, 3),
                       "t_pre_reset_sim": round(node.t_pre_reset, 3),
                       "t_end_sim": round(t_end, 3), **summarize(trace, fell, reason)}
            except TrialFailure as e:
                res = {"run": tag, "error": f"{e.__class__.__name__}: {e}"}
            finally:
                node.publishing_enabled = False
                node.destroy_node()
                stop(deploy)
                stop(sim)
            results.append(res)
            print(json.dumps({k: v for k, v in res.items() if k != "segments"}), flush=True)
    finally:
        rclpy.try_shutdown()
    (args.output / "summary.json").write_text(json.dumps(
        {"finished_utc": utc_now(), "script": SCRIPT, "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
