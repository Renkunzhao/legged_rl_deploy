#!/usr/bin/env python3
"""Automated C++ sim2sim of the R1 SuperMimic tracking bundle.

Starts one headless ``unitree_mujoco`` (R1, ``eval_r1.yaml`` hoist schedule) and, per
clip, one ``legged_rl_deploy_node`` with that clip's ``config_<clip>.yaml`` in
evaluation mode. Each episode: reset (hoist on) -> L2+A FixStand -> START policy ->
/start_episode (hoist released over 0.5 s) -> record ``--duration`` seconds.

Scoring is client-side from ROS state (pelvis IMU-site world position from
/sportmodestate, IMU quaternion and joint angles from /lowstate):

- ``terminated``: the training termination rules, evaluated against the reference
  frame: ``anchor_pos`` |pelvis z - reference pelvis z| > 0.25 m or ``anchor_ori``
  |g_z - g_z,ref| > 0.8 (z component of gravity in the pelvis frame). The episode
  stops there. Absolute height/tilt thresholds are not used because several clips
  (deep squats, kicks, fall-and-get-up) deliberately go low or lean far.
- joint RMS error, pelvis height error and yaw-aligned horizontal drift against the
  reference frame ``round((t - t_start) / 0.02) + 1`` (the deploy adapter leads the
  training frame index by one policy step). ``t_start`` is the sim time at which the
  START press is sent (the simulator runs in real time). ``joint_rms_deg_aligned``
  additionally searches a constant reference lag in [-10, +10] frames, so residual
  ROS/DDS timing offsets of the client clock do not masquerade as tracking error.

This is a deployment diagnostic, not proof of hardware safety.
"""

from __future__ import annotations

import argparse
import hashlib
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
import yaml
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_go.msg import SportModeState
from unitree_hg.msg import LowState

BUNDLE = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("WORKSPACE", BUNDLE.parents[6]))
sys.path.insert(0, str(WORKSPACE / "src/legged_rl_deploy/eval"))

from core.driver import ControllerDriver  # noqa: E402
from core.env import validate_simulation_environment  # noqa: E402
from core.errors import EvaluationError, TrialFailure  # noqa: E402
from core.metrics import body_tilt, rotation  # noqa: E402
from core.node import EvaluationNode  # noqa: E402
from core.util import positive_float, utc_now  # noqa: E402

R1_MOTOR_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                  15, 16, 17, 18, 19, 22, 23, 24, 25, 26]
DEFAULT_CLIPS = ["walk1_subject1", "run1_subject2", "sprint1_subject2", "jumps1_subject1",
                 "dance2_subject4", "fight1_subject2", "fightAndSports1_subject1",
                 "fallAndGetUp1_subject1"]
ANCHOR_Z_LIMIT_M = 0.25
ANCHOR_GZ_LIMIT = 0.8


class R1TrackingNode(EvaluationNode):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args.heartbeat_hz, args.status_timeout, "r1_tracking_eval")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.low: LowState | None = None
        self.sport: SportModeState | None = None
        self.low_at: float | None = None
        self.sport_at: float | None = None
        self.create_subscription(LowState, "/lowstate", self._on_low, qos)
        self.create_subscription(SportModeState, "/sportmodestate", self._on_sport, qos)

    def _on_low(self, msg: LowState) -> None:
        self.low, self.low_at = msg, time.monotonic()

    def _on_sport(self, msg: SportModeState) -> None:
        self.sport, self.sport_at = msg, time.monotonic()

    def extra_freshness(self) -> dict[str, float | None]:
        return {"/lowstate": self.low_at, "/sportmodestate": self.sport_at}

    def sim_time(self) -> float:
        return self.sport.stamp.sec + 1e-9 * self.sport.stamp.nanosec

    def sample(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        quat = np.array(self.low.imu_state.quaternion, dtype=np.float64)
        q = np.array([self.low.motor_state[s].q for s in R1_MOTOR_SLOTS], dtype=np.float64)
        pos = np.array(self.sport.position, dtype=np.float64)
        return self.sim_time(), pos, quat, q


def yaw_of(q: np.ndarray) -> float:
    r = rotation(q)
    return math.atan2(r[1, 0], r[0, 0])


def run_clip(node: R1TrackingNode, driver: ControllerDriver, clip: str,
             args: argparse.Namespace) -> dict:
    ref = np.load(BUNDLE / "motions" / f"{clip}.npz")
    ref_q, ref_pos, ref_quat = ref["joint_pos"], ref["body_pos_w"][:, 0], ref["body_quat_w"][:, 0]
    n_ref = ref_q.shape[0]

    reset = node.call_reset(args.service_timeout, base_x_offset=0.0, base_y_offset=0.0,
                            base_yaw_offset=0.0)
    node.pump(args.settle)
    driver.normalize_to_fixed_stand()
    node.pump(args.fix_stand_hold)
    t_start = node.sim_time()
    driver.enter_policy()
    driver.arm_episode(reset.episode_id)

    _, pos0, quat0, _ = node.sample()
    yaw_align = yaw_of(quat0) - yaw_of(ref_quat[1])
    c, s = math.cos(yaw_align), math.sin(yaw_align)
    rot_z = np.array([[c, -s], [s, c]])

    ref_gz = 1.0 - 2.0 * (ref_quat[:, 1] ** 2 + ref_quat[:, 2] ** 2)
    rows = []
    terminated_at = None
    reason = None
    last_t = -1.0
    while rclpy.ok():
        node.spin_once(0.005)
        node.assert_fresh()
        t, pos, quat, q = node.sample()
        if t - last_t < 0.02 - 1e-6:
            continue
        last_t = t
        el = t - t_start
        frame = min(int(round(el / 0.02)) + 1, n_ref - 1)
        drift = pos[:2] - pos0[:2] - rot_z @ (ref_pos[frame, :2] - ref_pos[1, :2])
        z_err = pos[2] - ref_pos[frame, 2]
        tilt = body_tilt(quat)
        gz_err = math.cos(tilt) - ref_gz[frame]
        rows.append([el, frame, pos[0], pos[1], pos[2], tilt, z_err, float(np.linalg.norm(drift)),
                     float(np.sqrt(np.mean((q - ref_q[frame]) ** 2))), gz_err] + q.tolist())
        if abs(z_err) > ANCHOR_Z_LIMIT_M or abs(gz_err) > ANCHOR_GZ_LIMIT:
            terminated_at = el
            reason = "anchor_pos" if abs(z_err) > ANCHOR_Z_LIMIT_M else "anchor_ori"
            break
        if el >= args.duration:
            break

    trace = np.array(rows)
    np.save(args.output / f"{clip}.trace.npy", trace)
    frames, q_robot = trace[:, 1].astype(int), trace[:, 10:]
    lag_rms = {}
    for lag in range(-10, 11):
        ref_lag = ref_q[np.clip(frames + lag, 0, n_ref - 1)]
        lag_rms[lag] = float(np.sqrt(((q_robot - ref_lag) ** 2).mean(axis=1)).mean())
    best_lag = min(lag_rms, key=lag_rms.get)
    driver.pulse(1 << 3)  # SELECT -> FixStand; the hoist is re-armed by the next reset
    return {
        "clip": clip,
        "episode_id": int(reset.episode_id),
        "duration_s": args.duration,
        "survived_s": round(float(trace[-1, 0]), 3),
        "terminated": terminated_at is not None,
        "terminated_at_s": None if terminated_at is None else round(terminated_at, 3),
        "termination": reason,
        "joint_rms_deg_mean": round(math.degrees(float(trace[:, 8].mean())), 3),
        "joint_rms_deg_p95": round(math.degrees(float(np.percentile(trace[:, 8], 95))), 3),
        "joint_rms_deg_aligned": round(math.degrees(lag_rms[best_lag]), 3),
        "best_lag_frames": best_lag,
        "pelvis_z_err_cm_mean_abs": round(100 * float(np.abs(trace[:, 6]).mean()), 2),
        "xy_drift_cm_mean": round(100 * float(trace[:, 7].mean()), 2),
        "xy_drift_cm_final": round(100 * float(trace[-1, 7]), 2),
        "tilt_deg_max": round(math.degrees(float(trace[:, 5].max())), 2),
        "gz_err_max_abs": round(float(np.abs(trace[:, 9]).max()), 3),
        "samples": int(trace.shape[0]),
    }


def spawn(cmd: list[str], log: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log.open("w"),
                            stderr=subprocess.STDOUT, start_new_session=True, cwd=WORKSPACE)


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS)
    parser.add_argument("--duration", type=positive_float, default=20.0)
    parser.add_argument("--sim-config", default="src/unitree_mujoco/simulate/config/r1.yaml")
    parser.add_argument("--sim-eval", default="src/unitree_mujoco/simulate/config/eval_r1.yaml")
    parser.add_argument("--settle", type=positive_float, default=1.0)
    parser.add_argument("--fix-stand-hold", type=positive_float, default=1.5)
    parser.add_argument("--heartbeat-hz", type=positive_float, default=50.0)
    parser.add_argument("--status-timeout", type=positive_float, default=1.0)
    parser.add_argument("--transition-timeout", type=positive_float, default=10.0)
    parser.add_argument("--service-timeout", type=positive_float, default=10.0)
    parser.add_argument("--button-hold", type=positive_float, default=0.1)
    parser.add_argument("--startup-timeout", type=positive_float, default=60.0)
    args = parser.parse_args()

    validate_simulation_environment()
    if args.output.exists():
        raise SystemExit("--output must be a new directory")
    args.output.mkdir(parents=True)
    args.output = args.output.resolve()

    revisions = {}
    for name in ("legged_rl_deploy", "unitree_lowlevel", "unitree_mujoco"):
        repo = WORKSPACE / "src" / name
        revisions[name] = {
            "head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
            "dirty_files": subprocess.check_output(["git", "-C", str(repo), "status", "--short"], text=True).count("\n"),
        }
    bundle_manifest = json.loads((BUNDLE / "manifest.json").read_text())
    run_manifest = {
        "started_utc": utc_now(),
        "bundle": str(BUNDLE),
        "model_sha256": sha256(BUNDLE / "models/r1_supermimic_motion_actor.onnx"),
        "checkpoint_sha256": bundle_manifest["checkpoint_sha256"],
        "sim_config": args.sim_config,
        "sim_eval": yaml.safe_load((WORKSPACE / args.sim_eval).read_text()),
        "clips": args.clips,
        "duration_s": args.duration,
        "repositories": revisions,
    }
    (args.output / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")

    sim = spawn(["ros2", "run", "unitree_mujoco", "unitree_mujoco", "--config",
                 str(WORKSPACE / args.sim_config), "--eval", str(WORKSPACE / args.sim_eval),
                 "--no-viewer", "--no-joystick"], args.output / "simulator.log")
    rclpy.init()
    results = []
    try:
        for clip in args.clips:
            config = BUNDLE / f"config_{clip}.yaml"
            deploy = spawn(["ros2", "run", "legged_rl_deploy", "legged_rl_deploy_node", "lo",
                            str(config), "--ros-args", "-p", "evaluation_mode:=true"],
                           args.output / f"{clip}.controller.log")
            node = R1TrackingNode(args)
            node.publishing_enabled = True
            try:
                node.wait_for_preflight(args.startup_timeout)
                driver = ControllerDriver(node, args)
                result = run_clip(node, driver, clip, args)
            except TrialFailure as error:
                result = {"clip": clip, "error": f"{error.__class__.__name__}: {error}"}
            finally:
                node.publishing_enabled = False
                node.destroy_node()
                stop(deploy)
            results.append(result)
            print(json.dumps(result), flush=True)
            if sim.poll() is not None:
                raise EvaluationError("simulator exited")
    finally:
        stop(sim)
        rclpy.try_shutdown()

    ok = [r for r in results if "error" not in r]
    summary = {
        "finished_utc": utc_now(),
        "clips": len(results),
        "survived_full_duration": sum(1 for r in ok if not r["terminated"]),
        "errors": [r for r in results if "error" in r],
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
