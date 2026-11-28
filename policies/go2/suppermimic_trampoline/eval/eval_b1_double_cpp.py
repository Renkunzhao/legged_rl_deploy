#!/usr/bin/env python3
"""Automated C++ ROS 2 + unitree_mujoco closed-loop evaluator & recorder for Go2 B=1 double flips.

Reuses the proven ROS 2 loopback driver, GamepadFSM trigger helper, and trace scorer from
``eval_suppermimic_trampoline_sim2sim.py`` without altering any existing scripts or configs.
Tests Step 1 (``s1``), Step 2 (``s2_drmed``), and Step 3 (``s3_drwide``) using
``eval_go2.yaml`` with ``--bed`` overrides across:
  - Nominal L1 pretensioned trampoline (``--bed l1``)
  - Blind L2 43-node cable mat (``--bed l2_43``)
  - Blind L2 73-node cable mat (``--bed l2_r3``, default) for the selected best policy
and records continuous showcase MP4 videos under ``results/trampoline/b1_double_dr_20261126/videos/``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

BUNDLE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BUNDLE_DIR.parents[2]
WS_DIR = REPO_DIR.parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_DIR / "eval"))

from core.errors import EvaluationError, SafetyStop, TransitionTimeout, TrialFailure  # noqa: E402
from core.keys import KEY_SELECT  # noqa: E402
from core.metrics import body_tilt, rotation  # noqa: E402
from core.util import positive_float, stamp_to_ns  # noqa: E402
from eval_suppermimic_trampoline_sim2sim import (  # noqa: E402
  MOTOR_COUNT,
  _ros_loopback_env,
  _stop_proc_group,
  parse_trigger_masks,
  score_trampoline_flip_trace,
)


def _augment_foot_world_stats(samples: list[dict[str, Any]], scored: dict[str, Any]) -> None:
  """Compute min world foot z (to spot safety_floor crashes vs clean mat clearances)."""
  min_foot_z = float("inf")
  for s in samples:
    feet = s.get("foot_pos_b")
    pos = s.get("position")
    quat = s.get("quat")
    if feet is None or pos is None or quat is None:
      continue
    R = rotation(quat)
    fb = np.asarray(feet, dtype=float).reshape(4, 3)
    fz = float(pos[2]) + (R[2, :] @ fb.T)
    min_foot_z = min(min_foot_z, float(np.min(fz)))
  if math.isfinite(min_foot_z):
    scored["min_foot_world_z_m"] = round(min_foot_z, 4)
    # Foot center within 5 cm of safety_floor_z (-0.85 m) indicates post-fall safety floor contact.
    scored["near_safety_floor_foot"] = bool(min_foot_z <= -0.78)


def run_ros_session(args: argparse.Namespace) -> int:
  import rclpy
  from core.driver import ControllerDriver
  from core.env import validate_simulation_environment
  from core.node import EvaluationNode
  from legged_rl_deploy.msg import DeployStatus
  from unitree_go.msg import LowCmd, LowState, SportModeState
  from unitree_mujoco.msg import EpisodeStatus

  class B1DoubleEvalNode(EvaluationNode):
    def __init__(self, status_timeout: float) -> None:
      super().__init__(50.0, status_timeout, "b1_double_cpp_evaluator")
      self.low: LowState | None = None
      self.lowcmd: LowCmd | None = None
      self.sample: dict[str, Any] | None = None
      self.state_received_at: float | None = None
      self.trace_fh: Any = None
      self.phase = "setup"
      self.tau_peak = np.zeros(MOTOR_COUNT, dtype=float)
      self.tau_samples = 0
      self.create_subscription(LowState, "/lowstate", self._on_low, 1)
      self.create_subscription(LowCmd, "/lowcmd", self._on_cmd, 1)
      self.create_subscription(SportModeState, "/sportmodestate", self._on_sport, 1)

    def reset_torque_peak(self) -> None:
      self.tau_peak = np.zeros(MOTOR_COUNT, dtype=float)
      self.tau_samples = 0

    def torque_summary(self) -> dict[str, Any]:
      hip_thigh_idx = [0, 1, 3, 4, 6, 7, 9, 10]
      calf_idx = [2, 5, 8, 11]
      return {
        "samples": self.tau_samples,
        "abs_max_hip_thigh_nm": round(float(self.tau_peak[hip_thigh_idx].max()), 3)
        if self.tau_samples
        else None,
        "abs_max_calf_nm": round(float(self.tau_peak[calf_idx].max()), 3)
        if self.tau_samples
        else None,
      }

    def _on_low(self, msg: LowState) -> None:
      self.low = msg
      tau = np.asarray([m.tau_est for m in msg.motor_state[:MOTOR_COUNT]], dtype=float)
      if tau.size == MOTOR_COUNT:
        self.tau_peak = np.maximum(self.tau_peak, np.abs(tau))
        self.tau_samples += 1

    def _on_cmd(self, msg: LowCmd) -> None:
      self.lowcmd = msg

    def _on_sport(self, msg: SportModeState) -> None:
      if self.low is None:
        return
      self.state_received_at = time.monotonic()
      low = self.low
      feet = np.asarray(msg.foot_position_body, dtype=float).reshape(4, 3)
      loaded_mask = np.asarray(low.foot_force[:4], dtype=float) > 2.0
      loaded_bh = (
        float(msg.position[2] - np.mean(feet[loaded_mask, 2]))
        if np.any(loaded_mask)
        else float(msg.position[2] - np.mean(feet[:, 2]))
      )
      self.sample = {
        "t": float(msg.stamp.sec + msg.stamp.nanosec * 1e-9),
        "position": [float(x) for x in msg.position],
        "velocity": [float(x) for x in msg.velocity],
        "quat": [float(x) for x in low.imu_state.quaternion],
        "omega": [float(x) for x in low.imu_state.gyroscope],
        "q": [float(m.q) for m in low.motor_state[:12]],
        "dq": [float(m.dq) for m in low.motor_state[:12]],
        "tau_est": [float(m.tau_est) for m in low.motor_state[:12]],
        "foot_force": [int(x) for x in low.foot_force],
        "foot_pos_b": [float(x) for x in msg.foot_position_body],
        "body_height": float(msg.position[2] - np.mean(feet[:, 2])),
        "loaded_body_height": loaded_bh,
        "keys": int(self.command.keys),
        "phase": self.phase,
      }
      if self.trace_fh is not None:
        self.trace_fh.write(json.dumps(self.sample) + "\n")

    def extra_freshness(self) -> dict[str, float | None]:
      return {"robot state": self.state_received_at}

    def preflight_extra_ready(self) -> bool:
      return self.sample is not None

  class B1DoubleDriver(ControllerDriver):
    def reset_and_enter_high(self) -> int:
      self.node.phase = "reset"
      self.normalize_to_fixed_stand()
      prev_ep = self.node.episode_status.episode_id
      resp = self.node.call_reset(
        self.args.service_timeout,
        base_x_offset=0.0,
        base_y_offset=0.0,
        base_yaw_offset=0.0,
      )
      if resp.episode_id <= prev_ep:
        raise EvaluationError(f"ResetEpisode did not advance ({prev_ep} -> {resp.episode_id})")
      reset_ns = stamp_to_ns(resp.reset_stamp)
      t_wall = time.monotonic()

      def ready() -> bool:
        ep = self.node.episode_status
        dep = self.node.deploy_status
        sample = self.node.sample
        all_feet_loaded = (
          sample is not None
          and len(sample.get("foot_force", [])) >= 4
          and all(int(f) >= 5 for f in sample["foot_force"][:4])
        )
        return (
          ep.episode_id == resp.episode_id
          and ep.outcome == EpisodeStatus.WAITING
          and stamp_to_ns(ep.stamp) > reset_ns
          and abs(ep.roll) <= 0.18
          and abs(ep.pitch) <= 0.18
          and ep.angular_velocity_rad_s <= 0.25
          and ep.linear_velocity_m_s <= 0.08
          and all_feet_loaded
          and dep.safety_ok
          and dep.controller_state == DeployStatus.CONTROLLER_STATE_FIX_STAND
          and dep.fix_stand_ready
          and (time.monotonic() - t_wall) >= self.args.settle_time
        )

      self.node.wait_until(
        ready,
        timeout=self.args.reset_ready_timeout,
        description="settled FIX_STAND on trampoline bed",
        fail_on_estop=True,
      )
      self.enter_policy()
      self.arm_episode(resp.episode_id)
      return int(resp.episode_id)

    def collect_window(self, duration_s: float, phase_name: str) -> list[dict[str, Any]]:
      self.node.phase = phase_name
      samples: list[dict[str, Any]] = []
      start_t = float(self.node.sample["t"])
      last_t = -1.0
      wall_deadline = time.monotonic() + duration_s * 5.0 + 10.0
      while float(self.node.sample["t"]) - start_t < duration_s:
        self.node.spin_once(0.002)
        self.node.assert_fresh()
        if not self.node.deploy_status.safety_ok:
          raise TrialFailure(
            "DEPLOY_ESTOP", f"safety_ok=False fault={self.node.deploy_status.last_fault!r}"
          )
        if time.monotonic() > wall_deadline:
          raise EvaluationError("simulation clock stalled during collect_window")
        s = self.node.sample
        if float(s["t"]) > last_t:
          last_t = float(s["t"])
          samples.append(s.copy())
      return samples

    def trigger_fsm_combo(self, trigger_str: str) -> None:
      mod_mask, full_mask = parse_trigger_masks(trigger_str)
      prev_seq = int(self.node.deploy_status.policy_reset_sequence)
      if mod_mask:
        self.node.set_command(keys=mod_mask)
        self.node.pump(0.05)
      self.node.set_command(keys=full_mask)
      self.node.pump(self.args.button_hold)
      self.node.set_command()

      self.node.wait_until(
        lambda: int(self.node.deploy_status.policy_reset_sequence) > prev_seq
        and bool(self.node.deploy_status.policy_output_valid),
        timeout=3.0,
        description=f"GamepadFSM transition on {trigger_str!r}",
        fail_on_estop=True,
      )

  domain = validate_simulation_environment()
  manifest = json.loads((BUNDLE_DIR / "manifest_b1_double.json").read_text(encoding="utf-8"))
  skills_by_name = {s["clip_name"]: s for s in manifest["skills"]}
  trig_map: dict[str, str] = manifest["b1_fsm_triggers"]

  args.output.mkdir(parents=True, exist_ok=True)
  rclpy.init(args=[])
  node = B1DoubleEvalNode(args.status_timeout)
  driver = B1DoubleDriver(node, args)
  records: list[dict[str, Any]] = []

  try:
    node.wait_for_preflight(25.0)
    node.publishing_enabled = True

    if args.controller_mode == "showcase":
      clips = args.skills or ["42_b1_double_back_T045", "46_b1_double_front_T045"]
      driver.reset_and_enter_high()
      driver.collect_window(1.0, "showcase_stand_init")
      for clip_name in clips:
        if (
          node.sample is not None
          and math.hypot(float(node.sample["position"][0]), float(node.sample["position"][1])) > 0.70
        ):
          driver.reset_and_enter_high()
          driver.collect_window(0.8, "showcase_recenter")
        trig = trig_map[clip_name]
        skill_meta = skills_by_name[clip_name]
        dur = float(skill_meta["duration_s"]) + 0.8
        node.reset_torque_peak()
        driver.trigger_fsm_combo(trig)
        samples = driver.collect_window(dur, clip_name)
        scored = score_trampoline_flip_trace(samples, skill_meta, tail_s=1.0)
        _augment_foot_world_stats(samples, scored)
        scored["torque"] = node.torque_summary()
        scored["safety_ok"] = bool(node.deploy_status.safety_ok)
        rec = {
          "label": args.label,
          "mode": "showcase",
          "skill": clip_name,
          "trigger": trig,
          **scored,
        }
        records.append(rec)
        print(json.dumps(rec), flush=True)
        driver.trigger_fsm_combo("start")
        driver.collect_window(0.8, "showcase_return_stand")
      driver.pulse(KEY_SELECT)
    else:
      # 1) Stand entry (40_b1_stand_hold)
      stand_meta = skills_by_name["40_b1_stand_hold"]
      driver.reset_and_enter_high()
      node.reset_torque_peak()
      with (args.output / "40_b1_stand_hold.trace.jsonl").open("w", encoding="utf-8") as tfh:
        node.trace_fh = tfh
        stand_samples = driver.collect_window(3.0, "40_b1_stand_hold")
      node.trace_fh = None
      stand_scored = score_trampoline_flip_trace(stand_samples, stand_meta, tail_s=1.5)
      _augment_foot_world_stats(stand_samples, stand_scored)
      stand_scored["torque"] = node.torque_summary()
      stand_scored["safety_ok"] = bool(node.deploy_status.safety_ok)
      rec0 = {
        "label": args.label,
        "mode": "fsm",
        "skill": "40_b1_stand_hold",
        "trigger": "START",
        **stand_scored,
      }
      records.append(rec0)
      print(json.dumps(rec0), flush=True)
      driver.pulse(KEY_SELECT)

      ordered_skills = sorted(trig_map.keys())
      if args.skills:
        ordered_skills = [k for k in ordered_skills if k in set(args.skills)]

      for clip_name in ordered_skills:
        trig = trig_map[clip_name]
        skill_meta = skills_by_name[clip_name]
        dur = float(skill_meta["duration_s"]) + args.post_hold_s
        trace_path = args.output / f"{clip_name}.trace.jsonl"
        try:
          driver.reset_and_enter_high()
          with trace_path.open("w", encoding="utf-8") as tfh:
            node.trace_fh = tfh
            driver.collect_window(0.8, "pre_stand")
            node.reset_torque_peak()
            driver.trigger_fsm_combo(trig)
            samples = driver.collect_window(dur, clip_name)
            driver.trigger_fsm_combo("start")
            return_samples = driver.collect_window(0.6, "return_stand")
          node.trace_fh = None
          scored = score_trampoline_flip_trace(samples, skill_meta, tail_s=args.tail_s)
          _augment_foot_world_stats(samples, scored)
          return_tilt = max(body_tilt(s["quat"]) for s in return_samples)
          return_ok = return_tilt < math.radians(20.0)
          if not return_ok:
            scored["success"] = False
            scored["failures"].append("return_to_stand_tilt")
          scored["return_to_stand_ok"] = return_ok
          scored["torque"] = node.torque_summary()
          scored["safety_ok"] = bool(node.deploy_status.safety_ok)
          rec = {
            "label": args.label,
            "mode": "fsm",
            "skill": clip_name,
            "trigger": trig,
            **scored,
          }
        except (EvaluationError, TrialFailure, TransitionTimeout, SafetyStop) as exc:
          node.trace_fh = None
          rec = {
            "label": args.label,
            "mode": "fsm",
            "skill": clip_name,
            "trigger": trig,
            "success": False,
            "failures": [f"runtime_error:{exc}"],
          }
        records.append(rec)
        print(json.dumps(rec), flush=True)
        try:
          driver.pulse(KEY_SELECT)
        except Exception:
          pass
  finally:
    node.trace_fh = None
    if node.publishing_enabled and rclpy.ok():
      node.set_command()
    summary = {
      "label": args.label,
      "ros_domain": domain,
      "total": len(records),
      "passed": sum(int(bool(r.get("success"))) for r in records),
      "records": records,
    }
    (args.output / "session_summary.json").write_text(
      json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    node.destroy_node()
    rclpy.shutdown()

  return 0 if all(bool(r.get("success")) for r in records) else 1


def _run_one_stack(
  *,
  name: str,
  sim_eval: Path,
  policy_rel: str,
  out_root: Path,
  env: dict[str, str],
  args: argparse.Namespace,
  extra_cli: list[str],
  extra_sim_args: list[str] | None = None,
) -> dict[str, Any]:
  sub_out = out_root / name
  sub_out.mkdir(parents=True, exist_ok=True)
  sim_cfg = str(WS_DIR / "src/unitree_mujoco/simulate/config/go2.yaml")
  sim_log = (sub_out / "simulator.log").open("w", encoding="utf-8")
  ctl_log = (sub_out / "controller.log").open("w", encoding="utf-8")
  sim_proc = None
  ctl_proc = None
  try:
    sim_cmd = [
      "ros2",
      "run",
      "unitree_mujoco",
      "unitree_mujoco",
      "--config",
      sim_cfg,
      "--eval",
      str(sim_eval),
      "--no-viewer",
      "--no-joystick",
      *(extra_sim_args or []),
    ]
    sim_proc = subprocess.Popen(
      sim_cmd,
      cwd=str(WS_DIR),
      env=env,
      stdout=sim_log,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )
    ctl_proc = subprocess.Popen(
      [
        "ros2",
        "run",
        "legged_rl_deploy",
        "legged_rl_deploy_node",
        "lo",
        policy_rel,
        "--ros-args",
        "-p",
        "evaluation_mode:=true",
      ],
      cwd=str(WS_DIR),
      env=env,
      stdin=subprocess.DEVNULL,
      stdout=ctl_log,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )
    eval_cmd = [
      "/usr/bin/python3",
      str(Path(__file__).resolve()),
      "--label",
      name,
      "--output",
      str(sub_out / "eval"),
      "--settle-time",
      str(args.settle_time),
      "--post-hold-s",
      str(args.post_hold_s),
      "--tail-s",
      str(args.tail_s),
      "--reset-ready-timeout",
      str(args.reset_ready_timeout),
      *extra_cli,
    ]
    subprocess.run(eval_cmd, cwd=str(WS_DIR), env=env, check=False)
    summary_file = sub_out / "eval" / "session_summary.json"
    if summary_file.exists():
      return json.loads(summary_file.read_text(encoding="utf-8"))
    return {
      "label": name,
      "total": 0,
      "passed": 0,
      "records": [{"label": name, "success": False, "failures": ["missing_session_summary"]}],
    }
  finally:
    _stop_proc_group(ctl_proc)
    _stop_proc_group(sim_proc)
    ctl_log.close()
    sim_log.close()
    time.sleep(0.6)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--output",
    type=Path,
    default=WS_DIR / "results" / "trampoline" / "b1_double_dr_20261126",
  )
  p.add_argument(
    "--run-mode",
    choices=("single", "matrix", "showcase"),
    default=None,
    help="Orchestrate C++ unitree_mujoco + legged_rl_deploy_node automatically.",
  )
  p.add_argument(
    "--bed",
    type=str,
    default="l2_r3",
    help="Trampoline bed preset (l2_r3, l2_61, l2_43, l1).",
  )
  p.add_argument("--bus-voltage", type=float, default=32.25)
  p.add_argument("--r-batt", type=float, default=0.036)
  p.add_argument("--voltages", type=str, default=None, help="Comma-separated V_oc sweep (e.g. 32.25,30.5,28.8)")
  p.add_argument("--boost", action="store_true", default=False)
  p.add_argument("--policy-rel", type=str, default=None)
  p.add_argument("--best-stage", choices=("s1", "s2", "s3"), default="s3")
  p.add_argument("--domain-id", type=int, default=91)
  p.add_argument("--controller-mode", choices=("fsm", "showcase"), default="fsm")
  p.add_argument("--label", type=str, default="run")
  p.add_argument("--skills", nargs="*", default=None)
  p.add_argument("--settle-time", type=positive_float, default=2.6)
  p.add_argument("--post-hold-s", type=positive_float, default=1.6)
  p.add_argument("--tail-s", type=positive_float, default=1.2)
  p.add_argument("--reset-ready-timeout", type=positive_float, default=15.0)
  p.add_argument("--button-hold", type=positive_float, default=0.06)
  p.add_argument("--status-timeout", type=positive_float, default=2.5)
  p.add_argument("--service-timeout", type=positive_float, default=5.0)
  p.add_argument("--transition-timeout", type=positive_float, default=8.0)
  args = p.parse_args()

  if args.run_mode is None:
    raise SystemExit(run_ros_session(args))

  out_root = args.output.resolve()
  out_root.mkdir(parents=True, exist_ok=True)
  env = _ros_loopback_env(args.domain_id)
  cfg_dir = WS_DIR / "src/unitree_mujoco/simulate/config"
  bundle_rel = "src/legged_rl_deploy/policies/go2/suppermimic_trampoline"
  eval_go2 = cfg_dir / "eval_go2.yaml"

  best_pol_rel = f"{bundle_rel}/multi-policies-b1-double-{args.best_stage}.yaml"
  boost_args = ["--boost"] if args.boost else []
  volt_args = [
    "--motor-bus-voltage",
    f"{float(args.bus_voltage):.4g}",
    "--motor-battery-internal-resistance",
    f"{float(args.r_batt):.4g}",
  ]

  if args.run_mode == "single":
    pol_rel = args.policy_rel or best_pol_rel
    cli = ["--controller-mode", args.controller_mode]
    if args.skills:
      cli.extend(["--skills", *args.skills])
    res = _run_one_stack(
      name=args.label,
      sim_eval=eval_go2,
      policy_rel=pol_rel,
      out_root=out_root,
      env=env,
      args=args,
      extra_cli=cli,
      extra_sim_args=["--bed", args.bed, *volt_args, *boost_args],
    )
    (out_root / "cpp_eval_single.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"  [SUMMARY] {args.label}: {res.get('passed', 0)}/{res.get('total', 0)}")
    return

  if args.run_mode == "matrix":
    runs: list[tuple[str, str, str, float]] = [
      ("s1_on_l1", "l1", f"{bundle_rel}/multi-policies-b1-double-s1.yaml", args.bus_voltage),
      ("s2_drmed_on_l1", "l1", f"{bundle_rel}/multi-policies-b1-double-s2.yaml", args.bus_voltage),
      ("s3_drwide_on_l1", "l1", f"{bundle_rel}/multi-policies-b1-double-s3.yaml", args.bus_voltage),
      ("s1_on_l2_43", "l2_43", f"{bundle_rel}/multi-policies-b1-double-s1.yaml", args.bus_voltage),
      ("s2_drmed_on_l2_43", "l2_43", f"{bundle_rel}/multi-policies-b1-double-s2.yaml", args.bus_voltage),
      ("s3_drwide_on_l2_43", "l2_43", f"{bundle_rel}/multi-policies-b1-double-s3.yaml", args.bus_voltage),
      (f"{args.best_stage}_on_l2_61", "l2_61", best_pol_rel, args.bus_voltage),
      (f"{args.best_stage}_on_l2_73", "l2_r3", best_pol_rel, args.bus_voltage),
    ]
    if args.voltages:
      for vs in [float(x) for x in args.voltages.split(",") if x.strip()]:
        runs.append(
          (f"{args.best_stage}_on_l1_v{vs:.2f}".replace(".", "p"), "l1", best_pol_rel, vs)
        )
    cli = ["--controller-mode", "fsm"]
    if args.skills:
      cli.extend(["--skills", *args.skills])

    stacks: list[dict[str, Any]] = []
    for name, bed_preset, pol_rel, v_oc in runs:
      print(
        f"\n[CPP MATRIX] Running {name} (eval_go2.yaml --bed {bed_preset} V={v_oc:.2f}V, {pol_rel}) ...",
        flush=True,
      )
      res = _run_one_stack(
        name=name,
        sim_eval=eval_go2,
        policy_rel=pol_rel,
        out_root=out_root,
        env=env,
        args=args,
        extra_cli=cli,
        extra_sim_args=[
          "--bed",
          bed_preset,
          "--motor-bus-voltage",
          f"{v_oc:.4g}",
          "--motor-battery-internal-resistance",
          f"{float(args.r_batt):.4g}",
          *boost_args,
        ],
      )
      recs = res.get("records", [])
      stacks.append(
        {
          "name": name,
          "sim_eval": f"{eval_go2.name} --bed {bed_preset}",
          "v_oc_v": float(v_oc),
          "r_batt_ohm": float(args.r_batt),
          "policy_rel": pol_rel,
          "passed": res.get("passed", 0),
          "total": res.get("total", 0),
          "bus_trips": sum(int(bool(r.get("electrical_limits", {}).get("bus_tripped"))) for r in recs),
          "limit_tier_a_reds": sum(
            int(r.get("electrical_limits", {}).get("limit_gate_tier_a") == "red") for r in recs
          ),
          "records": recs,
        }
      )

    report = {
      "suite": "b1_double_cpp_matrix",
      "ros_domain": args.domain_id,
      "best_stage_for_l2_r3": args.best_stage,
      "v_oc_v": float(args.bus_voltage),
      "r_batt_ohm": float(args.r_batt),
      "disclaimer": (
        "Diagnostic sim2sim verification in C++ unitree_mujoco (2 ms PGS, 16.514412 kg, "
        "foot tc=0.01 s, 0.036 ohm sag + Scheme A) driven by C++ legged_rl_deploy_node; "
        "not proof of physical hardware safety."
      ),
      "stacks": stacks,
    }
    out_path = out_root / "cpp_eval_summary.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for s in stacks:
      print(f"  [SUMMARY] {s['name']:22s}: {s['passed']}/{s['total']}")
    return

  # Showcase video recording mode
  vid_dir = out_root / "videos"
  vid_dir.mkdir(parents=True, exist_ok=True)
  showcase_clips = args.skills or ["41_b1_double_back_T030", "45_b1_double_front_T030"]
  video_specs = [
    ("showcase_l1", "l1", best_pol_rel, vid_dir / f"b1_{args.best_stage}_l1_double_flips.mp4"),
    ("showcase_l2_43", "l2_43", best_pol_rel, vid_dir / f"b1_{args.best_stage}_l2_43_double_flips.mp4"),
    ("showcase_l2_61", "l2_61", best_pol_rel, vid_dir / f"b1_{args.best_stage}_l2_61_double_flips.mp4"),
    ("showcase_l2_73", "l2_r3", best_pol_rel, vid_dir / f"b1_{args.best_stage}_l2_73_double_flips.mp4"),
  ]
  vid_results: list[dict[str, Any]] = []
  for name, bed_preset, pol_rel, vpath in video_specs:
    print(f"\n[CPP SHOWCASE] Recording {name} (--bed {bed_preset}) -> {vpath.name} ...", flush=True)
    res = _run_one_stack(
      name=name,
      sim_eval=eval_go2,
      policy_rel=pol_rel,
      out_root=out_root,
      env=env,
      args=args,
      extra_cli=["--controller-mode", "showcase", "--skills", *showcase_clips],
      extra_sim_args=[
        "--bed",
        bed_preset,
        *volt_args,
        *boost_args,
        "--episode-timeout",
        "120.0",
        "--record-video",
        str(vpath),
        "--record-width",
        "1280",
        "--record-height",
        "720",
        "--record-fps",
        "50",
      ],
    )
    vid_results.append({"name": name, "video_path": str(vpath), **res})

  (out_root / "showcase_report.json").write_text(
    json.dumps({"best_stage": args.best_stage, "clips": showcase_clips, "videos": vid_results}, indent=2) + "\n",
    encoding="utf-8",
  )


if __name__ == "__main__":
  main()
