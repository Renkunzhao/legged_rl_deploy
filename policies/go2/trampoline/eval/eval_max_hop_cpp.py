#!/usr/bin/env python3
"""Automated C++ ROS 2 + unitree_mujoco closed-loop evaluator & recorder for Go2 max_hop v3.

Drives single-policy configs (`config_max_hop_ground_v3.yaml` / `config_max_hop_l1_v3.yaml`)
via C++ `legged_rl_deploy_node` + `unitree_mujoco` over isolated CycloneDDS loopback:
  - Maps WAIT_COMMAND=[0,0,0,1,0,0,0,0,0,0] (KEY_A=0) and
    MAX_HOP_COMMAND=[0,0,0,0,1,0,0,0,0,0] (KEY_A=1) through `joystick_buttons`.
  - Records full 500 Hz `/lowstate` telemetry (torques, joint velocities, joint limit
    penetration, `/lowstate.power_v`, `/lowstate.power_a`, reconstructed 4Q bus current under both calibrated
    `go2.yaml` 85 A + 0.036 Ohm hardware constants and `max_hop` v3 training constants).
  - Drives `eval_go2.yaml` (default `l2_r3` unboosted) with `--bed` / `--boost` overrides,
    parses `simulator.log` for `DC bus over-current TRIP` events, and records 1280x720@50fps
    showcase MP4 videos via `unitree_mujoco --record-video`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = EVAL_DIR.parent
REPO_DIR = BUNDLE_DIR.parents[2]
WS_DIR = REPO_DIR.parents[1]

sys.path.insert(0, str(REPO_DIR / "eval"))
sys.path.insert(0, str(REPO_DIR / "policies" / "go2" / "suppermimic_trampoline" / "eval"))

from core.errors import EvaluationError, SafetyStop, TransitionTimeout, TrialFailure  # noqa: E402
from core.keys import KEY_A, KEY_SELECT, KEY_START  # noqa: E402
from core.metrics import body_tilt, rotation  # noqa: E402
from core.util import positive_float, positive_int, stamp_to_ns  # noqa: E402
from eval_suppermimic_trampoline_sim2sim import (  # noqa: E402
  MOTOR_COUNT,
  _ros_loopback_env,
  _stop_proc_group,
)

# Hardware joint order: FR(0..2), FL(3..5), RR(6..8), RL(9..11).
HIP_IDX = np.array([0, 3, 6, 9], dtype=int)
THIGH_IDX = np.array([1, 4, 7, 10], dtype=int)
CALF_IDX = np.array([2, 5, 8, 11], dtype=int)
HIP_THIGH_IDX = np.array([0, 1, 3, 4, 6, 7, 9, 10], dtype=int)

# Joint mechanical ranges from go2_trampoline.xml (hw order FR, FL, RR, RL).
# 2026-11-29 user-confirmed: hip tightened from URDF +-60 deg (+-1.0472) to official Go2 +-48 deg (+-0.83776),
# pending urgent real-robot mechanical stop verification.
Q_LOW_HW = np.array(
  [
    -0.83776, -1.5708, -2.7227,  # FR
    -0.83776, -1.5708, -2.7227,  # FL
    -0.83776, -0.5236, -2.7227,  # RR
    -0.83776, -0.5236, -2.7227,  # RL
  ],
  dtype=float,
)
Q_HIGH_HW = np.array(
  [
    0.83776, 3.4907, -0.83776,  # FR
    0.83776, 3.4907, -0.83776,  # FL
    0.83776, 4.5379, -0.83776,  # RR
    0.83776, 4.5379, -0.83776,  # RL
  ],
  dtype=float,
)
# Scheme 1 gate (2026-11-29 user-confirmed principle: zero penetration + absorb +-0.025 rad encoder_bias;
# exact nominal green/yellow clearance split 0.050 / 0.030 rad remains 建议值，未经用户确认).
SCHEME1_NOMINAL_GREEN_CLEARANCE_RAD = 0.050  # 建议值，未经用户确认
SCHEME1_NOMINAL_YELLOW_CLEARANCE_RAD = 0.030  # 建议值，未经用户确认
SCHEME1_PENETRATION_TOL_RAD = 1.0e-6
KT_HW = np.array([0.63895, 0.63895, 1.2248] * 4, dtype=float)
FOOT_RADIUS_M = 0.022
AIRBORNE_FOOT_FORCE_SUM_MAX = 8.0
MIN_FLIGHT_DURATION_S = 0.08
STAND_HEIGHT_BASE_Z_DEFAULT = {"ground": 0.30, "bed": 0.25}


def compute_bus_current_a(
  tau: np.ndarray,
  dq: np.ndarray,
  *,
  bus_v: float,
  r_eq: float,
  idle_w: float,
  eta_drive: float,
  eta_regen: float,
  r_batt: float = 0.0,
) -> float:
  """Signed 4-quadrant battery bus current (+discharge, -charge) from 12-DoF (tau, dq)."""
  p_mech = tau * dq
  i_phase = tau / KT_HW
  p_cu = r_eq * (i_phase * i_phase)
  p_drive = np.maximum(p_mech, 0.0) / eta_drive
  p_regen = np.minimum(p_mech, 0.0) * eta_regen
  p_net = idle_w + float(np.sum(p_drive + p_regen + p_cu))
  if r_batt <= 0.0:
    return p_net / max(1.0, bus_v)
  disc = bus_v * bus_v - 4.0 * r_batt * p_net
  if disc >= 0.0:
    return (bus_v - math.sqrt(disc)) / (2.0 * r_batt)
  v_eff = max(1.0, 0.5 * bus_v)
  return p_net / v_eff


def lr_mirror_diff_hw(vec: np.ndarray) -> np.ndarray:
  """6-dim [front_hip, rear_hip, front_thigh, rear_thigh, front_calf, rear_calf] mirror error."""
  return np.array(
    [
      vec[3] + vec[0],
      vec[9] + vec[6],
      vec[4] - vec[1],
      vec[10] - vec[7],
      vec[5] - vec[2],
      vec[11] - vec[8],
    ],
    dtype=float,
  )


def parse_simulator_trip_events(sim_log_path: Path) -> list[dict[str, Any]]:
  if not sim_log_path.exists():
    return []
  text = sim_log_path.read_text(encoding="utf-8", errors="replace")
  pat_new = re.compile(
    r"DC bus TRIP \(([^)]+)\) at t=([0-9.]+)s: I_raw=([-0-9.]+)A V_pre=([0-9.]+)V "
    r"\(max_I=([-0-9.]+)A, max_V=([0-9.]+)V, regen_I=([-0-9.]+)A x (\d+)/(\d+)\)"
  )
  pat_old = re.compile(
    r"DC bus over-current TRIP at t=([0-9.]+)s: I_raw=([0-9.]+)A > ([0-9.]+)A "
    r"\(window=([0-9.]+)s >= ([0-9.]+)s\)"
  )
  events: list[dict[str, Any]] = []
  for m in pat_new.finditer(text):
    events.append(
      {
        "reason": str(m.group(1)),
        "t_sim_s": float(m.group(2)),
        "i_raw_a": float(m.group(3)),
        "v_pre_v": float(m.group(4)),
        "max_i_a": float(m.group(5)),
        "max_v_v": float(m.group(6)),
        "regen_i_a": float(m.group(7)),
        "regen_substeps": int(m.group(8)),
        "regen_threshold_substeps": int(m.group(9)),
      }
    )
  for m in pat_old.finditer(text):
    events.append(
      {
        "reason": "discharge_overcurrent_legacy",
        "t_sim_s": float(m.group(1)),
        "i_raw_a": float(m.group(2)),
        "threshold_a": float(m.group(3)),
        "window_s": float(m.group(4)),
        "trip_duration_s": float(m.group(5)),
      }
    )
  return events


def _limit_gate_tier(
  max_pen_rad: float,
  min_clearance_rad: float | None,
  *,
  worst_case_bias: bool = False,
) -> str:
  """Scheme 1 deploy joint-limit gate (2026-11-29 user-confirmed §3.2; 0.050/0.030 rad 建议值)."""
  if float(max_pen_rad) > SCHEME1_PENETRATION_TOL_RAD:
    return "red"
  if worst_case_bias:
    return "green"
  if min_clearance_rad is None or not math.isfinite(float(min_clearance_rad)):
    return "red"
  clr = float(min_clearance_rad)
  if clr < SCHEME1_NOMINAL_YELLOW_CLEARANCE_RAD:
    return "red"
  if clr < SCHEME1_NOMINAL_GREEN_CLEARANCE_RAD:
    return "yellow"
  return "green"


def extract_flights_and_score(
  samples: list[dict[str, Any]],
  low_stats: dict[str, Any],
  *,
  surface_kind: str,
  target_duration_s: float,
  transient_bounces: int = 3,
) -> dict[str, Any]:
  if not samples:
    return {"survived": False, "reason": "no_samples", "low_stats": low_stats}

  t0 = float(samples[0]["t"])
  ts = np.array([float(s["t"]) - t0 for s in samples], dtype=float)
  pos = np.array([s["position"] for s in samples], dtype=float)
  vel = np.array([s["velocity"] for s in samples], dtype=float)
  ff_sum = np.array([sum(s["foot_force"][:4]) for s in samples], dtype=float)
  tilts_deg = np.array([math.degrees(body_tilt(s["quat"])) for s in samples], dtype=float)
  q_arr = np.array([s["q"] for s in samples], dtype=float)
  dq_arr = np.array([s["dq"] for s in samples], dtype=float)

  # Compute initial standing base z from the pre-hop sample or first settled ticks.
  stand_z0 = float(pos[0, 2])
  radial_xy = np.hypot(pos[:, 0], pos[:, 1])

  # Min world foot center z & body height (base_z - mean(foot_bottom_world_z)).
  min_foot_center_z = float("inf")
  min_foot_bottom_z = float("inf")
  body_heights = np.empty(len(samples), dtype=float)
  for k, s in enumerate(samples):
    R = rotation(s["quat"])
    fb_bottom = np.asarray(s["foot_pos_b"], dtype=float).reshape(4, 3)
    fz_rel = R[2, :] @ fb_bottom.T
    fz_bottom = float(s["position"][2]) + fz_rel
    body_heights[k] = float(-np.mean(fz_rel))
    min_foot_bottom_z = min(min_foot_bottom_z, float(np.min(fz_bottom)))
    min_foot_center_z = min(min_foot_center_z, float(np.min(fz_bottom)) + FOOT_RADIUS_M)

  # Segment contiguous airborne flights: sum(foot_force) < 8 N.
  air = ff_sum < AIRBORNE_FOOT_FORCE_SUM_MAX
  flights: list[dict[str, Any]] = []
  n = len(samples)
  i = 0
  while i < n:
    if not air[i]:
      i += 1
      continue
    j = i
    while j < n and air[j]:
      j += 1
    dur = float(ts[j - 1] - ts[i])
    has_landing = j < n
    if dur >= MIN_FLIGHT_DURATION_S and i > 0:
      seg_z = pos[i:j, 2]
      apex_idx = int(i + np.argmax(seg_z))
      apex_z = float(pos[apex_idx, 2])
      land_tilt_deg = float(tilts_deg[j]) if has_landing else float(tilts_deg[j - 1])
      land_r_m = float(radial_xy[j]) if has_landing else float(radial_xy[j - 1])
      # Aerial L/R symmetry inside [i, j)
      pos_err = np.mean([np.abs(lr_mirror_diff_hw(q_arr[k])) for k in range(i, j)], axis=0)
      vel_err = np.mean([np.abs(lr_mirror_diff_hw(dq_arr[k])) for k in range(i, j)], axis=0)
      flights.append(
        {
          "index": len(flights) + 1,
          "takeoff_s": round(float(ts[i]), 3),
          "landing_s": round(float(ts[j]) if has_landing else float(ts[j - 1]), 3),
          "duration_s": round(dur, 3),
          "confirmed_landing": bool(has_landing and land_tilt_deg < 45.0),
          "base_apex_w_m": round(apex_z, 4),
          "dh_base_m": round(apex_z - stand_z0, 4),
          "landing_tilt_deg": round(land_tilt_deg, 2),
          "landing_xy_radius_m": round(land_r_m, 4),
          "flight_lr_pos_asym_mean_rad": round(float(np.mean(pos_err)), 4),
          "flight_lr_vel_asym_mean_rad_s": round(float(np.mean(vel_err)), 3),
        }
      )
    i = j

  confirmed = [f for f in flights if f["confirmed_landing"]]
  steady = confirmed[transient_bounces:] if len(confirmed) > transient_bounces else confirmed
  apex_vals = [f["base_apex_w_m"] for f in confirmed]
  steady_apex_vals = [f["base_apex_w_m"] for f in steady]

  elapsed_s = float(ts[-1])
  max_tilt_deg = float(np.max(tilts_deg))
  min_body_height_m = float(np.min(body_heights))
  tail_n = max(1, min(len(body_heights), 50))
  tail_body_height_m = float(np.mean(body_heights[-tail_n:]))
  tail_vz_rms = float(np.sqrt(np.mean(np.square(vel[-tail_n:, 2]))))
  fell_over = max_tilt_deg > 70.0
  # Belly collapse: resting motionless with tucked legs at end (not mid-air leg tuck!).
  collapsed_belly = (tail_body_height_m < 0.12 and tail_vz_rms < 0.15 and float(np.mean(ff_sum[-tail_n:])) > 1.0)
  survived_full = (elapsed_s >= target_duration_s - 0.25) and (not fell_over) and (not collapsed_belly)

  lr_pos_all = [f["flight_lr_pos_asym_mean_rad"] for f in flights]
  lr_vel_all = [f["flight_lr_vel_asym_mean_rad_s"] for f in flights]

  return {
    "surface_kind": surface_kind,
    "elapsed_active_s": round(elapsed_s, 3),
    "survived_20s": bool(survived_full),
    "fell_over": bool(fell_over),
    "collapsed_belly": bool(collapsed_belly),
    "max_tilt_deg": round(max_tilt_deg, 2),
    "min_body_height_m": round(min_body_height_m, 4),
    "tail_body_height_m": round(tail_body_height_m, 4),
    "max_xy_radius_m": round(float(np.max(radial_xy)), 4),
    "stand_base_z0_m": round(stand_z0, 4),
    "flight_count_total": len(flights),
    "flight_count_confirmed": len(confirmed),
    "bounces_all_base_z_m": [f["base_apex_w_m"] for f in confirmed],
    "bounces_first_8_base_z_m": [f["base_apex_w_m"] for f in confirmed[:8]],
    "best_base_apex_w_m": round(max(apex_vals), 4) if apex_vals else None,
    "best_dh_base_m": round(max(apex_vals) - stand_z0, 4) if apex_vals else None,
    "steady_n": len(steady_apex_vals),
    "steady_base_apex_w_mean_m": round(float(np.mean(steady_apex_vals)), 4) if steady_apex_vals else None,
    "steady_base_apex_w_std_m": round(float(np.std(steady_apex_vals)), 4) if steady_apex_vals else None,
    "steady_dh_base_mean_m": round(float(np.mean(steady_apex_vals) - stand_z0), 4) if steady_apex_vals else None,
    "flight_lr_pos_asym_mean_rad": round(float(np.mean(lr_pos_all)), 4) if lr_pos_all else None,
    "flight_lr_vel_asym_mean_rad_s": round(float(np.mean(lr_vel_all)), 3) if lr_vel_all else None,
    "min_foot_center_world_z_m": round(min_foot_center_z, 4) if math.isfinite(min_foot_center_z) else None,
    "min_foot_bottom_world_z_m": round(min_foot_bottom_z, 4) if math.isfinite(min_foot_bottom_z) else None,
    "low_stats": low_stats,
    "flights": flights,
  }


def run_ros_session(args: argparse.Namespace) -> int:
  import rclpy
  from core.driver import ControllerDriver
  from core.env import validate_simulation_environment
  from core.node import EvaluationNode
  from legged_rl_deploy.msg import DeployStatus
  from std_msgs.msg import String  # noqa: PLC0415
  from unitree_go.msg import LowCmd, LowState, SportModeState
  from unitree_mujoco.msg import EpisodeStatus

  bus_v_recon = 32.25 if args.bus_voltage is None else float(args.bus_voltage)

  class MaxHopEvalNode(EvaluationNode):
    def __init__(self, status_timeout: float) -> None:
      super().__init__(50.0, status_timeout, "max_hop_cpp_evaluator")
      self.low: LowState | None = None
      self.lowcmd: LowCmd | None = None
      self.sample: dict[str, Any] | None = None
      self.state_received_at: float | None = None
      self.trace_fh: Any = None
      self.phase = "setup"
      self.collect_low = False
      self.reset_low_stats()
      self.create_subscription(LowState, "/lowstate", self._on_low, 1)
      self.create_subscription(LowCmd, "/lowcmd", self._on_cmd, 1)
      self.create_subscription(SportModeState, "/sportmodestate", self._on_sport, 1)
      self.create_subscription(String, "/unitree_mujoco/bus_telemetry", self._on_bus_tlm, 1)

    def reset_low_stats(self) -> None:
      self.low_samples = 0
      self.tau_peak = np.zeros(MOTOR_COUNT, dtype=float)
      self.dq_peak = np.zeros(MOTOR_COUNT, dtype=float)
      self.limit_pen_max = 0.0
      self.limit_pen_by_joint = np.zeros(MOTOR_COUNT, dtype=float)
      self.limit_clearance_min = float("inf")
      self.limit_clearance_by_joint = np.full(MOTOR_COUNT, float("inf"), dtype=float)
      self.limit_violated_samples = 0
      self.power_v_max = float("-inf")
      self.power_v_min = float("inf")
      self.power_a_max = float("-inf")
      self.power_a_min = float("inf")
      self.ibus_hw_max = float("-inf")
      self.ibus_hw_min = float("inf")
      self.ibus_hw_ge85_samples = 0
      self.ibus_train_max = float("-inf")
      self.ibus_train_min = float("inf")
      self.ibus_train_cap100_samples = 0
      self.ibus_train_regen25_samples = 0
      self.bus_tlm_samples = 0
      self.tlm_tripped = False
      self.tlm_trip_reason = ""
      self.tlm_v_eff_min = float("inf")
      self.tlm_v_eff_max = float("-inf")
      self.tlm_regen_over15_substeps_max = 0
      self.tlm_motor_ibus_max = 0.0
      self.tlm_motor_over10_substeps_max = 0
      self.tlm_limit_pen_max = 0.0
      self.tlm_limit_clearance_min = float("inf")
      self.tlm_limit_viol_rate = 0.0

    def low_summary(self) -> dict[str, Any]:
      n = max(1, self.low_samples)
      has_tlm = self.bus_tlm_samples > 0
      low_pen_max = float(self.limit_pen_max) if self.low_samples else None
      low_clr_min = (
        float(self.limit_clearance_min)
        if self.low_samples and math.isfinite(self.limit_clearance_min)
        else None
      )
      low_viol_rate = (self.limit_violated_samples / n) if self.low_samples else None
      eff_pen = max(self.tlm_limit_pen_max, self.limit_pen_max) if has_tlm else self.limit_pen_max
      if has_tlm and math.isfinite(self.tlm_limit_clearance_min):
        eff_clr: float | None = (
          min(self.tlm_limit_clearance_min, low_clr_min)
          if low_clr_min is not None
          else float(self.tlm_limit_clearance_min)
        )
      else:
        eff_clr = low_clr_min
      eff_viol = self.tlm_limit_viol_rate if has_tlm else (self.limit_violated_samples / n)
      gate_tier = _limit_gate_tier(eff_pen, eff_clr, worst_case_bias=False) if (has_tlm or self.low_samples) else None
      v_min_eff = (
        round(float(self.tlm_v_eff_min), 3)
        if has_tlm and math.isfinite(self.tlm_v_eff_min)
        else (round(float(self.power_v_min), 3) if self.low_samples else None)
      )
      v_max_eff = (
        round(float(self.tlm_v_eff_max), 3)
        if has_tlm and math.isfinite(self.tlm_v_eff_max)
        else (round(float(self.power_v_max), 3) if self.low_samples else None)
      )
      return {
        "samples": self.low_samples,
        "bus_tlm_samples": self.bus_tlm_samples,
        "abs_max_hip_thigh_nm": round(float(self.tau_peak[HIP_THIGH_IDX].max()), 3) if self.low_samples else None,
        "abs_max_calf_nm": round(float(self.tau_peak[CALF_IDX].max()), 3) if self.low_samples else None,
        "max_vel_hip_rad_s": round(float(self.dq_peak[HIP_IDX].max()), 2) if self.low_samples else None,
        "max_vel_thigh_rad_s": round(float(self.dq_peak[THIGH_IDX].max()), 2) if self.low_samples else None,
        "max_vel_calf_rad_s": round(float(self.dq_peak[CALF_IDX].max()), 2) if self.low_samples else None,
        "max_limit_penetration_rad": round(float(eff_pen), 4) if (has_tlm or self.low_samples) else None,
        "min_limit_clearance_rad": round(float(eff_clr), 4) if eff_clr is not None else None,
        "limit_violation_step_frac": round(float(eff_viol), 5) if (has_tlm or self.low_samples) else None,
        "limit_gate_tier": gate_tier,
        "limit_gate_scheme": "scheme1_nominal" if gate_tier is not None else None,
        "max_joint_limit_penetration_rad": round(low_pen_max, 4) if low_pen_max is not None else None,
        "min_joint_limit_clearance_rad": round(low_clr_min, 4) if low_clr_min is not None else None,
        "limit_violation_rate": round(float(low_viol_rate), 5) if low_viol_rate is not None else None,
        "lowstate_power_v_min": round(float(self.power_v_min), 3) if self.low_samples else None,
        "lowstate_power_v_max": round(float(self.power_v_max), 3) if self.low_samples else None,
        "lowstate_power_a_max": round(float(self.power_a_max), 2) if self.low_samples else None,
        "lowstate_power_a_min": round(float(self.power_a_min), 2) if self.low_samples else None,
        "bus_trip_triggered": bool(self.tlm_tripped),
        "bus_trip_reason": self.tlm_trip_reason or None,
        "v_eff_min_v": v_min_eff,
        "v_eff_max_v": v_max_eff,
        "max_regen_sustained_gt15a_s": round(self.tlm_regen_over15_substeps_max * 0.002, 4) if has_tlm else None,
        "max_single_motor_ibus_a": round(float(self.tlm_motor_ibus_max), 2) if has_tlm else None,
        "max_single_motor_gt10a_window_s": round(self.tlm_motor_over10_substeps_max * 0.002, 4) if has_tlm else None,
        "ibus_hw85_max_a": round(float(self.ibus_hw_max), 2) if self.low_samples else None,
        "ibus_hw85_min_a": round(float(self.ibus_hw_min), 2) if self.low_samples else None,
        "ibus_hw85_gt85_rate": round(self.ibus_hw_ge85_samples / n, 5) if self.low_samples else None,
        "ibus_train_max_a": round(float(self.ibus_train_max), 2) if self.low_samples else None,
        "ibus_train_min_a": round(float(self.ibus_train_min), 2) if self.low_samples else None,
        "ibus_train_ge100_rate": round(self.ibus_train_cap100_samples / n, 5) if self.low_samples else None,
        "ibus_train_lt_m25_rate": round(self.ibus_train_regen25_samples / n, 5) if self.low_samples else None,
      }

    def _on_bus_tlm(self, msg: String) -> None:
      if not self.collect_low:
        return
      try:
        tlm = json.loads(msg.data)
      except json.JSONDecodeError:
        return
      if not tlm.get("valid", False):
        return
      self.bus_tlm_samples += 1
      vv = float(tlm.get("voltage_v", 0.0))
      if vv > 0.0:
        self.tlm_v_eff_min = min(self.tlm_v_eff_min, vv)
        self.tlm_v_eff_max = max(self.tlm_v_eff_max, vv)
      if tlm.get("tripped", False):
        self.tlm_tripped = True
        if not self.tlm_trip_reason:
          self.tlm_trip_reason = str(tlm.get("trip_reason", ""))
      self.tlm_regen_over15_substeps_max = max(
        self.tlm_regen_over15_substeps_max, int(tlm.get("regen_overcurrent_substeps", 0))
      )
      self.tlm_motor_ibus_max = max(
        self.tlm_motor_ibus_max, float(tlm.get("max_motor_bus_current_a", 0.0))
      )
      self.tlm_motor_over10_substeps_max = max(
        self.tlm_motor_over10_substeps_max, int(tlm.get("motor_over10_substeps", 0))
      )
      self.tlm_limit_pen_max = max(
        self.tlm_limit_pen_max, float(tlm.get("max_limit_penetration_rad", 0.0))
      )
      if "min_limit_clearance_rad" in tlm and tlm["min_limit_clearance_rad"] is not None:
        self.tlm_limit_clearance_min = min(
          self.tlm_limit_clearance_min, float(tlm["min_limit_clearance_rad"])
        )
      self.tlm_limit_viol_rate = float(tlm.get("limit_violation_rate", self.tlm_limit_viol_rate))

    def _on_low(self, msg: LowState) -> None:
      self.low = msg
      if not self.collect_low:
        return
      q = np.array([float(m.q) for m in msg.motor_state[:MOTOR_COUNT]], dtype=float)
      dq = np.array([float(m.dq) for m in msg.motor_state[:MOTOR_COUNT]], dtype=float)
      tau = np.array([float(m.tau_est) for m in msg.motor_state[:MOTOR_COUNT]], dtype=float)
      if q.size != MOTOR_COUNT:
        return
      self.low_samples += 1
      self.tau_peak = np.maximum(self.tau_peak, np.abs(tau))
      self.dq_peak = np.maximum(self.dq_peak, np.abs(dq))

      clr = np.minimum(q - Q_LOW_HW, Q_HIGH_HW - q)
      pen = np.maximum(-clr, 0.0)
      min_clr = float(np.min(clr))
      if min_clr < self.limit_clearance_min:
        self.limit_clearance_min = min_clr
      self.limit_clearance_by_joint = np.minimum(self.limit_clearance_by_joint, clr)
      max_pen = float(np.max(pen))
      if max_pen > self.limit_pen_max:
        self.limit_pen_max = max_pen
      self.limit_pen_by_joint = np.maximum(self.limit_pen_by_joint, pen)
      if max_pen > SCHEME1_PENETRATION_TOL_RAD:
        self.limit_violated_samples += 1

      pv = float(msg.power_v)
      self.power_v_max = max(self.power_v_max, pv)
      self.power_v_min = min(self.power_v_min, pv)
      pa = float(msg.power_a)
      self.power_a_max = max(self.power_a_max, pa)
      self.power_a_min = min(self.power_a_min, pa)

      i_hw = compute_bus_current_a(
        tau, dq, bus_v=bus_v_recon, r_eq=0.2290, idle_w=45.0, eta_drive=1.0, eta_regen=1.0, r_batt=0.036
      )
      i_tr = compute_bus_current_a(
        tau, dq, bus_v=28.8, r_eq=0.2774, idle_w=21.0, eta_drive=0.85, eta_regen=0.85
      )
      self.ibus_hw_max = max(self.ibus_hw_max, i_hw)
      self.ibus_hw_min = min(self.ibus_hw_min, i_hw)
      if i_hw > 85.0:
        self.ibus_hw_ge85_samples += 1
      self.ibus_train_max = max(self.ibus_train_max, i_tr)
      self.ibus_train_min = min(self.ibus_train_min, i_tr)
      if i_tr >= 99.5:
        self.ibus_train_cap100_samples += 1
      if i_tr < -25.0:
        self.ibus_train_regen25_samples += 1

    def _on_cmd(self, msg: LowCmd) -> None:
      self.lowcmd = msg

    def _on_sport(self, msg: SportModeState) -> None:
      if self.low is None:
        return
      self.state_received_at = time.monotonic()
      low = self.low
      feet = np.asarray(msg.foot_position_body, dtype=float).reshape(4, 3)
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
        "power_v": float(low.power_v),
        "power_a": float(low.power_a),
        "keys": int(self.command.keys),
        "phase": self.phase,
      }
      if self.trace_fh is not None:
        self.trace_fh.write(json.dumps(self.sample) + "\n")

    def extra_freshness(self) -> dict[str, float | None]:
      return {"robot state": self.state_received_at}

    def preflight_extra_ready(self) -> bool:
      return self.sample is not None

  class MaxHopDriver(ControllerDriver):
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
        description="settled FIX_STAND",
        fail_on_estop=True,
      )
      # Arm episode BEFORE entering policy so allow_bus_trip is active from substep 0.
      self.arm_episode(resp.episode_id)
      return int(resp.episode_id)

    def _enter_high_controller(
      self, *, keys_on_press: int, keys_on_release: int, description: str
    ) -> None:
      baseline_reset_sequence = self.node.deploy_status.policy_reset_sequence
      self.node.set_command(keys=keys_on_press, ly=0.0)
      self.node.pump(self.args.button_hold)
      self.node.set_command(keys=keys_on_release, ly=0.0)

      def policy_is_ready() -> bool:
        status = self.node.deploy_status
        return (
          status.controller_state == DeployStatus.CONTROLLER_STATE_HIGH_CONTROLLER
          and status.policy_reset_sequence > baseline_reset_sequence
          and status.policy_output_valid
        )

      try:
        self.node.wait_until(
          policy_is_ready,
          timeout=self.args.transition_timeout,
          description=description,
          fail_on_estop=True,
        )
      except SafetyStop as error:
        raise TrialFailure("DEPLOY_ESTOP", str(error)) from error
      except TransitionTimeout as error:
        raise TrialFailure("POLICY_START_TIMEOUT", str(error)) from error

    def enter_policy_in_wait(self, wait_hold_s: float) -> None:
      """Enter HIGH_CONTROLLER in WAIT_COMMAND (KEY_START only, KEY_A=0) and settle for wait_hold_s."""
      self.node.phase = "wait_hold"
      self._enter_high_controller(
        keys_on_press=KEY_START,
        keys_on_release=0,
        description="reset and valid HIGH_CONTROLLER policy in WAIT_COMMAND",
      )
      if wait_hold_s > 0.0:
        self.node.pump(wait_hold_s)

    def enter_policy_with_hop(self) -> None:
      # Keep KEY_A asserted continuously across START release -> zero WAIT ticks.
      self._enter_high_controller(
        keys_on_press=KEY_START | KEY_A,
        keys_on_release=KEY_A,
        description="reset and valid HIGH_CONTROLLER policy (KEY_A held)",
      )

    def collect_hop_window(
      self, duration_s: float, *, wait_hold_s: float
    ) -> tuple[list[dict[str, Any]], str | None]:
      self.node.reset_low_stats()
      self.node.collect_low = True
      if wait_hold_s > 0.0:
        self.enter_policy_in_wait(wait_hold_s)
        self.node.phase = "max_hop"
        self.node.set_command(keys=KEY_A, ly=0.0)
        if getattr(self.args, "tap_a", False):
          # Operator taps A once and lets go (latched joystick_buttons configs).
          self.node.pump(self.args.button_hold)
          self.node.set_command(keys=0, ly=0.0)
      else:
        self.node.phase = "max_hop"
        self.enter_policy_with_hop()

      samples: list[dict[str, Any]] = []
      if self.node.sample is not None:
        samples.append(self.node.sample.copy())
      start_t = float(self.node.sample["t"])
      last_t = start_t
      fall_started_t: float | None = None
      collapse_started_t: float | None = None
      early_reason: str | None = None
      wall_deadline = time.monotonic() + duration_s * 6.0 + 15.0

      while float(self.node.sample["t"]) - start_t < duration_s:
        self.node.spin_once(0.002)
        self.node.assert_fresh()
        if not self.node.deploy_status.safety_ok:
          early_reason = f"DEPLOY_ESTOP:{self.node.deploy_status.last_fault!r}"
          break
        if time.monotonic() > wall_deadline:
          early_reason = "CLOCK_STALLED"
          break
        s = self.node.sample
        st = float(s["t"])
        release_s = getattr(self.args, "release_hop_after_s", None)
        if release_s is not None and self.node.phase == "max_hop" and st - start_t >= release_s:
          # Operator lets go of A: the joystick_buttons term returns to WAIT_COMMAND.
          self.node.phase = "released"
          self.node.set_command(keys=0, ly=0.0)
        if st > last_t:
          last_t = st
          samples.append(s.copy())
          tilt_deg = math.degrees(body_tilt(s["quat"]))
          R = rotation(s["quat"])
          fb = np.asarray(s["foot_pos_b"], dtype=float).reshape(4, 3)
          bh = float(-np.mean(R[2, :] @ fb.T))
          if tilt_deg > 72.0:
            if fall_started_t is None:
              fall_started_t = st
            elif st - fall_started_t >= 1.5:
              early_reason = "FELL_OVER_sustained_1.5s"
              break
          else:
            fall_started_t = None
          vz = float(s["velocity"][2])
          ff_tot = float(sum(s["foot_force"][:4]))
          if bh < 0.11 and abs(vz) < 0.20 and ff_tot > 1.0:
            if collapse_started_t is None:
              collapse_started_t = st
            elif st - collapse_started_t >= 1.5:
              early_reason = "COLLAPSED_BELLY_sustained_1.5s"
              break
          else:
            collapse_started_t = None

      self.node.collect_low = False
      self.node.set_command(keys=0)
      return samples, early_reason

  domain = validate_simulation_environment()
  args.output.mkdir(parents=True, exist_ok=True)
  rclpy.init(args=[])
  node = MaxHopEvalNode(args.status_timeout)
  driver = MaxHopDriver(node, args)
  trials_out: list[dict[str, Any]] = []

  try:
    node.wait_for_preflight(25.0)
    node.publishing_enabled = True
    for t_idx in range(args.trials):
      trace_path = args.output / f"trial_{t_idx:02d}.trace.jsonl"
      try:
        driver.reset_and_enter_high()
        with trace_path.open("w", encoding="utf-8") as tfh:
          node.trace_fh = tfh
          samples, early_reason = driver.collect_hop_window(
            args.duration_s, wait_hold_s=args.wait_hold_s
          )
        node.trace_fh = None
        scored = extract_flights_and_score(
          samples,
          node.low_summary(),
          surface_kind=args.surface_kind,
          target_duration_s=args.duration_s,
        )
        scored["trial"] = t_idx
        scored["wait_hold_s"] = args.wait_hold_s
        scored["early_stop_reason"] = early_reason
        scored["safety_ok"] = bool(node.deploy_status.safety_ok)
        trials_out.append(scored)
        print(
          json.dumps(
            {
              "trial": t_idx,
              "survived": scored["survived_20s"],
              "flights": scored["flight_count_confirmed"],
              "steady_apex": scored["steady_base_apex_w_mean_m"],
              "best_apex": scored["best_base_apex_w_m"],
              "ibus_hw_max": scored["low_stats"]["ibus_hw85_max_a"],
              "bus_trip": scored["low_stats"]["bus_trip_triggered"],
              "limit_gate": scored["low_stats"]["limit_gate_tier"],
            }
          ),
          flush=True,
        )
      except (EvaluationError, TrialFailure, TransitionTimeout, SafetyStop) as exc:
        node.collect_low = False
        node.trace_fh = None
        trials_out.append(
          {
            "trial": t_idx,
            "survived_20s": False,
            "early_stop_reason": f"runtime_error:{exc}",
            "low_stats": node.low_summary(),
          }
        )
      try:
        driver.pulse(KEY_SELECT)
      except Exception:
        pass
  finally:
    node.collect_low = False
    node.trace_fh = None
    if node.publishing_enabled and rclpy.ok():
      node.set_command()
    (args.output / "session_summary.json").write_text(
      json.dumps(
        {
          "label": args.label,
          "ros_domain": domain,
          "duration_s": args.duration_s,
          "trials": trials_out,
        },
        indent=2,
      )
      + "\n",
      encoding="utf-8",
    )
    node.destroy_node()
    rclpy.shutdown()

  return 0


def _run_one_stack(
  *,
  name: str,
  sim_eval: Path,
  policy_rel: str,
  surface_kind: str,
  out_root: Path,
  env: dict[str, str],
  args: argparse.Namespace,
  trials: int,
  video_path: Path | None = None,
  extra_sim_args: list[str] | None = None,
) -> dict[str, Any]:
  sub_out = out_root / name
  sub_out.mkdir(parents=True, exist_ok=True)
  sim_cfg = str(WS_DIR / "src/unitree_mujoco/simulate/config/go2.yaml")
  sim_log_path = sub_out / "simulator.log"
  ctl_log_path = sub_out / "controller.log"
  sim_log = sim_log_path.open("w", encoding="utf-8")
  ctl_log = ctl_log_path.open("w", encoding="utf-8")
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
      "--episode-timeout",
      "45.0",
      "--no-viewer",
      "--no-joystick",
      *(extra_sim_args or []),
    ]
    if video_path is not None:
      video_path.parent.mkdir(parents=True, exist_ok=True)
      sim_cmd.extend(
        [
          "--record-video",
          str(video_path),
          "--record-width",
          "1280",
          "--record-height",
          "720",
          "--record-fps",
          "50",
        ]
      )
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
      "--surface-kind",
      surface_kind,
      "--output",
      str(sub_out / "eval"),
      "--trials",
      str(trials),
      "--duration-s",
      str(args.duration_s),
      "--wait-hold-s",
      str(args.wait_hold_s),
      "--settle-time",
      str(2.0 if surface_kind == "ground" else args.settle_time),
      "--reset-ready-timeout",
      str(args.reset_ready_timeout),
    ]
    if args.bus_voltage is not None:
      eval_cmd.extend(["--bus-voltage", str(args.bus_voltage)])
    if getattr(args, "tap_a", False):
      eval_cmd.append("--tap-a")
    if getattr(args, "release_hop_after_s", None) is not None:
      eval_cmd.extend(["--release-hop-after-s", str(args.release_hop_after_s)])
    subprocess.run(eval_cmd, cwd=str(WS_DIR), env=env, check=False)
  finally:
    _stop_proc_group(ctl_proc)
    _stop_proc_group(sim_proc)
    ctl_log.close()
    sim_log.close()
    time.sleep(0.6)

  trip_events = parse_simulator_trip_events(sim_log_path)
  summary_file = sub_out / "eval" / "session_summary.json"
  summary: dict[str, Any] = (
    json.loads(summary_file.read_text(encoding="utf-8"))
    if summary_file.exists()
    else {"label": name, "trials": []}
  )
  summary["bus_trip_events"] = trip_events
  summary["bus_tripped_any"] = bool(trip_events)
  summary["sim_eval"] = str(sim_eval)
  summary["extra_sim_args"] = list(extra_sim_args or [])
  summary["policy_rel"] = policy_rel
  if video_path is not None:
    summary["video_path"] = str(video_path)
  # Attach per-trial trip flag in order if counts match, plus aggregate.
  for i, tr in enumerate(summary.get("trials", [])):
    if i < len(trip_events):
      tr["bus_trip"] = trip_events[i]
  summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  return summary


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--output",
    type=Path,
    default=WS_DIR / "results" / "trampoline" / "max_hop_v3_sim2sim_20261127",
  )
  p.add_argument(
    "--run-mode",
    choices=("strict85a", "clamp100a", "both", "single"),
    default=None,
    help="Orchestrate C++ unitree_mujoco + legged_rl_deploy_node automatically.",
  )
  p.add_argument("--name", type=str, default="single_run")
  p.add_argument(
    "--sim-eval",
    type=Path,
    default=WS_DIR / "src/unitree_mujoco/simulate/config/eval_go2.yaml",
  )
  p.add_argument("--bed", type=str, default="l2_r3")
  p.add_argument("--boost", action="store_true", default=False)
  p.add_argument("--policy-rel", type=str, default=None)
  p.add_argument("--surface-kind", choices=("ground", "bed"), default="bed")
  p.add_argument("--trials", type=positive_int, default=3)
  p.add_argument("--duration-s", type=positive_float, default=20.0)
  p.add_argument(
    "--wait-hold-s",
    type=float,
    default=0.6,
    help="HIGH_CONTROLLER WAIT_COMMAND hold duration before KEY_A (0.6 s = 30 ticks; 建议值，未经用户确认)",
  )
  p.add_argument(
    "--ground-foot-001",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use --bed ground_001 (0.01 s foot contact XML) for ground runs; --no-ground-foot-001 uses legacy ground.",
  )
  p.add_argument(
    "--bus-voltage",
    type=float,
    default=None,
    help="Override unitree_mujoco --motor-bus-voltage <V> (e.g. 32.25 / 30.5 / 28.8).",
  )
  p.add_argument(
    "--release-hop-after-s",
    type=float,
    default=None,
    help="Release KEY_A this many seconds after the hop window starts (WAIT_COMMAND again), to test stopping.",
  )
  p.add_argument(
    "--tap-a",
    action="store_true",
    help="Tap KEY_A once (button-hold seconds) instead of holding it; for latched joystick_buttons configs.",
  )
  p.add_argument("--settle-time", type=positive_float, default=2.6)
  p.add_argument("--reset-ready-timeout", type=positive_float, default=15.0)
  p.add_argument("--button-hold", type=positive_float, default=0.06)
  p.add_argument("--status-timeout", type=positive_float, default=2.5)
  p.add_argument("--service-timeout", type=positive_float, default=5.0)
  p.add_argument("--transition-timeout", type=positive_float, default=8.0)
  p.add_argument("--domain-id", type=int, default=94)
  p.add_argument("--record-videos", action="store_true")
  p.add_argument("--label", type=str, default="run")
  args = p.parse_args()

  if args.run_mode is None:
    raise SystemExit(run_ros_session(args))

  out_root = args.output.resolve()
  out_root.mkdir(parents=True, exist_ok=True)
  env = _ros_loopback_env(args.domain_id)
  vid_dir = out_root / "videos"
  pol_ground = "src/legged_rl_deploy/policies/go2/trampoline/config_max_hop_ground_v3.yaml"
  pol_l1 = "src/legged_rl_deploy/policies/go2/trampoline/config_max_hop_l1_v3.yaml"
  bus_v_args = ["--motor-bus-voltage", str(args.bus_voltage)] if args.bus_voltage is not None else []
  ground_bed = "ground_001" if args.ground_foot_001 else "ground"

  if args.run_mode == "single":
    if args.policy_rel is None:
      raise SystemExit("--run-mode single requires --policy-rel")
    vpath = (vid_dir / f"{args.name}.mp4") if args.record_videos else None
    single_sim_args: list[str] = []
    if args.bed:
      single_sim_args.extend(["--bed", args.bed])
    if args.boost:
      single_sim_args.append("--boost")
    single_sim_args.extend(bus_v_args)
    res = _run_one_stack(
      name=args.name,
      sim_eval=args.sim_eval,
      policy_rel=args.policy_rel,
      surface_kind=args.surface_kind,
      out_root=out_root,
      env=env,
      args=args,
      trials=1 if args.record_videos else args.trials,
      video_path=vpath,
      extra_sim_args=single_sim_args,
    )
    print(json.dumps(res, indent=2))
    return

  boost_args = ["--boost"] if args.boost else []
  specs_strict = [
    ("strict85a_ground_v3", ground_bed, pol_ground, "ground", ["--bed", ground_bed, *boost_args, *bus_v_args]),
    ("strict85a_l1_v3", "l1", pol_l1, "bed", ["--bed", "l1", *boost_args, *bus_v_args]),
    ("strict85a_l2_43_v3", "l2_43", pol_l1, "bed", ["--bed", "l2_43", *boost_args, *bus_v_args]),
    ("strict85a_l2_61_v3", "l2_61", pol_l1, "bed", ["--bed", "l2_61", *boost_args, *bus_v_args]),
    ("strict85a_l2_73_v3", "l2_r3", pol_l1, "bed", ["--bed", "l2_r3", *boost_args, *bus_v_args]),
  ]
  clamp100_flags = ["--motor-bus-limit-action", "clamp", "--motor-bus-current-limit", "100.0"]
  specs_clamp = [
    ("clamp100a_ground_v3", ground_bed, pol_ground, "ground", ["--bed", ground_bed, *boost_args, *bus_v_args, *clamp100_flags]),
    ("clamp100a_l1_v3", "l1", pol_l1, "bed", ["--bed", "l1", *boost_args, *bus_v_args, *clamp100_flags]),
    ("clamp100a_l2_43_v3", "l2_43", pol_l1, "bed", ["--bed", "l2_43", *boost_args, *bus_v_args, *clamp100_flags]),
    ("clamp100a_l2_61_v3", "l2_61", pol_l1, "bed", ["--bed", "l2_61", *boost_args, *bus_v_args, *clamp100_flags]),
    ("clamp100a_l2_73_v3", "l2_r3", pol_l1, "bed", ["--bed", "l2_r3", *boost_args, *bus_v_args, *clamp100_flags]),
  ]

  specs: list[tuple[str, str, str, str, list[str]]] = []
  if args.run_mode in ("strict85a", "both"):
    specs.extend(specs_strict)
  if args.run_mode in ("clamp100a", "both"):
    specs.extend(specs_clamp)

  results: list[dict[str, Any]] = []
  for name, bed_preset, pol_rel, skind, extra_args in specs:
    print(f"\n[CPP MAX_HOP] {name} (trials={args.trials}, eval={args.sim_eval.name}, bed={bed_preset}) ...", flush=True)
    res = _run_one_stack(
      name=name,
      sim_eval=args.sim_eval,
      policy_rel=pol_rel,
      surface_kind=skind,
      out_root=out_root,
      env=env,
      args=args,
      trials=args.trials,
      video_path=None,
      extra_sim_args=extra_args,
    )
    results.append(res)
    if args.record_videos:
      vname = f"{name}.mp4"
      print(f"[CPP VIDEO] Recording {name}_video -> {vname} ...", flush=True)
      vres = _run_one_stack(
        name=f"{name}_video",
        sim_eval=args.sim_eval,
        policy_rel=pol_rel,
        surface_kind=skind,
        out_root=out_root,
        env=env,
        args=args,
        trials=1,
        video_path=vid_dir / vname,
        extra_sim_args=extra_args,
      )
      results.append(vres)

  summary_name = f"cpp_summary_{args.run_mode}.json"
  out_json = out_root / summary_name
  out_json.write_text(
    json.dumps(
      {
        "suite": f"max_hop_v3_{args.run_mode}",
        "ros_domain": args.domain_id,
        "disclaimer": (
          "Diagnostic sim2sim verification in C++ unitree_mujoco (2 ms, Go2 16.514412 kg, "
          "28.8 V 4Q GO-M8010-6 curve, R_batt=0.036 Ohm) driven by C++ legged_rl_deploy_node; "
          "not proof of physical hardware safety."
        ),
        "runs": results,
      },
      indent=2,
    )
    + "\n",
    encoding="utf-8",
  )
  print(f"\n[DONE] Wrote {out_json}", flush=True)


if __name__ == "__main__":
  main()
