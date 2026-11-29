#!/usr/bin/env python3
"""Automated C++ ROS 2 + unitree_mujoco L1 trampoline sim2sim evaluator & showcase recorder.

Uses ``legged_rl_deploy/eval/core`` (``EvaluationNode`` + ``ControllerDriver``) with zero
Python-side policy inference: the real C++ ``legged_rl_deploy_node`` drives ``unitree_mujoco``
(``scene_trampoline.xml`` with ``--bed l2_r3``/``l1``) over isolated CycloneDDS loopback.

Execution modes:
1. Direct ROS evaluator mode (``--run-suite`` omitted): attaches to an already-running stack.
2. Full suite orchestrator mode (``--run-suite stock|pump|boost|full|all|showcase``):
   - ``all`` runs ``fsm_stock_25``, ``fsm_pump_6``, and ``fsm_boost_9`` (40 FSM trials).
   - ``full`` runs ``fsm_28p8v_full_30`` (combined 28.8 V stock + pump FSM, 30 trials).
   - ``showcase`` records continuous FSM multi-skill demonstration videos via
     ``unitree_mujoco --record-video`` for stock, pump, and boost suites.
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
from typing import Any

import numpy as np

BUNDLE_DIR = Path(__file__).resolve().parents[1]
if (BUNDLE_DIR / "manifest.json").exists():
  REPO_DIR = BUNDLE_DIR.parents[2]
else:
  REPO_DIR = Path("/home/rkz/code/unitree_ws/src/legged_rl_deploy")
  BUNDLE_DIR = REPO_DIR / "policies" / "go2" / "suppermimic_trampoline"
WS_DIR = REPO_DIR.parents[1]
sys.path.insert(0, str(REPO_DIR / "eval"))

from core.errors import EvaluationError, SafetyStop, TransitionTimeout, TrialFailure
from core.keys import KEY_SELECT
from core.metrics import body_tilt, rotation, wrap_to_pi, yaw_twist
from core.util import positive_float, stamp_to_ns

BUTTON_BITS: dict[str, int] = {
  "R1": 1 << 0,
  "L1": 1 << 1,
  "start": 1 << 2,
  "select": 1 << 3,
  "R2": 1 << 4,
  "L2": 1 << 5,
  "F1": 1 << 6,
  "F2": 1 << 7,
  "A": 1 << 8,
  "B": 1 << 9,
  "X": 1 << 10,
  "Y": 1 << 11,
  "up": 1 << 12,
  "right": 1 << 13,
  "down": 1 << 14,
  "left": 1 << 15,
}

DIRECTION_AXIS_BODY: dict[str, tuple[float, float, float]] = {
  "none": (0.0, 0.0, 0.0),
  "up": (0.0, 0.0, 0.0),
  "front": (0.0, 1.0, 0.0),
  "back": (0.0, -1.0, 0.0),
  "left": (-1.0, 0.0, 0.0),
  "right": (1.0, 0.0, 0.0),
  "roll_left": (-1.0, 0.0, 0.0),
  "roll_right": (1.0, 0.0, 0.0),
}

# Hardware joint order: FR, FL, RR, RL; each leg is (hip, thigh, calf).
# 2026-11-29 user-confirmed: hip tightened from URDF +-60 deg (+-1.0472) to official Go2 +-48 deg (+-0.83776),
# pending urgent real-robot mechanical stop verification.
GO2_JOINT_LIMIT_LO_HW = np.asarray(
  [
    -0.83776, -1.5708, -2.7227,  # FR
    -0.83776, -1.5708, -2.7227,  # FL
    -0.83776, -0.5236, -2.7227,  # RR
    -0.83776, -0.5236, -2.7227,  # RL
  ],
  dtype=np.float64,
)
GO2_JOINT_LIMIT_HI_HW = np.asarray(
  [
    0.83776, 3.4907, -0.83776,   # FR
    0.83776, 3.4907, -0.83776,   # FL
    0.83776, 4.5379, -0.83776,   # RR
    0.83776, 4.5379, -0.83776,   # RL
  ],
  dtype=np.float64,
)
GO2_JOINT_NAMES_HW = (
  "FR_hip", "FR_thigh", "FR_calf",
  "FL_hip", "FL_thigh", "FL_calf",
  "RR_hip", "RR_thigh", "RR_calf",
  "RL_hip", "RL_thigh", "RL_calf",
)
KT_HW = np.asarray([0.63895, 0.63895, 1.2248] * 4, dtype=np.float64)  # 建议值，未经用户确认
R_EQ_OHM = 0.2290
# Scheme 1 gate (2026-11-29 user-confirmed principle: zero penetration + absorb +-0.025 rad encoder_bias;
# nominal green/yellow clearance split 0.050 / 0.030 rad adopted provisionally per 2026-11-29 user
# approval, NOT locked, pending real-robot 12-joint limit & encoder_bias measurement).
SCHEME1_NOMINAL_GREEN_CLEARANCE_RAD = 0.050  # 暂按此值执行，不锁死，待实物测量后复核
SCHEME1_NOMINAL_YELLOW_CLEARANCE_RAD = 0.030  # 暂按此值执行，不锁死，待实物测量后复核
SCHEME1_PENETRATION_TOL_RAD = 1e-6


def compute_electrical_and_limit_telemetry(
  samples: list[dict[str, Any]],
  *,
  worst_case_bias: bool = False,
) -> dict[str, Any]:
  """Score /lowstate DC-bus electrical, single-motor 10 A, and Scheme 1 joint-limit gates."""
  scheme_name = "scheme1_worst_bias" if worst_case_bias else "scheme1_nominal"
  if not samples:
    return {
      "bus_tripped": False,
      "peak_i_bus_a": 0.0,
      "min_i_bus_a": 0.0,
      "min_v_eff_v": 0.0,
      "max_v_eff_v": 0.0,
      "max_abs_qdot_rad_s": 0.0,
      "max_single_motor_ibus_a": 0.0,
      "max_single_motor_cont_gt10a_s": 0.0,
      "max_limit_penetration_rad": 0.0,
      "min_limit_clearance_rad": 0.0,
      "limit_violation_rate": 0.0,
      "limit_gate_tier_a": "green",
      "limit_gate_scheme": scheme_name,
      "worst_limit_joint": None,
      "worst_clearance_joint": None,
    }

  q = np.asarray([s["q"] for s in samples], dtype=np.float64)
  dq = np.asarray([s["dq"] for s in samples], dtype=np.float64)
  tau = np.asarray([s["tau_est"] for s in samples], dtype=np.float64)
  ts = np.asarray([s.get("t", 0.02 * i) for i, s in enumerate(samples)], dtype=np.float64)
  dt_arr = np.maximum(np.diff(ts, prepend=ts[0] - 0.02), 0.0)
  dt_arr[0] = float(np.median(dt_arr[1:])) if dt_arr.size > 1 else 0.02

  clr = np.minimum(q - GO2_JOINT_LIMIT_LO_HW[None, :], GO2_JOINT_LIMIT_HI_HW[None, :] - q)
  pen = np.maximum(-clr, 0.0)
  per_joint_max_pen = pen.max(axis=0)
  per_joint_min_clr = clr.min(axis=0)
  max_pen = float(per_joint_max_pen.max())
  min_clr = float(per_joint_min_clr.min())
  viol_rate = float((pen.max(axis=1) > SCHEME1_PENETRATION_TOL_RAD).mean())
  worst_pen_idx = int(np.argmax(per_joint_max_pen))
  worst_clr_idx = int(np.argmin(per_joint_min_clr))
  if worst_case_bias:
    tier = "green" if max_pen <= SCHEME1_PENETRATION_TOL_RAD else "red"
  else:
    if max_pen > SCHEME1_PENETRATION_TOL_RAD or min_clr < SCHEME1_NOMINAL_YELLOW_CLEARANCE_RAD:
      tier = "red"
    elif min_clr < SCHEME1_NOMINAL_GREEN_CLEARANCE_RAD:
      tier = "yellow"
    else:
      tier = "green"
  worst_idx = worst_pen_idx if max_pen > SCHEME1_PENETRATION_TOL_RAD else worst_clr_idx

  has_bus = any("power_v" in s for s in samples)
  if has_bus:
    pv = np.asarray([float(s.get("power_v", 32.25)) for s in samples], dtype=np.float64)
    i_bus = np.asarray([-float(s.get("bms_current_ma", 0.0)) / 1000.0 for s in samples], dtype=np.float64)
    tripped = bool(np.any(pv <= 0.1))
    live = pv > 0.1
    peak_i = float(np.max(i_bus))
    min_i = float(np.min(i_bus))
    min_v = float(np.min(pv[live])) if np.any(live) else 0.0
    max_v = float(np.max(pv[live])) if np.any(live) else 0.0
    p_mot = tau * dq + R_EQ_OHM * np.square(tau / KT_HW[None, :])
    i_mot = np.where(live[:, None], p_mot / np.maximum(pv[:, None], 1.0), 0.0)
  else:
    tripped = False
    peak_i = 0.0
    min_i = 0.0
    min_v = 0.0
    max_v = 0.0
    p_mot = tau * dq + R_EQ_OHM * np.square(tau / KT_HW[None, :])
    i_mot = p_mot / 32.25

  max_single_mot = float(np.max(np.abs(i_mot)))
  max_cont_s = 0.0
  for j in range(12):
    run_s = 0.0
    for ti in range(len(samples)):
      if abs(float(i_mot[ti, j])) > 10.0:
        run_s += float(dt_arr[ti])
        max_cont_s = max(max_cont_s, run_s)
      else:
        run_s = 0.0

  return {
    "bus_tripped": tripped,
    "peak_i_bus_a": round(peak_i, 2),
    "min_i_bus_a": round(min_i, 2),
    "min_v_eff_v": round(min_v, 3),
    "max_v_eff_v": round(max_v, 3),
    "max_abs_qdot_rad_s": round(float(np.max(np.abs(dq))), 2),
    "max_single_motor_ibus_a": round(max_single_mot, 2),
    "max_single_motor_cont_gt10a_s": round(max_cont_s, 3),
    "max_limit_penetration_rad": round(max_pen, 5),
    "min_limit_clearance_rad": round(min_clr, 5),
    "limit_violation_rate": round(viol_rate, 5),
    "limit_gate_tier_a": tier,
    "limit_gate_scheme": scheme_name,
    "worst_limit_joint": (
      GO2_JOINT_NAMES_HW[worst_idx]
      if (max_pen > SCHEME1_PENETRATION_TOL_RAD or tier != "green")
      else None
    ),
    "worst_clearance_joint": GO2_JOINT_NAMES_HW[worst_clr_idx],
  }

# Hardware joint order: FR, FL, RR, RL; each leg is hip, thigh, calf.
STAND_NOMINAL_HW = np.array(
  [0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8], dtype=float
)
PHASE_EPS = 1.0e-3
MOTOR_COUNT = 12


def parse_trigger_masks(trigger_str: str) -> tuple[int, int]:
  tokens = [tok.strip() for tok in trigger_str.split("+") if tok.strip()]
  if not tokens:
    raise ValueError(f"Empty trigger string: {trigger_str!r}")
  mod_mask = 0
  for tok in tokens[:-1]:
    if tok not in BUTTON_BITS:
      raise ValueError(f"Unknown button {tok!r} in {trigger_str!r}")
    mod_mask |= BUTTON_BITS[tok]
  trig = tokens[-1]
  if trig not in BUTTON_BITS:
    raise ValueError(f"Unknown button {trig!r} in {trigger_str!r}")
  return mod_mask, mod_mask | BUTTON_BITS[trig]


def pre_rotation_about_axis(up: np.ndarray, axis: np.ndarray) -> tuple[float, bool]:
  axis = np.asarray(axis, dtype=float)
  norm = float(np.linalg.norm(axis))
  if norm < 1.0e-9:
    return 0.0, True
  axis = axis / norm
  up = np.asarray(up, dtype=float)
  proj_up = up - axis * float(np.dot(up, axis))
  up_norm = float(np.linalg.norm(proj_up))
  upright = np.array([0.0, 0.0, 1.0])
  proj_upright = upright - axis * float(np.dot(upright, axis))
  upright_norm = float(np.linalg.norm(proj_upright))
  if up_norm < PHASE_EPS or upright_norm < PHASE_EPS:
    return 0.0, False
  ref = proj_up / up_norm
  base = proj_upright / upright_norm
  return (
    math.atan2(float(np.dot(axis, np.cross(base, ref))), float(np.dot(base, ref))),
    True,
  )


def phase_increment(
  up_prev: np.ndarray, up_curr: np.ndarray, axis: np.ndarray
) -> tuple[float, bool]:
  axis = np.asarray(axis, dtype=float)
  norm = float(np.linalg.norm(axis))
  if norm < 1.0e-9:
    return 0.0, True
  axis = axis / norm
  a = np.asarray(up_prev, dtype=float) - axis * float(np.dot(up_prev, axis))
  b = np.asarray(up_curr, dtype=float) - axis * float(np.dot(up_curr, axis))
  if float(np.linalg.norm(a)) < PHASE_EPS or float(np.linalg.norm(b)) < PHASE_EPS:
    return 0.0, False
  return math.atan2(float(np.dot(axis, np.cross(a, b))), float(np.dot(a, b))), True


def score_trampoline_stand_tail(
  samples: list[dict[str, Any]],
  tail_s: float = 1.2,
  pose_tol: tuple[float, float, float] = (0.28, 0.35, 0.38),
) -> dict[str, Any]:
  """Evaluate upright 4-foot standing stability on the L1 trampoline mat over ``tail_s``."""
  failures: list[str] = []
  if not samples:
    return {"success": False, "failures": ["no_samples"]}

  t_end = float(samples[-1]["t"])
  tail = [s for s in samples if float(s["t"]) >= t_end - tail_s]
  tail_dur = float(tail[-1]["t"]) - float(tail[0]["t"]) if len(tail) >= 2 else 0.0
  if tail_dur < tail_s - 0.10:
    failures.append("insufficient_tail")

  q = np.asarray([s["q"] for s in tail], dtype=float)
  q_err = np.abs(q.reshape(-1, 4, 3) - STAND_NOMINAL_HW.reshape(4, 3))
  q_err_mean = q_err.mean(axis=(0, 1))
  q_err_worst = q_err.max(axis=(0, 1))
  pose_ok = bool(np.all(q_err_worst <= np.asarray(pose_tol, dtype=float)))
  if not pose_ok:
    failures.append("pose_error")

  forces = np.asarray([s["foot_force"] for s in tail], dtype=float)
  loaded_frac = (forces >= 1.0).mean(axis=0)
  feet_ok = bool(np.all(loaded_frac >= 0.80))
  if not feet_ok:
    failures.append("foot_contact")

  dq = np.asarray([s["dq"] for s in tail], dtype=float)
  dq_rms = float(np.sqrt(np.mean(np.square(dq))))
  if dq_rms >= 1.8:
    failures.append("joint_velocity")

  z_world = np.asarray([s["position"][2] for s in tail], dtype=float)
  body_h = np.asarray([s["body_height"] for s in tail], dtype=float)
  tilts = np.asarray([body_tilt(s["quat"]) for s in tail], dtype=float)
  z_world_mean = float(np.mean(z_world))
  body_h_mean = float(np.mean(body_h))
  max_tilt = float(np.max(tilts))
  z_span = float(np.max(z_world) - np.min(z_world))

  # Coupled L1 standing world z sits near ~0.235..0.275 m due to -0.04 m mat sag;
  # body_height (relative to foot bottoms) sits near ~0.28..0.31 m.
  if z_world_mean < 0.19 or z_world_mean > 0.37:
    failures.append("base_world_z")
  if body_h_mean < 0.21 or body_h_mean > 0.37:
    failures.append("body_height")
  if max_tilt >= math.radians(20.0):
    failures.append("tilt")
  if z_span > 0.10:
    failures.append("height_oscillation")

  elec_lim = compute_electrical_and_limit_telemetry(samples)
  if elec_lim["bus_tripped"]:
    failures.append("bus_trip")
  if elec_lim["limit_gate_tier_a"] == "red":
    failures.append("joint_limit_tier_a_red")

  return {
    "success": len(failures) == 0,
    "failures": failures,
    "tail_duration_s": round(tail_dur, 3),
    "base_z_mean": round(z_world_mean, 4),
    "body_height_mean": round(body_h_mean, 4),
    "base_z_span": round(z_span, 4),
    "max_tilt_deg": round(math.degrees(max_tilt), 2),
    "dq_rms": round(dq_rms, 4),
    "pose_err_mean": [round(float(x), 4) for x in q_err_mean],
    "pose_err_worst": [round(float(x), 4) for x in q_err_worst],
    "foot_loaded_fraction": [round(float(x), 3) for x in loaded_frac],
    "electrical_limits": elec_lim,
  }


def score_trampoline_flip_trace(
  samples: list[dict[str, Any]],
  skill_meta: dict[str, Any],
  tail_s: float = 1.2,
) -> dict[str, Any]:
  """Score standing-start single/double/pumping flip + post-landing standing on L1 bed."""
  n_turns = int(skill_meta["n_turns"])
  n_bounces = int(skill_meta.get("n_bounces", 1 if n_turns > 0 else 0))
  direction = str(skill_meta["direction"])
  z_ref = float(skill_meta["z_apex_base_m"])

  if n_turns == 0 and (direction == "none" or n_bounces == 0):
    stand = score_trampoline_stand_tail(samples, tail_s=min(2.0, max(1.2, tail_s)))
    min_z = float(min(s["position"][2] for s in samples)) if samples else 0.0
    min_body_h = float(min(s["body_height"] for s in samples)) if samples else 0.0
    max_tilt_all = (
      float(max(body_tilt(s["quat"]) for s in samples)) if samples else math.pi
    )
    ok = bool(
      stand["success"]
      and min_z >= 0.18
      and min_body_h >= 0.21
      and max_tilt_all < math.radians(22.0)
    )
    failures = list(stand["failures"])
    if min_z < 0.18:
      failures.append("min_world_z_drop")
    if min_body_h < 0.21:
      failures.append("min_body_h_drop")
    if max_tilt_all >= math.radians(22.0):
      failures.append("transient_tilt")
    return {
      "success": ok,
      "failures": failures,
      "n_turns_expected": 0,
      "n_bounces_expected": 0,
      "min_base_z": round(min_z, 4),
      "min_body_height_m": round(min_body_h, 4),
      "max_tilt_all_deg": round(math.degrees(max_tilt_all), 2),
      "recovery_stand": stand,
    }

  failures: list[str] = []
  if len(samples) < 25:
    return {"success": False, "failures": ["too_few_samples"]}

  t0 = float(samples[0]["t"])
  anchor_candidates = [
    s
    for s in samples
    if float(s["t"]) - t0 <= 0.20
    and sum(int(v) for v in s["foot_force"]) > 0
    and body_tilt(s["quat"]) <= math.radians(25.0)
  ]
  anchor = anchor_candidates[0] if anchor_candidates else samples[0]
  yaw0 = yaw_twist(anchor["quat"])
  R0 = rotation(anchor["quat"])
  if yaw0 is None:
    yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
  pos0_xy = np.asarray(anchor["position"][:2], dtype=float)

  axis_body = np.asarray(DIRECTION_AXIS_BODY[direction], dtype=float)
  cy, sy = math.cos(yaw0), math.sin(yaw0)
  axis_world = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ axis_body

  angle, phase_ok = pre_rotation_about_axis(R0[:, 2], axis_world)
  prev_up = R0[:, 2]
  phase_skips = 0

  apex_z = float(samples[0]["position"][2])
  min_world_z = float(samples[0]["position"][2])
  upright_contact_body_heights: list[float] = []
  angle_by_idx: list[float] = []

  # Segment ALL contiguous airborne windows so pumping flips identify the flip flight separately.
  flights: list[dict[str, Any]] = []
  cur_air_start_idx: int | None = None

  for idx, s in enumerate(samples):
    t = float(s["t"])
    z = float(s["position"][2])
    apex_z = max(apex_z, z)
    min_world_z = min(min_world_z, z)
    R = rotation(s["quat"])
    if idx > 0:
      inc, ok = phase_increment(prev_up, R[:, 2], axis_world)
      if ok and abs(inc) < math.pi * 0.65:
        angle += inc
        prev_up = R[:, 2]
      elif not ok:
        phase_skips += 1
      else:
        phase_ok = False
    angle_by_idx.append(angle)

    foot_sum = sum(int(v) for v in s["foot_force"])
    has_loaded_foot = any(int(v) > 2 for v in s["foot_force"])
    # Measure loaded-foot clearance only during near-upright contact (< 40 deg, 建议值，未经用户确认)
    # so mid-tuck front-flip push-off (~59 deg pitch with rear feet lifted) is not flagged as bottom-out.
    if has_loaded_foot and body_tilt(s["quat"]) < math.radians(40.0):
      upright_contact_body_heights.append(float(s.get("loaded_body_height", s["body_height"])))

    airborne = foot_sum <= 2
    if airborne and cur_air_start_idx is None:
      cur_air_start_idx = idx
    elif not airborne and cur_air_start_idx is not None:
      st = float(samples[cur_air_start_idx]["t"])
      et = float(samples[idx - 1]["t"])
      dur = et - st
      if dur >= 0.12:
        d_ang = angle_by_idx[idx - 1] - angle_by_idx[cur_air_start_idx]
        f_apex = max(float(samples[j]["position"][2]) for j in range(cur_air_start_idx, idx))
        flights.append(
          {
            "start_idx": cur_air_start_idx,
            "end_idx": idx - 1,
            "start_t": st,
            "end_t": et,
            "dur": dur,
            "d_angle": d_ang,
            "apex_z": f_apex,
          }
        )
      cur_air_start_idx = None

  if cur_air_start_idx is not None:
    idx_end = len(samples) - 1
    st = float(samples[cur_air_start_idx]["t"])
    et = float(samples[idx_end]["t"])
    if et - st >= 0.12:
      d_ang = angle_by_idx[idx_end] - angle_by_idx[cur_air_start_idx]
      f_apex = max(float(samples[j]["position"][2]) for j in range(cur_air_start_idx, len(samples)))
      flights.append(
        {
          "start_idx": cur_air_start_idx,
          "end_idx": idx_end,
          "start_t": st,
          "end_t": et,
          "dur": et - st,
          "d_angle": d_ang,
          "apex_z": f_apex,
        }
      )

  min_air_req = 0.14 if n_turns <= 1 else 0.24
  if not flights:
    failures.append("no_airborne_phase")
    flip_flight = None
  else:
    flip_flight = (
      max(flights, key=lambda w: w["apex_z"])
      if n_turns == 0
      else max(flights, key=lambda w: abs(w["d_angle"]))
    )
    if flip_flight["dur"] < min_air_req:
      failures.append("insufficient_flip_airtime")
  if n_bounces > 1 and len(flights) < n_bounces:
    failures.append("insufficient_pump_bounces")

  touch_idx = len(samples) - 1
  if flip_flight is not None:
    for idx in range(flip_flight["end_idx"], len(samples)):
      if sum(int(v) for v in samples[idx]["foot_force"]) > 2:
        touch_idx = idx
        break

  angle_touch = angle_by_idx[touch_idx]
  angle_final = angle_by_idx[-1]
  target_angle = 2.0 * math.pi * n_turns

  if not phase_ok:
    failures.append("invalid_phase_tracking")
  # Initial downward contact on the upward-sloping compliant L1 cone can precede final untuck by ~90-105 deg
  # (115 deg initial contact tolerance / 0.06 m clearance / 1.65 m drift / -0.45 m floor: 建议值，未经用户确认);
  # final settled orientation must still finish within 30 deg of 2*pi*n_turns.
  if abs(angle_touch - target_angle) > math.radians(115.0):
    failures.append("touchdown_rotation_angle")
  if abs(angle_final - target_angle) > math.radians(30.0):
    failures.append("final_rotation_angle")

  apex_tol = 0.15 if n_turns <= 1 else 0.20
  apex_err = abs(apex_z - z_ref)
  if apex_err > apex_tol:
    failures.append("apex_height")

  # Mat compliance lowers world base_z during bounce compression (down to ~0 m), so separate
  # safety-floor clearance (world z > -0.45 m) from upright stance bottom-out check.
  if min_world_z <= -0.45:
    failures.append("near_safety_floor")
  min_upright_clear = min(upright_contact_body_heights) if upright_contact_body_heights else 0.0
  if min_upright_clear < 0.06:
    failures.append("stance_bottomed_out")

  final_s = samples[-1]
  xy_drift = float(np.linalg.norm(np.asarray(final_s["position"][:2], dtype=float) - pos0_xy))
  if xy_drift > 1.65:
    failures.append("off_mat_xy_drift")

  yaw_final = yaw_twist(final_s["quat"])
  yaw_err = wrap_to_pi(yaw_final - yaw0) if yaw_final is not None else math.pi
  if abs(yaw_err) > math.radians(45.0):
    failures.append("final_yaw")

  recovery = score_trampoline_stand_tail(samples, tail_s=tail_s)
  if not recovery["success"]:
    failures.extend(f"recovery_{f}" for f in recovery["failures"])

  elec_lim = compute_electrical_and_limit_telemetry(samples)
  if elec_lim["bus_tripped"] and "bus_trip" not in failures:
    failures.append("bus_trip")
  if elec_lim["limit_gate_tier_a"] == "red" and "joint_limit_tier_a_red" not in failures:
    failures.append("joint_limit_tier_a_red")

  return {
    "success": len(failures) == 0,
    "failures": failures,
    "n_turns_expected": n_turns,
    "n_bounces_expected": n_bounces,
    "n_flights_detected": len(flights),
    "turns_at_touchdown": round(angle_touch / (2.0 * math.pi), 3),
    "turns_final": round(angle_final / (2.0 * math.pi), 3),
    "flip_airtime_s": round(flip_flight["dur"], 3) if flip_flight else 0.0,
    "flip_flight_apex_z_m": round(flip_flight["apex_z"], 4) if flip_flight else 0.0,
    "apex_z_m": round(apex_z, 4),
    "ref_apex_z_m": round(z_ref, 4),
    "apex_err_m": round(apex_err, 4),
    "min_world_z_m": round(min_world_z, 4),
    "min_upright_body_height_m": round(min_upright_clear, 4),
    "xy_drift_m": round(xy_drift, 4),
    "xy_drift_120_ok": bool(xy_drift <= 1.20),
    "yaw_err_deg": round(math.degrees(yaw_err), 2),
    "phase_skips": phase_skips,
    "electrical_limits": elec_lim,
    "recovery_stand": recovery,
  }


def run_ros_session(args: argparse.Namespace) -> int:
  import rclpy
  from core.driver import ControllerDriver
  from core.env import validate_simulation_environment
  from core.node import EvaluationNode
  from legged_rl_deploy.msg import DeployStatus
  from unitree_go.msg import LowCmd, LowState, SportModeState
  from unitree_mujoco.msg import EpisodeStatus

  class TrampolineMimicNode(EvaluationNode):
    def __init__(self, status_timeout: float) -> None:
      super().__init__(50.0, status_timeout, "trampoline_cpp_sim2sim_evaluator")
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
        "abs_max_by_motor_hw": [round(float(x), 3) for x in self.tau_peak],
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
        "power_v": float(low.power_v),
        "power_a": float(low.power_a),
        "bms_current_ma": int(low.bms_state.current),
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

  class TrampolineMimicDriver(ControllerDriver):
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
        raise EvaluationError(f"ResetEpisode did not advance episode_id ({prev_ep} -> {resp.episode_id})")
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
          and abs(ep.roll) <= 0.16
          and abs(ep.pitch) <= 0.16
          and ep.angular_velocity_rad_s <= 0.20
          and ep.linear_velocity_m_s <= 0.06
          and all_feet_loaded
          and dep.safety_ok
          and dep.controller_state == DeployStatus.CONTROLLER_STATE_FIX_STAND
          and dep.fix_stand_ready
          and (time.monotonic() - t_wall) >= self.args.settle_time
        )

      self.node.wait_until(
        ready,
        timeout=self.args.reset_ready_timeout,
        description="settled FIX_STAND on L1 trampoline bed",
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
      wall_deadline = time.monotonic() + duration_s * 5.0 + 8.0
      while float(self.node.sample["t"]) - start_t < duration_s:
        self.node.spin_once(0.002)
        self.node.assert_fresh()
        if not self.node.deploy_status.safety_ok:
          raise TrialFailure("DEPLOY_ESTOP", f"safety_ok=False fault={self.node.deploy_status.last_fault!r}")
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
  manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))
  skills_by_name = {s["clip_name"]: s for s in manifest["skills"]}

  args.output.mkdir(parents=True, exist_ok=True)
  rclpy.init(args=[])
  node = TrampolineMimicNode(args.status_timeout)
  driver = TrampolineMimicDriver(node, args)
  records: list[dict[str, Any]] = []

  try:
    node.wait_for_preflight(25.0)
    node.publishing_enabled = True

    if args.controller_mode == "showcase":
      # Run selected skills sequentially in a single continuous FSM episode for showcase video.
      trig_map_name = {
        "stock": "stock_fsm_triggers",
        "pump": "pump_fsm_triggers",
        "boost": "boost_fsm_triggers",
        "full": "full_28p8v_fsm_triggers",
      }[args.suite_kind]
      trig_map: dict[str, str] = manifest[trig_map_name]
      if not args.skills:
        raise ValueError("showcase mode requires --skills list")

      driver.reset_and_enter_high()
      driver.collect_window(1.2, "showcase_stand_init")
      for clip_name in args.skills:
        # Recenter on L1 bed if horizontal drift exceeds central cone (0.75 m threshold: 建议值，未经用户确认).
        if node.sample is not None and math.hypot(
          float(node.sample["position"][0]), float(node.sample["position"][1])
        ) > 0.75:
          driver.reset_and_enter_high()
          driver.collect_window(0.8, "showcase_recenter")
        trig = trig_map[clip_name]
        skill_meta = skills_by_name[clip_name]
        dur = float(skill_meta["duration_s"]) + 0.8
        node.reset_torque_peak()
        driver.trigger_fsm_combo(trig)
        samples = driver.collect_window(dur, clip_name)
        scored = score_trampoline_flip_trace(samples, skill_meta, tail_s=1.0)
        scored["torque"] = node.torque_summary()
        scored["safety_ok"] = bool(node.deploy_status.safety_ok)
        rec = {
          "mode": f"showcase_{args.suite_kind}",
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
      trig_map_name = {
        "stock": "stock_fsm_triggers",
        "pump": "pump_fsm_triggers",
        "boost": "boost_fsm_triggers",
        "full": "full_28p8v_fsm_triggers",
      }[args.suite_kind]
      trig_map = manifest[trig_map_name]

      # 1) Default 'stand' entry from FixStand -> START.
      stand_meta = skills_by_name["00_stand_hold"]
      driver.reset_and_enter_high()
      node.reset_torque_peak()
      with (args.output / f"fsm-{args.suite_kind}-00_stand_hold.trace.jsonl").open(
        "w", encoding="utf-8"
      ) as tfh:
        node.trace_fh = tfh
        stand_samples = driver.collect_window(3.0, "00_stand_hold")
      node.trace_fh = None
      stand_scored = score_trampoline_flip_trace(stand_samples, stand_meta, tail_s=1.5)
      stand_scored["torque"] = node.torque_summary()
      stand_scored["safety_ok"] = bool(node.deploy_status.safety_ok)
      rec0 = {
        "mode": f"fsm_{args.suite_kind}",
        "skill": "00_stand_hold",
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
        trace_path = args.output / f"fsm-{args.suite_kind}-{clip_name}.trace.jsonl"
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
          return_tilt = max(body_tilt(s["quat"]) for s in return_samples)
          return_ok = return_tilt < math.radians(20.0)
          if not return_ok:
            scored["success"] = False
            scored["failures"].append("return_to_stand_tilt")
          scored["return_to_stand_ok"] = return_ok
          scored["torque"] = node.torque_summary()
          scored["safety_ok"] = bool(node.deploy_status.safety_ok)
          rec = {
            "mode": f"fsm_{args.suite_kind}",
            "skill": clip_name,
            "trigger": trig,
            **scored,
          }
        except (EvaluationError, TrialFailure, TransitionTimeout, SafetyStop) as exc:
          node.trace_fh = None
          rec = {
            "mode": f"fsm_{args.suite_kind}",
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


def _ros_loopback_env(domain_id: int) -> dict[str, str]:
  cmd = (
    f"set +u && source /opt/ros/jazzy/setup.bash && source {WS_DIR}/install/setup.bash && set -u && env -0"
  )
  raw = subprocess.check_output(["bash", "-c", cmd])
  env: dict[str, str] = {}
  for entry in raw.split(b"\x00"):
    if entry and b"=" in entry:
      k, v = entry.split(b"=", 1)
      env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
  env["WORKSPACE"] = str(WS_DIR)
  env["NetworkInterface"] = "lo"
  env["ROS_DOMAIN_ID"] = str(domain_id)
  env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
  env["CYCLONEDDS_URI"] = (
    '<CycloneDDS><Domain><General><Interfaces>'
    '<NetworkInterface name="lo" multicast="false" />'
    "</Interfaces></General></Domain></CycloneDDS>"
  )
  libtorch = f"{WS_DIR}/src/legged_rl_deploy/thirdparty/libtorch/lib"
  env["LD_LIBRARY_PATH"] = f"{libtorch}:{env.get('LD_LIBRARY_PATH', '')}"
  return env


def _stop_proc_group(proc: subprocess.Popen[Any] | None) -> None:
  if proc is None or proc.poll() is not None:
    return
  try:
    os.killpg(proc.pid, signal.SIGINT)
    proc.wait(timeout=6.0)
  except Exception:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
      proc.wait(timeout=2.0)
    except Exception:
      pass


def run_orchestrated_suite(args: argparse.Namespace) -> int:
  out_root = args.output.resolve()
  out_root.mkdir(parents=True, exist_ok=True)
  env = _ros_loopback_env(args.domain_id)
  sim_cfg = str(WS_DIR / "src/unitree_mujoco/simulate/config/go2.yaml")
  sim_eval = str(WS_DIR / "src/unitree_mujoco/simulate/config/eval_go2.yaml")
  bundle_rel = "src/legged_rl_deploy/policies/go2/suppermimic_trampoline"

  all_records: list[dict[str, Any]] = []
  manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))

  def run_one_stack(
    name: str,
    sim_eval: str,
    policy_rel: str,
    extra_cli: list[str],
    extra_sim_args: list[str] | None = None,
  ) -> list[dict[str, Any]]:
    sub_out = out_root / name
    sub_out.mkdir(parents=True, exist_ok=True)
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
        sim_eval,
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
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        return data.get("records", [])
      return [{"mode": name, "success": False, "failures": ["missing_session_summary"]}]
    finally:
      _stop_proc_group(ctl_proc)
      _stop_proc_group(sim_proc)
      ctl_log.close()
      sim_log.close()
      time.sleep(0.5)

  volt_args = [
    "--motor-bus-voltage",
    f"{float(args.bus_voltage):.4g}",
    "--motor-battery-internal-resistance",
    f"{float(args.r_batt):.4g}",
  ]
  stock_sim_args = ["--bed", args.bed, *volt_args, *(["--boost"] if args.boost else [])]
  boost_sim_args = ["--bed", args.bed, *volt_args, "--boost"]

  if args.run_suite == "showcase":
    vid_dir = out_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    showcase_specs = [
      (
        "showcase_stock",
        stock_sim_args,
        f"{bundle_rel}/multi-policies.yaml",
        "stock",
        [
          "03_single_front_z0650",
          "06_single_back_z0650",
          "11_single_roll_left_z0650",
          "16_single_roll_right_z0650",
          "20_double_roll_left_z0750",
          "24_double_roll_right_z0750",
        ],
        vid_dir / "deploy_stock_4way_and_double_roll.mp4",
      ),
      (
        "showcase_pump",
        stock_sim_args,
        f"{bundle_rel}/multi-policies-pump.yaml",
        "pump",
        [
          "33_pump_double_front_b2_z0850",
          "37_pump_double_back_b2_z0950",
          "34_pump_double_front_b3_z0950",
        ],
        vid_dir / "deploy_pump_28p8v_double_flips.mp4",
      ),
      (
        "showcase_boost",
        boost_sim_args,
        f"{bundle_rel}/multi-policies-boost.yaml",
        "boost",
        [
          "28_double_front_z1000",
          "32_double_back_z1100",
        ],
        vid_dir / "deploy_boost_2x_double_flips.mp4",
      ),
    ]
    for name, sargs, pol_rel, skind, sclips, vpath in showcase_specs:
      all_records.extend(
        run_one_stack(
          name,
          sim_eval,
          pol_rel,
          ["--controller-mode", "showcase", "--suite-kind", skind, "--skills", *sclips],
          extra_sim_args=[
            *sargs,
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
      )
    passed = sum(int(bool(r.get("success"))) for r in all_records)
    rep_path = out_root / "showcase_report.json"
    rep_path.write_text(
      json.dumps(
        {
          "suite": "showcase",
          "total_trials": len(all_records),
          "passed_trials": passed,
          "all_passed": passed == len(all_records) and len(all_records) > 0,
          "records": all_records,
        },
        indent=2,
      )
      + "\n",
      encoding="utf-8",
    )
    print(f"\n[SHOWCASE SUMMARY] {passed}/{len(all_records)} passed -> {rep_path}")
    return 0 if passed == len(all_records) and len(all_records) > 0 else 1

  if args.run_suite in ("stock", "all"):
    cli = ["--controller-mode", "fsm", "--suite-kind", "stock"]
    if args.skills:
      cli.extend(["--skills", *args.skills])
    all_records.extend(
      run_one_stack(
        "fsm_stock_25",
        sim_eval,
        f"{bundle_rel}/multi-policies.yaml",
        cli,
        extra_sim_args=stock_sim_args,
      )
    )

  if args.run_suite in ("pump", "all"):
    cli = ["--controller-mode", "fsm", "--suite-kind", "pump"]
    if args.skills:
      cli.extend(["--skills", *args.skills])
    all_records.extend(
      run_one_stack(
        "fsm_pump_6",
        sim_eval,
        f"{bundle_rel}/multi-policies-pump.yaml",
        cli,
        extra_sim_args=stock_sim_args,
      )
    )

  if args.run_suite in ("boost", "all"):
    cli = ["--controller-mode", "fsm", "--suite-kind", "boost"]
    if args.skills:
      cli.extend(["--skills", *args.skills])
    all_records.extend(
      run_one_stack(
        "fsm_boost_9",
        sim_eval,
        f"{bundle_rel}/multi-policies-boost.yaml",
        cli,
        extra_sim_args=boost_sim_args,
      )
    )

  if args.run_suite == "full":
    cli = ["--controller-mode", "fsm", "--suite-kind", "full"]
    if args.skills:
      cli.extend(["--skills", *args.skills])
    all_records.extend(
      run_one_stack(
        "fsm_28p8v_full_30",
        sim_eval,
        f"{bundle_rel}/multi-policies-28p8v-full.yaml",
        cli,
        extra_sim_args=stock_sim_args,
      )
    )

  passed = sum(int(bool(r.get("success"))) for r in all_records)
  report = {
    "suite": args.run_suite,
    "ros_domain": args.domain_id,
    "bed_contract": manifest.get("bed_contract"),
    "total_trials": len(all_records),
    "passed_trials": passed,
    "pass_rate": round(passed / max(len(all_records), 1), 4),
    "all_passed": passed == len(all_records) and len(all_records) > 0,
    "disclaimer": (
      "Diagnostic sim2sim verification in C++ unitree_mujoco (2 ms PGS, 16.514412 kg, "
      "nominal pretensioned L1 bed, 4Q motor curve) driven by C++ legged_rl_deploy_node; "
      "not proof of physical hardware safety. Boosted 2.0x configs are simulation-only."
    ),
    "records": all_records,
  }
  report_path = out_root / "sim2sim_report.json"
  report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(
    f"\n[SIM2SIM SUMMARY] {passed}/{len(all_records)} passed "
    f"({report['pass_rate']*100:.1f}%) -> {report_path}"
  )
  failed = [r for r in all_records if not r.get("success")]
  for f in failed:
    print(f"  [FAIL] {f.get('mode')}/{f.get('skill')}: {f.get('failures')}")
  return 0 if report["all_passed"] else 1


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument(
    "--run-suite",
    choices=["stock", "pump", "boost", "full", "all", "showcase"],
    default=None,
    help="Orchestrate headless C++ unitree_mujoco + legged_rl_deploy_node automatically.",
  )
  p.add_argument(
    "--bed",
    type=str,
    default="l2_r3",
    help="Trampoline bed preset (l2_r3 [73-node], l2_61 [61-node], l2_43 [43-node], l1).",
  )
  p.add_argument("--bus-voltage", type=float, default=32.25)
  p.add_argument("--r-batt", type=float, default=0.036)
  p.add_argument("--boost", action="store_true", default=False)
  p.add_argument("--domain-id", type=int, default=89)
  p.add_argument(
    "--controller-mode",
    choices=["fsm", "showcase"],
    default="fsm",
  )
  p.add_argument("--suite-kind", choices=["stock", "pump", "boost", "full"], default="stock")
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

  if args.run_suite is not None:
    raise SystemExit(run_orchestrated_suite(args))
  raise SystemExit(run_ros_session(args))


if __name__ == "__main__":
  main()
