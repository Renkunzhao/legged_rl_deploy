#!/usr/bin/env python3
"""C++ sim2sim check of the narrow-walk policy on flat ground.

Uses the runner and the scoring of ``trampoline_v2_h5/eval/eval_g1_walk_compare.py`` with
the commands that this policy knows: standing, starting, stopping, changing speed and
turning back. Offline diagnostic only, not proof of hardware safety.

  python3 eval_narrow_walk.py --output <directory>
"""

import sys
from pathlib import Path

VELOCITY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VELOCITY / "trampoline_v2_h5/eval"))

import eval_g1_walk_compare as base  # noqa: E402

MAX_SPEED = 0.6
SPEEDS = [
    # (seconds, vx)
    (4.0, 0.0), (4.0, 0.2), (4.0, 0.4), (4.0, 0.6), (4.0, 0.0),
    (4.0, -0.2), (4.0, -0.4), (4.0, -0.6), (4.0, 0.0),
    (4.0, 0.5), (4.0, -0.5), (4.0, 0.5), (4.0, 0.0),
]


def script():
    start, rows = 0.0, []
    for duration, vx in SPEEDS:
        label = "stand" if vx == 0.0 else f"{'forward' if vx > 0 else 'backward'} {abs(vx)}"
        rows.append((start, start + duration, vx, 0.0, 0.0, label))
        start += duration
    return rows


if __name__ == "__main__":
    base.SCRIPT[:] = script()
    base.POLICIES["narrow"] = (
        "src/legged_rl_deploy/policies/g1/velocity/narrow_walk_amp/config.yaml",
        (MAX_SPEED, 1.0, 1.0),
    )
    base.LIMITS["narrow"] = ((-MAX_SPEED, 0.0, 0.0), (MAX_SPEED, 0.0, 0.0))
    if "--runs" not in sys.argv:
        sys.argv += ["--runs", "narrow@flat"]
    sys.exit(base.main())
