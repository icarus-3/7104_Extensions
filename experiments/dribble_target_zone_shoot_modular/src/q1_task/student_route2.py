"""Compatibility module exposing RouteStudent under q1_task.student_route2."""
from __future__ import annotations

import sys
from pathlib import Path

_GPU_RL_SRC = Path(__file__).resolve().parents[3] / "dribble_target_zone_shoot_gpu_rl/src"
if str(_GPU_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_GPU_RL_SRC))

from route_student import (  # noqa: E402, F401
    ACTION_DIM,
    FULL_HISTORY_FRAMES,
    INPUT_DIM,
    OBS_DIM,
    POOLED_FRAMES,
    RouteStudent,
    StudentControl,
    load_route_student,
    pool_history_50x79,
)
