"""Standalone IMU-equipped MuJoCo runner loader for Q1 DSPS."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from sim import BODY_DIM, HISTORY, Observation, Q1Runner

ACCEL_NAME = "dsp-onboard-accelerometer"


def make_imu_runner(directory: str | Path) -> Q1Runner:
    """Load the pre-built field-imu.xml scene directly (with onboard accelerometer)."""
    return Q1Runner(Path(directory), xml_name="field-imu.xml")
