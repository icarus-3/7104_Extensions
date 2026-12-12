from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
EXPERT = VENDOR / "expert"
COMMIT = "b82c437be745d0d6a5f32d641461e6eb9be1b394"
REPOSITORY = "MohismLab/master_project_q1_robot_soccer"
CHECKPOINT_ID = "1Hb_vHlk4TK_Y8A7NvUUSi5kduLvhXu7P"
CHECKPOINT = EXPERT / "checkpoints" / "model_17800.pth"


@dataclass(frozen=True)
class Scenario:
    robot_xy: tuple[float, float]
    ball_xy: tuple[float, float]
    yaw: float = 0.0


# Applied once at reset, never while the policy is running. Goal is (7, 0).
# All custom starts have at least two metres between base and ball.
SCENARIOS = {
    "front": Scenario((-2.0, 0.0), (0.0, 0.0)),
    "left": Scenario((-2.0, 0.0), (0.0, 1.25)),
    "right": Scenario((-2.0, 0.0), (0.0, -1.25)),
    "behind": Scenario((-2.0, 0.0), (-4.0, 0.0)),
}
SCENARIO_NAMES = (*SCENARIOS, "seeded")
