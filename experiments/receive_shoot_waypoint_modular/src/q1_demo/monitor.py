"""Passive task telemetry. This class never supplies an action to the robot."""

from dataclasses import dataclass, field
import math


@dataclass
class TaskMonitor:
    stage: str = "SEARCH"
    detected: bool = False
    first_detection_s: float | None = None
    last_seen_s: float | None = None
    last_distance_m: float | None = None
    touched: bool = False
    transitions: list = field(default_factory=list)

    def _transition(self, stage, time_s):
        if stage != self.stage or not self.transitions:
            self.stage = stage
            self.transitions.append({"time_s": float(time_s), "stage": stage})

    def observe(self, observation, time_s):
        if len(observation) != 79:
            raise ValueError("Expected the upstream 79-dimensional observation")
        visible = bool(observation[8] > 0.5)
        if visible:
            self.detected = True
            if self.first_detection_s is None:
                self.first_detection_s = float(time_s)
            self.last_seen_s = float(time_s)
            self.last_distance_m = math.hypot(float(observation[6]), float(observation[7]))
        if self.touched:
            stage = "FOLLOW_BALL"
        elif not visible:
            stage = "SEARCH"
        elif self.last_distance_m > 0.8:
            stage = "APPROACH"
        else:
            stage = "NEAR_BALL"
        self._transition(stage, time_s)

    def touch(self, time_s):
        if not self.touched:
            self.touched = True
            self._transition("FOOT_CONTACT", time_s)

    def finish(self, result, time_s):
        if result["verified_success"]:
            stage = "VERIFIED_GOAL"
        elif result["termination"] == "goal":
            stage = "UNVERIFIED_GOAL"
        else:
            stage = result["termination"].upper()
        self._transition(stage, time_s)


def summarize(episodes):
    count = len(episodes)
    rate = lambda key: sum(bool(row.get(key, False)) for row in episodes) / count if count else 0.0
    return {
        "episodes": count,
        "detected_ball_rate": rate("detected_ball"),
        "foot_contact_rate": rate("contact"),
        "effective_kick_rate": rate("effective_kick"),
        "goal_rate": rate("task_success"),
        "verified_success_rate": rate("verified_success"),
        "fall_rate": sum(row["termination"] == "fall" for row in episodes) / count if count else 0.0,
        "outcomes": {name: sum(row["termination"] == name for row in episodes)
                     for name in sorted({row["termination"] for row in episodes})},
        "all_attempts_included": True,
    }
