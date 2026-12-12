"""Test the actual bundled upstream success labels using NumPy, without MuJoCo."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "vendor/expert/dataset.py"
spec = importlib.util.spec_from_file_location("upstream_dataset", path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)


class SuccessRulesTests(unittest.TestCase):
    def outcome(self, cause="goal", contact=True, progress=0.2, duration=3.0, first=1.0):
        return dataset.outcome(cause, [[contact]], progress, duration, first)

    def test_goal_without_foot_contact_is_not_verified(self):
        result = self.outcome(contact=False, first=None)
        self.assertTrue(result["task_success"])
        self.assertFalse(result["verified_success"])

    def test_real_goal_and_kick_pass(self):
        self.assertTrue(self.outcome()["verified_success"])

    def test_kick_but_no_goal_is_not_verified(self):
        result = self.outcome(cause="timeout")
        self.assertTrue(result["effective_kick"])
        self.assertFalse(result["verified_success"])

    def test_insufficient_progress_or_recovery_fails(self):
        self.assertFalse(self.outcome(progress=0.099)["verified_success"])
        self.assertFalse(self.outcome(duration=1.999, first=1.0)["verified_success"])

    def test_falling_after_contact_fails(self):
        result = self.outcome(cause="fall")
        self.assertFalse(result["effective_kick"])
        self.assertFalse(result["verified_success"])


if __name__ == "__main__":
    unittest.main()
