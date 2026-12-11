"""Behavioral checks, not a substitute for real MuJoCo task evaluation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from main import parser
from q1_demo.config import ROOT, SCENARIOS
from q1_demo.engine import advance_episode
from q1_demo.monitor import TaskMonitor, summarize
from tools.prepare_assets import git_blob_sha, install_files, safe_destination


class MonitorTests(unittest.TestCase):
    def test_visibility_flag_not_hidden_position_drives_detection(self):
        monitor = TaskMonitor()
        obs = [0.0] * 79
        obs[6:9] = [2.0, 1.0, 0.0]
        monitor.observe(obs, 0)
        self.assertEqual(monitor.stage, "SEARCH")
        self.assertFalse(monitor.detected)
        obs[8] = 1.0
        monitor.observe(obs, 0.02)
        self.assertTrue(monitor.detected)
        self.assertEqual(monitor.stage, "APPROACH")
        self.assertEqual(monitor.first_detection_s, 0.02)
        obs[8] = 0.0
        monitor.observe(obs, 0.04)
        self.assertEqual(monitor.stage, "SEARCH")

    def test_close_ball_is_not_reported_as_a_kick(self):
        monitor = TaskMonitor()
        obs = [0.0] * 79
        obs[6:9] = [0.3, 0.0, 1.0]
        monitor.observe(obs, 1)
        self.assertEqual(monitor.stage, "NEAR_BALL")
        self.assertFalse(monitor.touched)
        monitor.touch(1.01)
        self.assertEqual(monitor.stage, "FOOT_CONTACT")
        monitor.observe(obs, 1.02)
        self.assertEqual(monitor.stage, "FOLLOW_BALL")

    def test_failures_remain_in_the_denominator(self):
        rows = [{"termination": "goal", "verified_success": True, "task_success": True},
                {"termination": "fall", "verified_success": False},
                {"termination": "collector_limit", "verified_success": False}]
        summary = summarize(rows)
        self.assertEqual(summary["episodes"], 3)
        self.assertAlmostEqual(summary["verified_success_rate"], 1 / 3)
        self.assertEqual(summary["outcomes"]["collector_limit"], 1)

    def test_empty_run_is_not_success(self):
        self.assertEqual(summarize([])["verified_success_rate"], 0)

    def test_unverified_goal_has_distinct_display(self):
        monitor = TaskMonitor()
        monitor.finish({"termination": "goal", "verified_success": False}, 3.0)
        self.assertEqual(monitor.stage, "UNVERIFIED_GOAL")
        monitor.finish({"termination": "goal", "verified_success": True}, 3.0)
        self.assertEqual(monitor.stage, "VERIFIED_GOAL")


class AssetTests(unittest.TestCase):
    def test_only_hash_matching_source_is_installed(self):
        with tempfile.TemporaryDirectory() as temp:
            entry = {"source": "source.py", "local": "vendor/expert/source.py", "sha": git_blob_sha(b"ok\n")}
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                install_files([entry], lambda _: b"wrong", temp)
            self.assertFalse((Path(temp) / entry["local"]).exists())
            self.assertEqual(install_files([entry], lambda _: b"ok\n", temp), 1)
            self.assertEqual(install_files([entry], lambda _: self.fail("should be cached"), temp), 0)

    def test_user_modifications_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "edited.py"
            path.write_bytes(b"user edit")
            entry = {"source": "a", "local": "edited.py", "sha": git_blob_sha(b"upstream")}
            with self.assertRaisesRegex(ValueError, "Existing file differs"):
                install_files([entry], lambda _: b"upstream", temp)
            self.assertEqual(path.read_bytes(), b"user edit")

    def test_unsafe_paths_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ("../escape.py", "/absolute.py", "C:/escape.py", "foo\\..\\escape.py"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    safe_destination(temp, name)

    def test_bundled_source_matches_pinned_commit(self):
        manifest = json.loads((ROOT / "upstream_manifest.json").read_text(encoding="utf-8"))
        checked = 0
        for entry in manifest["files"]:
            path = ROOT / entry["local"]
            if path.is_file():
                self.assertEqual(git_blob_sha(path.read_bytes()), entry["sha"], entry["local"])
                checked += 1
        self.assertGreaterEqual(checked, 13)


class FakePlayer:
    """Two physics substeps per control, with original-style boundary checks."""
    def __init__(self, goal_after=None, fail_at=None):
        self.data = SimpleNamespace(time=0.0)
        self.physics_steps = 0
        self.goal_after = goal_after
        self.fail_at = fail_at
        self.terminal_checks = []

    def _q1_episode_end(self):
        self.terminal_checks.append(self.physics_steps)
        return "goal" if self.goal_after is not None and self.physics_steps >= self.goal_after else None

    def step(self, auto_reset, on_control, on_physics):
        assert not auto_reset
        if self.physics_steps % 2 == 0:
            if self.physics_steps:
                cause = self._q1_episode_end()
                if cause:
                    return cause
            on_control([0.0] * 79, None, None)
        if self.physics_steps == self.fail_at:
            raise FloatingPointError("bad physics")
        self.physics_steps += 1
        self.data.time += 0.002
        on_physics()


class FakeBuilder:
    def __init__(self, player):
        self.player = player
        self.pending = None
        self.first_touch_time = None
        self.steps = 0

    def on_control(self, *args):
        assert self.pending is None
        self.pending = 0

    def on_physics(self):
        self.pending += 1
        if self.pending == 2:
            self.pending = None
            self.steps += 1

    def finish(self, cause):
        return {}, {"termination": cause, "verified_success": False,
                    "duration_s": self.steps * 0.004}


class EngineTests(unittest.TestCase):
    def run_fake(self, player, cap=5, stop_requested=lambda: False):
        builder = FakeBuilder(player)
        with contextlib.redirect_stdout(io.StringIO()):
            _, meta = advance_episode(player, builder, TaskMonitor(), cap, stop_requested=stop_requested)
        self.assertEqual(len(player.terminal_checks), len(set(player.terminal_checks)), "terminal check repeated")
        return builder, meta

    def test_timeout_cutoff_never_becomes_success(self):
        player = FakePlayer()
        builder, meta = self.run_fake(player, cap=3)
        self.assertEqual(builder.steps, 3)
        self.assertIsNone(builder.pending)
        self.assertEqual(meta["termination"], "collector_limit")
        self.assertFalse(meta["verified_success"])
        self.assertEqual(player.terminal_checks, [2, 4, 6])

    def test_natural_goal_wins_over_manual_cap_at_same_boundary(self):
        player = FakePlayer(goal_after=6)
        _, meta = self.run_fake(player, cap=3)
        self.assertEqual(meta["termination"], "goal")
        self.assertEqual(player.terminal_checks, [2, 4, 6])

    def test_interrupt_finishes_current_control_step(self):
        player = FakePlayer()
        builder, meta = self.run_fake(player, stop_requested=lambda: player.physics_steps >= 1)
        self.assertEqual(player.physics_steps, 2)
        self.assertIsNone(builder.pending)
        self.assertEqual(meta["termination"], "interrupted")

    def test_numeric_failure_is_invalid_not_goal(self):
        _, meta = self.run_fake(FakePlayer(fail_at=1))
        self.assertEqual(meta["termination"], "invalid")
        self.assertFalse(meta["verified_success"])


class CLITests(unittest.TestCase):
    def test_negative_zero_and_nonfinite_counts_rejected(self):
        for args in (["demo", "--episodes", "0"], ["evaluate", "--trials", "-1"],
                     ["demo", "--seconds", "nan"], ["demo", "--seconds", "inf"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(args)

    def test_custom_scenarios_require_approaching_the_ball(self):
        import math
        for name, scenario in SCENARIOS.items():
            self.assertGreaterEqual(math.dist(scenario.robot_xy, scenario.ball_xy), 2.0, name)


if __name__ == "__main__":
    unittest.main()
