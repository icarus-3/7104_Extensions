"""Release checks exercise the real suite generators and detect false agreement."""
from copy import deepcopy
from pathlib import Path
import pytest

from aggregate import compare, load, read_run, REFERENCE, REGISTERED
from evaluate_zone_shoot_student import sample_zone_layout
from accept_shoot_stage2 import make_generalized_cases, make_extreme_stress_cases

ROOT = Path(__file__).resolve().parents[2]


def test_complete_registration():
    reg = load(ROOT / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json")
    identity = lambda item: (item["tick"], item["target"], *item["velocity_delta"])
    test = [identity(i) for key in REGISTERED for i in reg[key]]
    assert len(test) == len(set(test)) == 320
    assert set(test).isdisjoint(map(identity, reg["development_all"]))


def test_sample_is_subset():
    assert make_generalized_cases(128, seed=9999)[:24] == make_generalized_cases(24, seed=9999)
    assert all(isinstance(x["pulse"], dict) for x in make_extreme_stress_cases(64, seed=7777))


def test_registered_software_reference_matches_legacy_sample():
    current = load(REFERENCE / "student.json")
    archived = load(ROOT / "experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_llvmpipe_wsl.json")
    for name in ("llvmpipe_holdout_24", "llvmpipe_gen_unseen_24", "llvmpipe_regression_7"):
        assert current[name] == archived[name]


def test_formal_excludes_development_for_v3_and_v2():
    metrics, rows = read_run(REFERENCE)
    for tag, exp_formal, exp_stopped in (("receive_v3", 29, 18), ("receive_v2", 20, 0)):
        formal = metrics[tag]["formal"]
        chosen = [row for k, (_, _, row) in rows.items() if k.startswith((f"{tag}/original/", f"{tag}/held/"))]
        assert len(chosen) == formal["n"] == 40
        assert sum(r["frontal_zone_goal"] for r in chosen) == formal["frontal_zone_goal"] == exp_formal
        assert formal["stopped_goals"] == exp_stopped
        assert formal["fell"] == 0 and formal["extended_fell"] == 0
        for r in chosen:
            assert sample_zone_layout(r["seed"]) == r["layout"]


def test_equal_aggregate_does_not_hide_swapped_cases():
    _, rows = read_run(REFERENCE)
    a = next(k for k, v in rows.items() if v[1].get("full_pass") is True)
    b = next(k for k, v in rows.items() if v[1].get("full_pass") is False)
    copy = deepcopy(rows)
    copy[a][1]["full_pass"] = False
    copy[b][1]["full_pass"] = True
    changes = compare(rows, copy)
    assert not changes["match"] and len(changes["changed_decisions"]) == 2


def test_missing_episode_rejected():
    _, cases = read_run(REFERENCE)
    with pytest.raises(ValueError, match="case identifiers"):
        compare(cases, dict(list(cases.items())[:-1]))


def test_wheel_lock_covers_requirements():
    reqs = (ROOT / "reproduce/requirements.txt").read_text().splitlines()
    lock = load(ROOT / "reproduce/wheels.json")
    assert [x["package"] for x in lock if not x["package"].startswith("pip==")] == reqs
    assert all(len(x["sha256"]) == 64 for x in lock)
