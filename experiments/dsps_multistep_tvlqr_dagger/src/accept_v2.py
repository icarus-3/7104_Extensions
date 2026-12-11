"""Step 6: Frozen 8-arm paired acceptance & robustness evaluation across 5 benchmarks."""

from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from neon_io import FROZEN_RESIDUAL_CKPT, FROZEN_RESIDUAL_GAIN, OnboardSensors
from neon_student_v3 import NeonStudentV3Policy
from probe_rxy_and_combos import NeonV4DeployPolicy
from push_imu import make_imu_runner
from push_student import PushStudent
from recovery_io import NOMINAL, WEIGHTS, pulse, read, save_npz, sha256, write_json
from recovery_student import RecoveryStudent
from referee_v2 import POST_POLE3_REFEREE, score_v2_from_trace
from sim import episode

ARMS = [
    "fixed",
    "old",
    "frozen_residual",
    "neon_proprio_v3",
    "neon_cam_v3",
    "neon_proprio_v4",
    "neon_cam_v4_single",
    "neon_cam_v4_ens",
]
P1_REUSE_MAP = {
    "fixed": "fixed",
    "old": "old",
    "frozen_residual": "frozen_residual",
    "neon_proprio_v3": "neon_proprio",
    "neon_cam_v3": "neon_cam",
}


def count_post_push_switches(physical, push_tick):
    """Count foot support contact-state transitions after push_tick."""
    i0 = max(0, int(push_tick) * 10)
    sup = (physical[i0:, 9:11] > 0.5).astype(np.int32)
    if len(sup) < 2:
        return 0
    state = sup[:, 0] * 2 + sup[:, 1]
    return int(np.count_nonzero(np.diff(state) != 0))


def compact_trace_payload(tr):
    phys = np.asarray(tr["physical"], dtype=np.float32)[:, :15]
    end = np.asarray(tr["samples"], dtype=np.float64)[-1, :5] if "samples" in tr else np.asarray(tr["end"], dtype=np.float64)[:5]
    return dict(
        physical=phys,
        end=end,
        reference_start_frame=np.int32(tr.get("reference_start_frame", 0)),
    )


def summarize_trace(trace_data, spec, arm, trace_path_rel):
    sc = score_v2_from_trace(trace_data)
    push_tick = 0 if spec is None else int(spec["tick"])
    sw = count_post_push_switches(np.asarray(trace_data["physical"]), push_tick)
    return dict(
        case="nominal" if spec is None else spec["case"],
        stage="nominal" if spec is None else spec["stage"],
        tick=push_tick,
        sign="none" if spec is None else spec.get("sign", ""),
        azimuth_deg=0.0 if spec is None else float(spec.get("azimuth_deg", 0.0)),
        scale=0.0 if spec is None else float(spec.get("scale", 0.0)),
        arm=arm,
        passed_v2=bool(sc["passed_v2"]),
        passed_v2_lane=bool(sc["passed_v2_lane"]),
        passed_v1=bool(sc["passed_v1"]),
        terminal_lane_ok=bool(sc["terminal_lane_ok"]),
        no_fall=bool(sc["first_fall_s"] is None),
        no_pole_contact=bool(sc["first_pole_contact_s"] is None),
        poles_v2=int(sc["poles_v2"]),
        paired_crossings=int(sc["paired_crossings"]),
        p3_ball_passed=bool(sc["p3_ball_passed"]),
        p3_robot_passed=bool(sc["p3_robot_passed"]),
        post_push_switches=sw,
        joint_finish_s=sc["joint_finish_s"],
        max_gap_pre_p3_m=round(float(sc["max_gap_pre_p3_m"]), 4),
        max_gap_all_m=round(float(sc["max_gap_all_m"]), 4),
        first_fall_s=sc["first_fall_s"],
        failures_v2=sc["failures_v2"],
        failures_v1=sc["failures_v1"],
        trace=trace_path_rel,
    )


AW = {}


def init_aw(freeze_path_str):
    torch.set_num_threads(1)
    freeze = read(Path(freeze_path_str))
    reg = read(EXP / "registration.json")
    p1_freeze = read(P1 / "freeze.json")
    runner = make_imu_runner(EXP / "acceptance" / "plants" / str(os.getpid()))
    sensors_imu = OnboardSensors(runner, use_camera=False)
    sensors_cam = OnboardSensors(runner, use_camera=True)
    with np.load(NOMINAL, allow_pickle=False) as z:
        nom_u = z["motor_actions"].copy()

    # Build all 8 policies cleanly
    old_pol = PushStudent(WEIGHTS)
    fr_pol = RecoveryStudent(FROZEN_RESIDUAL_CKPT, gain=FROZEN_RESIDUAL_GAIN)
    p1_prop_cfg = p1_freeze["neon_proprio"]
    p1_cam_cfg = p1_freeze["neon_cam"]
    v3_prop = NeonStudentV3Policy(P1 / p1_prop_cfg["checkpoint"], gain=float(p1_prop_cfg["gain"]))
    v3_cam = NeonStudentV3Policy(P1 / p1_cam_cfg["checkpoint"], gain=float(p1_cam_cfg["gain"]))

    v4_pols = {}
    for arm_name, cfg in freeze["frozen_arms"].items():
        members = [(str(LAB / m[0]), bool(m[1]), float(m[2])) for m in cfg["members"]]
        v4_pols[arm_name] = NeonV4DeployPolicy(
            members,
            gain=float(cfg["gain"]),
            res_fade_start=cfg["res_fade_start"],
            res_fade_end=cfg["res_fade_end"],
            rxy_tail_floor=float(cfg["rxy_tail_floor"]),
            rxy_fade_start=cfg["rxy_fade_start"],
            rxy_fade_end=cfg["rxy_fade_end"],
        )

    AW.update(
        runner=runner, sensors_imu=sensors_imu, sensors_cam=sensors_cam,
        nom_u=nom_u, offset=np.asarray(reg["offset_forward_left_m"]),
        old_pol=old_pol, fr_pol=fr_pol, v3_prop=v3_prop, v3_cam=v3_cam, v4_pols=v4_pols,
    )


def run_case_arm(task):
    split, spec, arm, reuse_p1_dir = task
    cid = "nominal" if spec is None else spec["case"]
    out_dir = EXP / "acceptance" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{cid}-{arm}.npz"

    # If reusing verified Phase 1 trace for arms 1..5 on shared splits (holdout_96, historical_holdout_96, regression)
    if reuse_p1_dir is not None and arm in P1_REUSE_MAP:
        p1_arm = P1_REUSE_MAP[arm]
        p1_path = P1 / "acceptance" / reuse_p1_dir / f"{cid}-{p1_arm}.npz"
        assert p1_path.exists(), f"Missing P1 trace {p1_path}"
        with np.load(p1_path, allow_pickle=False) as d:
            return summarize_trace(d, spec, arm, str(p1_path.relative_to(LAB)))

    # If already simulated in this run, re-score cleanly
    if out_npz.exists():
        with np.load(out_npz, allow_pickle=False) as d:
            return summarize_trace(d, spec, arm, str(out_npz.relative_to(LAB)))

    runner = AW["runner"]
    offset = AW["offset"]
    dist = None if spec is None else pulse(spec)

    if arm == "fixed":
        nom_u = AW["nom_u"]
        tr = episode(runner, offset, lambda k, obs: nom_u[k], sensors=AW["sensors_imu"], pulse=dist, record=False)
    elif arm == "old":
        pol = AW["old_pol"]
        pol.reset()
        tr = episode(runner, offset, lambda k, obs: pol.act(obs.body), sensors=AW["sensors_imu"], pulse=dist, record=False)
    elif arm == "frozen_residual":
        pol = AW["fr_pol"]
        pol.reset()
        tr = episode(runner, offset, lambda k, obs: pol.act(obs.body), sensors=AW["sensors_imu"], pulse=dist, record=False)
    elif arm == "neon_proprio_v3":
        pol = AW["v3_prop"]
        pol.reset()
        tr = episode(runner, offset, lambda k, obs: pol.act(obs.body, None), sensors=AW["sensors_imu"], pulse=dist, record=False)
    elif arm == "neon_cam_v3":
        pol = AW["v3_cam"]
        pol.reset()
        tr = episode(runner, offset, lambda k, obs: pol.act(obs.body, obs.rgb), sensors=AW["sensors_cam"], pulse=dist, record=False)
    elif arm in AW["v4_pols"]:
        pol = AW["v4_pols"][arm]
        pol.reset()
        sens = AW["sensors_cam"] if pol.use_camera else AW["sensors_imu"]
        tr = episode(runner, offset, lambda k, obs: pol.act(obs.body, obs.rgb if pol.use_camera else None),
                     sensors=sens, pulse=dist, record=False)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    payload = compact_trace_payload(tr)
    save_npz(out_npz, **payload)
    return summarize_trace(payload, spec, arm, str(out_npz.relative_to(LAB)))


def paired_onset_bootstrap(rows_cand, rows_ref, metric_key="passed_v2", n_boot=10000, seed=20261209):
    """Onset-blocked paired bootstrap 95% CI on pass-rate difference (percentage points)."""
    by_case_c = {r["case"]: r for r in rows_cand}
    by_case_r = {r["case"]: r for r in rows_ref}
    cases = sorted(by_case_c.keys())
    assert cases == sorted(by_case_r.keys())

    # Group paired differences by (stage, tick) onset block
    blocks = {}
    rescued = lost = both_pass = both_fail = 0
    for cid in cases:
        c_ok = int(by_case_c[cid][metric_key])
        r_ok = int(by_case_r[cid][metric_key])
        rescued += int(c_ok == 1 and r_ok == 0)
        lost += int(c_ok == 0 and r_ok == 1)
        both_pass += int(c_ok == 1 and r_ok == 1)
        both_fail += int(c_ok == 0 and r_ok == 0)
        blk = (by_case_c[cid]["stage"], by_case_c[cid]["tick"])
        blocks.setdefault(blk, []).append(c_ok - r_ok)

    n = len(cases)
    diff_pp = 100.0 * (rescued - lost) / n
    blk_keys = sorted(blocks.keys())
    blk_sums = np.array([sum(blocks[k]) for k in blk_keys], dtype=np.float64)
    blk_cnts = np.array([len(blocks[k]) for k in blk_keys], dtype=np.float64)
    nb = len(blk_keys)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    boot_diffs = 100.0 * blk_sums[idx].sum(axis=1) / blk_cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return dict(
        n=n,
        cand_pass=both_pass + rescued,
        ref_pass=both_pass + lost,
        rescued=rescued,
        lost=lost,
        net=rescued - lost,
        diff_pp=round(float(diff_pp), 2),
        ci95_pp=[round(float(lo), 2), round(float(hi), 2)],
        n_onset_blocks=nb,
    )


def summarize_split(rows):
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    arm_stats = {}
    for arm in ARMS:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        n = len(rs)
        v2 = sum(r["passed_v2"] for r in rs)
        v2l = sum(r["passed_v2_lane"] for r in rs)
        v1 = sum(r["passed_v1"] for r in rs)
        nof = sum(r["no_fall"] for r in rs)
        p2plus = sum(r["poles_v2"] >= 2 for r in rs)
        p3 = sum(r["poles_v2"] >= 3 for r in rs)
        by_stage = {}
        for st in sorted({r["stage"] for r in rs}):
            sub = [r for r in rs if r["stage"] == st]
            by_stage[st] = dict(
                n=len(sub),
                v2=sum(r["passed_v2"] for r in sub),
                v2_lane=sum(r["passed_v2_lane"] for r in sub),
                v1=sum(r["passed_v1"] for r in sub),
                no_fall=sum(r["no_fall"] for r in sub),
                med_switches=float(np.median([r["post_push_switches"] for r in sub])),
            )
        by_scale = {}
        for sc in sorted({r["scale"] for r in rs}):
            sub = [r for r in rs if r["scale"] == sc]
            by_scale[f"{sc:g}x"] = dict(
                n=len(sub), v2=sum(r["passed_v2"] for r in sub), v2_lane=sum(r["passed_v2_lane"] for r in sub), v1=sum(r["passed_v1"] for r in sub)
            )
        by_az = {}
        for az in sorted({r["azimuth_deg"] for r in rs}):
            sub = [r for r in rs if r["azimuth_deg"] == az]
            by_az[f"{az:g}deg"] = dict(n=len(sub), v2=sum(r["passed_v2"] for r in sub), no_fall=sum(r["no_fall"] for r in sub))
        arm_stats[arm] = dict(
            n=n, v2=v2, v2_pct=round(100.0 * v2 / n, 2),
            v2_lane=v2l, v2_lane_pct=round(100.0 * v2l / n, 2),
            v1=v1, v1_pct=round(100.0 * v1 / n, 2),
            no_fall=nof, no_fall_pct=round(100.0 * nof / n, 2),
            poles_2plus=p2plus, poles_3=p3,
            by_stage=by_stage, by_scale=by_scale, by_azimuth=by_az,
        )

    paired = {}
    if "frozen_residual" in by_arm and "neon_cam_v3" in by_arm:
        for cand in ("neon_proprio_v4", "neon_cam_v4_single", "neon_cam_v4_ens"):
            if cand not in by_arm:
                continue
            paired[f"{cand}_vs_frozen_residual_v2"] = paired_onset_bootstrap(by_arm[cand], by_arm["frozen_residual"], "passed_v2")
            paired[f"{cand}_vs_neon_cam_v3_v2"] = paired_onset_bootstrap(by_arm[cand], by_arm["neon_cam_v3"], "passed_v2")
            paired[f"{cand}_vs_neon_cam_v3_v2_lane"] = paired_onset_bootstrap(by_arm[cand], by_arm["neon_cam_v3"], "passed_v2_lane")
            if cand == "neon_proprio_v4":
                paired[f"{cand}_vs_neon_proprio_v3_v2"] = paired_onset_bootstrap(by_arm[cand], by_arm["neon_proprio_v3"], "passed_v2")
            # Stage-stratified vs neon_cam_v3
            for st in ("early", "mid"):
                rc = [r for r in by_arm[cand] if r["stage"] == st]
                rr = [r for r in by_arm["neon_cam_v3"] if r["stage"] == st]
                if rc and rr:
                    paired[f"{cand}_vs_neon_cam_v3_v2_{st}"] = paired_onset_bootstrap(rc, rr, "passed_v2")
    return dict(arms=arm_stats, paired=paired)


def main():
    t0 = time.time()
    freeze_path = EXP / "freeze.json"
    freeze = read(freeze_path)
    reg = read(EXP / "registration.json")

    # 1. Verify freeze integrity before running ANY holdout episode!
    assert sha256(EXP / "registration.json") == freeze["registration_sha256"], "registration.json modified after freeze!"
    assert sha256(LAB / "src" / "finish_referee.py") == freeze["code_sha256"]["src/finish_referee.py"], "finish_referee.py modified!"
    for rel, h in freeze["checkpoint_sha256"].items():
        assert sha256(LAB / rel) == h, f"Checkpoint {rel} modified after freeze!"
    print(f"Verified freeze.json ({sha256(freeze_path)[:16]}...) and all checkpoint/code SHA-256s!", flush=True)

    splits = [
        ("regression",              [None] + reg["late"],       "regression"),
        ("holdout_96",              reg["holdout_96"],          "holdout"),
        ("historical_holdout_96",   reg["historical_holdout_96"], "historical_holdout"),
        ("multi_axis_holdout_96",   reg["multi_axis_holdout_96"], None),
        ("high_impulse_holdout_32", reg["high_impulse_holdout_32"], None),
    ]

    all_results = {}
    csv_rows = []

    with ProcessPoolExecutor(max_workers=6, initializer=init_aw, initargs=(str(freeze_path),)) as ex:
        for split_name, cases, reuse_p1 in splits:
            ts = time.time()
            tasks = [(split_name, c, arm, reuse_p1) for arm in ARMS for c in cases]
            print(f"\n>>> Running split [{split_name}]: {len(cases)} cases x {len(ARMS)} arms = {len(tasks)} episodes (reuse_p1={reuse_p1})...", flush=True)
            rows = list(ex.map(run_case_arm, tasks))
            all_results[split_name] = rows
            for r in rows:
                csv_rows.append(dict(split=split_name, **{k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()}))

            summ = summarize_split(rows)
            print(f"=== [{split_name}] Results ({time.time()-ts:.1f}s) ===", flush=True)
            for arm in ARMS:
                st = summ["arms"][arm]
                eb = st["by_stage"].get("early", {})
                mb = st["by_stage"].get("mid", {})
                em_str = f"E={eb.get('v2',0):2d}/{eb.get('n',0):2d} M={mb.get('v2',0):2d}/{mb.get('n',0):2d}" if eb else f"all={st['v2']}/{st['n']}"
                print(
                    f"  {arm:20s}: v2={st['v2']:2d}/{st['n']:2d} ({st['v2_pct']:5.1f}%, {em_str}) | "
                    f"v2L={st['v2_lane']:2d}/{st['n']:2d} | v1={st['v1']:2d}/{st['n']:2d} | NoF={st['no_fall']:2d}/{st['n']:2d} ({st['no_fall_pct']:5.1f}%)",
                    flush=True,
                )
            if split_name != "regression":
                for pkey in (
                    "neon_cam_v4_ens_vs_neon_cam_v3_v2",
                    "neon_cam_v4_single_vs_neon_cam_v3_v2",
                    "neon_proprio_v4_vs_neon_proprio_v3_v2",
                    "neon_cam_v4_ens_vs_frozen_residual_v2",
                ):
                    if pkey in summ["paired"]:
                        p = summ["paired"][pkey]
                        print(f"    PAIRED {pkey:40s}: +{p['rescued']}/-{p['lost']} (net {p['net']:+d}, {p['diff_pp']:+.2f} pp, 95% CI [{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}] pp)", flush=True)

    acc_dir = EXP / "acceptance"
    acc_dir.mkdir(parents=True, exist_ok=True)
    write_json(acc_dir / "results.json", all_results)
    summary = dict(
        experiment="neon-multistep-02",
        referee=POST_POLE3_REFEREE,
        freeze_sha256=sha256(freeze_path),
        registration_sha256=freeze["registration_sha256"],
        splits={sn: summarize_split(all_results[sn]) for sn in all_results},
    )
    write_json(acc_dir / "summary.json", summary)

    csv_path = acc_dir / "paired-evaluation.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    print(f"\nALL 5 BENCHMARKS COMPLETE in {time.time()-t0:.1f}s! Saved summary.json, results.json, paired-evaluation.csv.", flush=True)


if __name__ == "__main__":
    main()
