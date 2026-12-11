"""Post-Pole-3 multi-step teacher over 346 expanded dev cases with tick-0 onboard + auxiliary replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from neon_io import OnboardSensors
from push_imu import make_imu_runner
from recovery_io import NOMINAL, pulse, read, save_npz, sha256, write_json
from referee_v2 import score_v2_from_trace
from sim import STEPS, episode
from sweep_lqr_v2_exact import riccati_post_p3
from test_spike_cleaned_lqr import clean_AB, state_error


def build_lqr_bank_v2(out_path):
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as z:
            return z["Ks"], [str(x) for x in z["names"]]
    with np.load(P1 / "diagnostics" / "linearization-small-central.npz", allow_pickle=False) as z:
        AB = z["AB"]
    ab_cache = {}
    for pair in [(150., 18.), (180., 20.), (200., 20.), (250., 22.), (300., 25.), (350., 25.)]:
        ab_cache[pair] = clean_AB(AB, pair[0], pair[1], "sv_cap")[:2]

    # First 4 laws are the orthogonal basis embedded directly in NeonV4Net!
    specs = [
        ("k0_v2_fade492_506",  (250., 22.), dict(r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=120., fade_start=492, fade_end=506)),
        ("k1_v2_a200_r05",     (200., 20.), dict(r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=120., fade_start=498, fade_end=512)),
        ("k2_v2_a250_r12_nof", (250., 22.), dict(r_leg=0.12, r_upper=0.30, discount=0.985, k_cap=90., fade_start=498, fade_end=512)),
        ("k3_v2_sm1_robust",   (250., 22.), dict(r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=120., smooth_k=1, fade_start=498, fade_end=512)),
        # 12 diverse post-Pole-3 fallback laws for broad multi-axis & high-impulse coverage
        ("k4_v2_fade498_512",  (250., 22.), dict(r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=120., fade_start=498, fade_end=512)),
        ("k5_v2_a200_r08",     (200., 20.), dict(r_leg=0.08, r_upper=0.22, discount=0.99, k_cap=100., fade_start=498, fade_end=512)),
        ("k6_v2_a250_hiB20",   (250., 22.), dict(q_ball=(20.,20.,0.6), v_ball=(1.3,1.3,0.18), r_leg=0.06, r_upper=0.18, discount=0.99, k_cap=120., fade_start=498, fade_end=512)),
        ("k7_v2_a250_hiR",     (250., 22.), dict(q_root=(14.,14.,16.,14.,14.,10.), q_ball=(14.,14.,0.5), r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=120., fade_start=498, fade_end=512)),
        ("k8_v2_a300_r08",     (300., 25.), dict(r_leg=0.08, r_upper=0.24, discount=0.99, k_cap=120., fade_start=498, fade_end=512)),
        ("k9_v2_a180_r06",     (180., 20.), dict(r_leg=0.06, r_upper=0.18, discount=0.99, k_cap=100., fade_start=498, fade_end=512)),
        ("k10_v2_a250_r03",    (250., 22.), dict(r_leg=0.03, r_upper=0.10, discount=0.99, k_cap=140., fade_start=492, fade_end=506)),
        ("k11_v2_a200_r025",   (200., 20.), dict(r_leg=0.025, r_upper=0.08, discount=0.992, k_cap=150., fade_start=492, fade_end=506)),
        ("k12_v2_a150_r06",    (150., 18.), dict(r_leg=0.06, r_upper=0.18, discount=0.985, k_cap=100., fade_start=498, fade_end=512)),
        ("k13_v2_a350_r10",    (350., 25.), dict(r_leg=0.10, r_upper=0.30, discount=0.985, k_cap=110., fade_start=498, fade_end=512)),
        ("k14_v2_a250_hiB30",  (250., 22.), dict(q_ball=(30.,30.,0.8), v_ball=(2.0,2.0,0.22), r_leg=0.05, r_upper=0.15, discount=0.99, k_cap=140., fade_start=495, fade_end=508)),
        ("k15_v2_a250_soft18", (250., 22.), dict(q_root=(10.,10.,12.,10.,10.,6.), r_leg=0.18, r_upper=0.45, discount=0.98, k_cap=75., fade_start=492, fade_end=506)),
    ]
    Ks, names = [], []
    for name, ab_key, kw in specs:
        Ks.append(riccati_post_p3(*ab_cache[ab_key], **kw))
        names.append(name)
    Ks = np.asarray(Ks, dtype=np.float64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, Ks=Ks, names=np.asarray(names))
    return Ks, names


def apply_fb(K, err, alpha_rob=1.0, alpha_ball=1.0, clip_u=0.45):
    e = err.copy()
    if alpha_rob != 1.0:
        e[:28] *= alpha_rob
        e[34:62] *= alpha_rob
    if alpha_ball != 1.0:
        e[28:34] *= alpha_ball
        e[62:68] *= alpha_ball
    du = -(K @ e)
    return clip_u * np.tanh(du / clip_u)


def yaw_from_quat(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def compute_local_aux(nom_q, nom_v, qpos, qvel):
    """Compute 7-dim robot-heading-frame auxiliary visual targets (training-only supervision).
    Returns: [dp_ball_rel_local(3), dp_rob_xy_local(2), dv_ball_rel_local(2)]
    """
    yaw_nom = yaw_from_quat(nom_q[3:7])
    c, s = np.cos(-yaw_nom), np.sin(-yaw_nom)
    R2 = np.array([[c, -s], [s, c]], dtype=np.float64)

    p_rob_nom = nom_q[:3]
    p_ball_nom = nom_q[29:32]
    p_rob = qpos[:3]
    p_ball = qpos[29:32]

    dp_rob_xy = R2 @ (p_rob[:2] - p_rob_nom[:2])
    rel_cur = p_ball - p_rob
    rel_nom = p_ball_nom - p_rob_nom
    dp_rel_xy = R2 @ (rel_cur[:2] - rel_nom[:2])
    dp_rel_z = float(rel_cur[2] - rel_nom[2])

    v_rel_cur = qvel[28:30] - qvel[:2]
    v_rel_nom = nom_v[28:30] - nom_v[:2]
    dv_rel_xy = R2 @ (v_rel_cur - v_rel_nom)

    return np.array([
        dp_rel_xy[0], dp_rel_xy[1], dp_rel_z,
        dp_rob_xy[0], dp_rob_xy[1],
        dv_rel_xy[0], dv_rel_xy[1],
    ], dtype=np.float32)


def rank_score(sc):
    return (
        int(sc["passed_v2"]),
        int(sc["passed_v2_lane"]),
        int(sc["poles_v2"]),
        int(sc["paired_crossings"]),
        int(sc["first_fall_s"] is None),
        int(sc["steps"]),
        -float(min(sc["max_gap_pre_p3_m"], 5.0)),
    )


W = {}


def init_worker(bank_path_str):
    reg = read(EXP / "registration.json")
    pid = os.getpid()
    runner = make_imu_runner(EXP / "teacher" / "plants" / str(pid))
    with np.load(NOMINAL, allow_pickle=False) as z:
        nom = dict(z)
    with np.load(bank_path_str, allow_pickle=False) as z:
        Ks = z["Ks"]
        names = [str(x) for x in z["names"]]
    sensors_cam = OnboardSensors(runner, use_camera=True)
    W.update(
        runner=runner, nom=nom, Ks=Ks, names=names,
        offset=np.asarray(reg["offset_forward_left_m"]),
        sensors_cam=sensors_cam,
    )


def run_schedule(spec, segments):
    """Fast headless rollout of a piecewise-constant TV-LQR schedule from tick 0."""
    runner = W["runner"]
    m = runner.env.m
    nom_q, nom_v, nom_u = W["nom"]["qpos"], W["nom"]["qvel"], W["nom"]["motor_actions"]
    Ks = W["Ks"]
    dist = pulse(spec)

    def ctrl(k, obs):
        if k <= spec["tick"]:
            return nom_u[k]
        seg = segments[-1]
        for s in segments:
            if k < s[0]:
                seg = s
                break
        _, law_id, a_rob, a_ball, clip_u = seg
        err = state_error(m, nom_q[k], nom_v[k], runner.env.d)
        return nom_u[k] + apply_fb(Ks[law_id][k], err, a_rob, a_ball, clip_u)

    tr = episode(runner, W["offset"], ctrl, pulse=dist, record=False)
    return score_v2_from_trace(tr)


def solve_and_record(spec):
    out_dir = EXP / "teacher" / "cases" / spec["case"]
    npz_path = out_dir / "fresh-replay.npz"
    meta_path = out_dir / "meta.json"
    if npz_path.exists() and meta_path.exists():
        m_prev = read(meta_path)
        if m_prev.get("passed_v2"):
            return m_prev

    best = None  # (rank, tier, segs, sc)
    # Tier 0: Try the 4 core embedded basis laws first for maximal consistency!
    for law_id in (0, 1, 2, 3):
        segs = [(9999, law_id, 1.0, 1.0, 0.45)]
        sc = run_schedule(spec, segs)
        cand = (rank_score(sc), f"tier0_basis{law_id}", segs, sc)
        if best is None or cand[0] > best[0]:
            best = cand
        if sc["passed_v2"] and sc["passed_v2_lane"]:
            break
    # If any core basis passed v2 (even without lane), prefer it over higher-tier fallback unless lane needed
    if not best[3]["passed_v2"]:
        # Tier 1: Remaining 12 single laws + ball gain modifiers on top 4 laws
        tier1_cands = [(9999, lid, 1.0, 1.0, 0.45) for lid in range(4, len(W["Ks"]))]
        for lid in (0, 1, 2, 3, 6, 7):
            for ab in (0.75, 1.25):
                tier1_cands.append((9999, lid, 1.0, ab, 0.45))
            tier1_cands.append((9999, lid, 1.0, 1.0, 0.55))
        for seg_tuple in tier1_cands:
            segs = [seg_tuple]
            sc = run_schedule(spec, segs)
            cand = (rank_score(sc), f"tier1_L{seg_tuple[1]}", segs, sc)
            if cand[0] > best[0]:
                best = cand
            if sc["passed_v2"]:
                break

    if not best[3]["passed_v2"]:
        # Tier 2: 2-segment multi-step beam for toughest cases (high-impulse / hard lateral)
        tk = spec["tick"]
        splits = [tk + 90, tk + 160] if tk < 240 else [tk + 80, 400]
        prefix_laws = [0, 1, 2, 6, 7, 10, 11, 14]
        suffix_laws = [0, 1, 2, 3, 5, 7, 15]
        found = False
        for sp in splits:
            for p_lid in prefix_laws:
                for s_lid in suffix_laws:
                    if p_lid == s_lid:
                        continue
                    segs = [(sp, p_lid, 1.0, 1.0, 0.48), (9999, s_lid, 1.0, 1.0, 0.45)]
                    sc = run_schedule(spec, segs)
                    cand = (rank_score(sc), f"tier2_{p_lid}_{s_lid}_s{sp}", segs, sc)
                    if cand[0] > best[0]:
                        best = cand
                    if sc["passed_v2"]:
                        found = True
                        break
                if found:
                    break
            if found:
                break

    _, tier, segs, _ = best

    # Fresh tick-0 onboard replay with camera + state_err + local_aux + support!
    runner = W["runner"]
    m = runner.env.m
    nom_q, nom_v, nom_u = W["nom"]["qpos"], W["nom"]["qvel"], W["nom"]["motor_actions"]
    Ks = W["Ks"]
    dist = pulse(spec)

    state_errs = []
    local_auxs = []
    target_dus = []

    def rec_ctrl(k, obs):
        err = state_error(m, nom_q[k], nom_v[k], runner.env.d)
        laux = compute_local_aux(nom_q[k], nom_v[k], runner.env.d.qpos, runner.env.d.qvel)
        state_errs.append(err)
        local_auxs.append(laux)
        if k <= spec["tick"]:
            du = np.zeros(22, dtype=np.float64)
        else:
            seg = segs[-1]
            for s in segs:
                if k < s[0]:
                    seg = s
                    break
            _, law_id, a_rob, a_ball, clip_u = seg
            du = apply_fb(Ks[law_id][k], err, a_rob, a_ball, clip_u)
        target_dus.append(du)
        return nom_u[k] + du

    tr = episode(runner, W["offset"], rec_ctrl, sensors=W["sensors_cam"], pulse=dist, record=True)
    sc_fresh = score_v2_from_trace(tr)

    se_arr = np.asarray(state_errs, dtype=np.float32)
    la_arr = np.asarray(local_auxs, dtype=np.float32)
    du_arr = np.asarray(target_dus, dtype=np.float32)
    support = tr["physical"][:, 9:11].reshape(-1, 10, 2).mean(axis=1).astype(np.float32)
    prior_sup = np.vstack((np.zeros((1, 2), dtype=np.float32), support[:-1]))

    # Save compactly from start = max(0, tick - 3) to end (joint finish + 3 ticks)
    T_ep = len(tr["body"])
    start = max(0, spec["tick"] - 3)
    if sc_fresh["joint_finish_s"] is not None:
        end = min(T_ep, int(np.ceil(sc_fresh["joint_finish_s"] / 0.02)) + 3)
    else:
        end = T_ep

    out_dir.mkdir(parents=True, exist_ok=True)
    prev_du = np.vstack((np.zeros((1, 22), dtype=np.float32), du_arr[start:end - 1]))
    save_npz(
        npz_path,
        body=tr["body"][start:end].astype(np.float32),
        rgb=tr["rgb"][start:end].astype(np.uint8),
        executed_prev_du=prev_du,
        target_nom_delta=du_arr[start:end],
        state_err=se_arr[start:end],
        local_aux=la_arr[start:end],
        prior_support=prior_sup[start:end],
        start=np.int32(start),
        end=np.int32(end),
        push_tick=np.int32(spec["tick"]),
    )

    meta = dict(
        case=spec["case"],
        stage=spec["stage"],
        subset=spec.get("subset", "core_128"),
        tick=spec["tick"],
        sign=spec["sign"],
        azimuth_deg=spec.get("azimuth_deg", 0.0),
        scale=spec["scale"],
        tier=tier,
        segments=segs,
        start=start,
        end=end,
        passed_v2=sc_fresh["passed_v2"],
        passed_v2_lane=sc_fresh["passed_v2_lane"],
        passed_v1=sc_fresh["passed_v1"],
        joint_finish_s=sc_fresh["joint_finish_s"],
        max_gap_pre_p3_m=sc_fresh["max_gap_pre_p3_m"],
        failures_v2=sc_fresh["failures_v2"],
        npz_rel=str(npz_path.relative_to(EXP)),
    )
    write_json(meta_path, meta)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()

    bank_path = EXP / "teacher" / "lqr_bank_v2.npz"
    Ks, names = build_lqr_bank_v2(bank_path)
    print(f"Built lqr_bank_v2 ({Ks.shape}, sha256={sha256(bank_path)[:16]}...) in {time.time()-t0:.1f}s", flush=True)

    reg = read(EXP / "registration.json")
    cases = reg["development_all"]
    print(f"Solving & recording {len(cases)} expanded dev cases with {args.workers} workers...", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(str(bank_path),)) as ex:
        for idx, meta in enumerate(ex.map(solve_and_record, cases), 1):
            results.append(meta)
            if idx % 25 == 0 or idx == len(cases):
                pv2 = sum(r["passed_v2"] for r in results)
                pv2l = sum(r["passed_v2_lane"] for r in results)
                t0c = sum(r["passed_v2"] and r["tier"].startswith("tier0") for r in results)
                print(f"  [{idx:3d}/{len(cases)}] passed_v2={pv2}/{idx} ({100*pv2/idx:.1f}%), v2_lane={pv2l}/{idx}, tier0_basis={t0c}/{pv2} ({time.time()-t0:.1f}s)", flush=True)

    # Breakdown by subset
    from collections import Counter
    sub_tot, sub_v2, sub_v2l = Counter(), Counter(), Counter()
    for r in results:
        s = r["subset"]
        sub_tot[s] += 1
        sub_v2[s] += int(r["passed_v2"])
        sub_v2l[s] += int(r["passed_v2_lane"])
    print("\n=== Teacher v2 Summary by Subset ===")
    for s in sorted(sub_tot):
        print(f"  {s:22s}: v2={sub_v2[s]:3d}/{sub_tot[s]:3d} | v2_lane={sub_v2l[s]:3d}/{sub_tot[s]:3d}")

    summary = dict(
        lqr_bank_v2_sha256=sha256(bank_path),
        law_names=names,
        total=len(results),
        passed_v2=sum(r["passed_v2"] for r in results),
        passed_v2_lane=sum(r["passed_v2_lane"] for r in results),
        passed_v1=sum(r["passed_v1"] for r in results),
        by_subset={s: dict(total=sub_tot[s], passed_v2=sub_v2[s], passed_v2_lane=sub_v2l[s]) for s in sorted(sub_tot)},
        cases=results,
    )
    write_json(EXP / "teacher" / "teacher_v2_summary.json", summary)
    print(f"Saved teacher_v2_summary.json ({summary['passed_v2']}/{summary['total']} passed_v2) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
