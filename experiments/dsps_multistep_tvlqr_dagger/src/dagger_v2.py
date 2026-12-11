"""Fast Interactive Post-Pole-3 Multi-Step DAgger v2 (fork-CoW runner + FastOnboardSensors + CAMERA_INTERVAL=2 CNN cache)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from fast_runtime import CachedV4Model, FastNeonV4Policy, FastOnboardSensors
from push_imu import make_imu_runner
from recovery_io import NOMINAL, pulse, read, save_npz, write_json
from referee_v2 import score_v2_from_trace
from sim import episode
from teacher_v2 import apply_fb, compute_local_aux
from test_spike_cleaned_lqr import state_error

_DAG_PARENT = {}
DW = {}


def init_dw(gain, res_fade, rxy_floor, out_dir_str):
    torch.set_num_threads(1)
    runner = _DAG_PARENT["runner"]
    runner.env.d = mujoco.MjData(runner.env.m)
    use_cam = _DAG_PARENT["use_cam"]
    sensors = FastOnboardSensors(
        runner,
        use_camera=use_cam,
        nom_qpos=_DAG_PARENT["nom"]["qpos"],
        nom_rgb=_DAG_PARENT["nom_rgb"],
    )
    pol = FastNeonV4Policy(
        [(_DAG_PARENT["cached_model"], 1.0)],
        gain=gain,
        res_fade_start=505 if res_fade else None,
        res_fade_end=518 if res_fade else None,
        rxy_tail_floor=rxy_floor,
        rxy_fade_start=506 if rxy_floor < 1.0 else None,
        rxy_fade_end=522 if rxy_floor < 1.0 else None,
    )
    DW.clear()
    DW.update(
        runner=runner, sensors=sensors, pol=pol,
        nom=_DAG_PARENT["nom"], Ks=_DAG_PARENT["Ks"], win_law=_DAG_PARENT["win_law"],
        offset=_DAG_PARENT["offset"], use_cam=use_cam, out=Path(out_dir_str),
    )


def collect_one(spec):
    runner, sensors, pol = DW["runner"], DW["sensors"], DW["pol"]
    m = runner.env.m
    nom = DW["nom"]
    nom_q, nom_v, nom_u = nom["qpos"], nom["qvel"], nom["motor_actions"]
    Ks = DW["Ks"]
    ora_lid = DW["win_law"].get(spec["case"], 0)
    K_ora = Ks[ora_lid]
    offset = DW["offset"]
    out = DW["out"]
    dist = pulse(spec)

    pol.reset()
    state_errs, local_auxs, oracle_du, exec_du = [], [], [], []
    branch_snaps = {}

    def student_ctrl(k, obs):
        err = state_error(m, nom_q[k], nom_v[k], runner.env.d)
        laux = compute_local_aux(nom_q[k], nom_v[k], runner.env.d.qpos, runner.env.d.qvel)
        state_errs.append(err)
        local_auxs.append(laux)
        tgt = np.zeros(22, dtype=np.float64) if k <= spec["tick"] else apply_fb(K_ora[k], err, 1.0, 1.0, 0.45)
        oracle_du.append(tgt)
        if k > spec["tick"] + 12 and k <= 525:
            rxy = float(np.linalg.norm(err[:2]))
            bxy = float(np.linalg.norm(err[28:30]))
            rot = float(np.linalg.norm(err[3:6]))
            if rot < 0.30 and rxy < 0.14 and bxy < 0.24:
                if (k - spec["tick"]) % 35 == 20 or k in (195, 240, 290, 345, 395, 445, 485):
                    branch_snaps[k] = True
        u = pol.act(obs.body, obs.rgb)
        exec_du.append(u - nom_u[k])
        return u

    tr = episode(runner, offset, student_ctrl, sensors=sensors, pulse=dist, record=True)
    sc = score_v2_from_trace(tr)
    se_arr = np.asarray(state_errs, dtype=np.float32)
    la_arr = np.asarray(local_auxs, dtype=np.float32)
    ora_arr = np.asarray(oracle_du, dtype=np.float32)
    ex_arr = np.asarray(exec_du, dtype=np.float32)
    support = tr["physical"][:, 9:11].reshape(-1, 10, 2).mean(axis=1).astype(np.float32)
    prior_sup = np.vstack((np.zeros((1, 2), dtype=np.float32), support[:-1]))

    entries = []
    start = max(0, spec["tick"] - 3)
    T_ep = len(tr["body"])
    end = T_ep
    if sc["passed_v2"] and sc["joint_finish_s"] is not None:
        end = min(T_ep, int(np.ceil(sc["joint_finish_s"] / 0.02)) + 3)
    else:
        for k in range(spec["tick"] + 1, T_ep):
            rxy = float(np.linalg.norm(se_arr[k, :2]))
            bxy = float(np.linalg.norm(se_arr[k, 28:30]))
            rot = float(np.linalg.norm(se_arr[k, 3:6]))
            if rxy > 0.16 or bxy > 0.26 or rot > 0.34 or tr["physical"][k * 10:(k + 1) * 10, 7:9].any():
                end = k
                break

    if end - spec["tick"] >= 20:
        prev_du = np.vstack((np.zeros((1, 22), dtype=np.float32), ex_arr[start:end - 1]))
        fname = f"onpolicy-{spec['case']}.npz"
        payload = dict(
            body=tr["body"][start:end].astype(np.float32),
            executed_prev_du=prev_du,
            target_nom_delta=ora_arr[start:end],
            state_err=se_arr[start:end],
            local_aux=la_arr[start:end],
            prior_support=prior_sup[start:end],
        )
        if DW["use_cam"]:
            payload["rgb"] = tr["rgb"][start:end].astype(np.uint8)
        save_npz(out / fname, **payload)
        entries.append(dict(
            case=spec["case"], stage=spec["stage"], subset=spec.get("subset", ""),
            tick=spec["tick"], scale=spec["scale"], kind="onpolicy",
            student_passed_v2=sc["passed_v2"], start=start, end=end, file=fname,
            weight=0.95 if sc["passed_v2"] else 1.30,
        ))

    branch_ok = False
    if not sc["passed_v2"] and branch_snaps:
        all_ks = sorted(branch_snaps.keys(), reverse=True)
        if len(all_ks) <= 6:
            cand_ks = all_ks
        else:
            pick = np.linspace(0, len(all_ks) - 1, 6).round().astype(int)
            cand_ks = [all_ks[i] for i in dict.fromkeys(pick.tolist())]
        law_order = ([ora_lid] + [lid for lid in (0, 1, 2, 3, 6, 15) if lid != ora_lid])[:6]
        found_branch = None

        for kb in cand_ks:
            for lid in law_order:
                K_rec = Ks[lid]
                def test_branch_ctrl(k, obs):
                    if k < kb:
                        return nom_u[k] + ex_arr[k].astype(np.float64)
                    err = state_error(m, nom_q[k], nom_v[k], runner.env.d)
                    return nom_u[k] + apply_fb(K_rec[k], err, 1.0, 1.0, 0.48)
                tr_b = episode(runner, offset, test_branch_ctrl, pulse=dist, record=False)
                sc_b = score_v2_from_trace(tr_b)
                if sc_b["passed_v2"]:
                    found_branch = (kb, lid)
                    break
            if found_branch is not None:
                break

        if found_branch is not None:
            kb, lid = found_branch
            K_rec = Ks[lid]
            b_se, b_la, b_tgt, b_exec = [], [], [], []
            def rec_branch_ctrl(k, obs):
                err = state_error(m, nom_q[k], nom_v[k], runner.env.d)
                laux = compute_local_aux(nom_q[k], nom_v[k], runner.env.d.qpos, runner.env.d.qvel)
                b_se.append(err)
                b_la.append(laux)
                tgt = np.zeros(22, dtype=np.float64) if k <= spec["tick"] else apply_fb(K_rec[k], err, 1.0, 1.0, 0.48)
                b_tgt.append(tgt)
                du = ex_arr[k].astype(np.float64) if k < kb else tgt
                b_exec.append(du)
                return nom_u[k] + du

            tr_f = episode(runner, offset, rec_branch_ctrl, sensors=sensors, pulse=dist, record=True)
            sc_f = score_v2_from_trace(tr_f)
            if sc_f["passed_v2"]:
                branch_ok = True
                Tf = len(tr_f["body"])
                end_f = min(Tf, int(np.ceil(sc_f["joint_finish_s"] / 0.02)) + 3) if sc_f["joint_finish_s"] else Tf
                b_se_a = np.asarray(b_se, dtype=np.float32)
                b_la_a = np.asarray(b_la, dtype=np.float32)
                b_tgt_a = np.asarray(b_tgt, dtype=np.float32)
                b_ex_a = np.asarray(b_exec, dtype=np.float32)
                sup_f = tr_f["physical"][:, 9:11].reshape(-1, 10, 2).mean(axis=1).astype(np.float32)
                psup_f = np.vstack((np.zeros((1, 2), dtype=np.float32), sup_f[:-1]))
                prev_du_f = np.vstack((np.zeros((1, 22), dtype=np.float32), b_ex_a[start:end_f - 1]))
                fname = f"branch-{spec['case']}.npz"
                payload = dict(
                    body=tr_f["body"][start:end_f].astype(np.float32),
                    executed_prev_du=prev_du_f,
                    target_nom_delta=b_tgt_a[start:end_f],
                    state_err=b_se_a[start:end_f],
                    local_aux=b_la_a[start:end_f],
                    prior_support=psup_f[start:end_f],
                )
                if DW["use_cam"]:
                    payload["rgb"] = tr_f["rgb"][start:end_f].astype(np.uint8)
                save_npz(out / fname, **payload)
                entries.append(dict(
                    case=spec["case"], stage=spec["stage"], subset=spec.get("subset", ""),
                    tick=spec["tick"], scale=spec["scale"], kind="verified_branch",
                    branch_tick=kb, branch_law=lid, student_passed_v2=False,
                    start=start, end=end_f, file=fname, weight=1.65,
                ))

    return dict(
        case=spec["case"], stage=spec["stage"], subset=spec.get("subset", ""),
        student_passed_v2=sc["passed_v2"], student_passed_v2_lane=sc["passed_v2_lane"],
        student_passed_v1=sc["passed_v1"], no_fall=sc["first_fall_s"] is None,
        branch_ok=branch_ok, entries=entries,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", type=str, default="core_lat", choices=["core", "core_lat", "all"])
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--res-fade", action="store_true")
    ap.add_argument("--rxy-floor", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    os.environ["LP_NUM_THREADS"] = "1"
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    reg = read(EXP / "registration.json")
    t_sum = read(EXP / "teacher" / "teacher_v2_summary.json")
    win_law = {c["case"]: int(c["segments"][0][1]) for c in t_sum["cases"] if c.get("passed_v2") and c.get("segments")}

    pdir = EXP / "eval_plants_shared"
    pdir.mkdir(parents=True, exist_ok=True)
    runner = make_imu_runner(pdir)
    with np.load(NOMINAL, allow_pickle=False) as z:
        nom = {k: z[k].copy() for k in ("qpos", "qvel", "motor_actions")}
    with np.load(EXP / "teacher" / "nominal-onboard-ref.npz", allow_pickle=False) as z:
        nom_rgb = z["rgb_ref"].copy()
    with np.load(EXP / "teacher" / "lqr_bank_v2.npz", allow_pickle=False) as z:
        Ks = z["Ks"].copy()
    cm = CachedV4Model(args.ckpt, use_ema=args.ema)
    _DAG_PARENT.update(
        runner=runner, nom=nom, nom_rgb=nom_rgb, Ks=Ks, win_law=win_law,
        offset=np.asarray(reg["offset_forward_left_m"]),
        use_cam=cm.use_camera, cached_model=cm,
    )

    if args.subset == "core":
        cases = reg["development_core"]
    elif args.subset == "core_lat":
        lat = [c for c in reg["development_expand"] if c["subset"].startswith("lateral_")]
        cases = reg["development_core"] + lat
    else:
        cases = reg["development_all"]

    print(f"Fast DAgger v2 on {len(cases)} cases ({args.subset}), workers={args.workers}, ckpt={args.ckpt} (ema={args.ema})", flush=True)
    ctx = mp.get_context("fork")
    all_entries, summaries = [], []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=init_dw,
        initargs=(args.gain, args.res_fade, args.rxy_floor, str(args.out)),
    ) as ex:
        for idx, res in enumerate(ex.map(collect_one, cases, chunksize=1), 1):
            summaries.append({k: v for k, v in res.items() if k != "entries"})
            all_entries.extend(res["entries"])
            if idx % 50 == 0 or idx == len(cases):
                sp = sum(r["student_passed_v2"] for r in summaries)
                spl = sum(r["student_passed_v2_lane"] for r in summaries)
                br = sum(r["branch_ok"] for r in summaries)
                print(f"  [{idx:3d}/{len(cases)}] student_v2={sp}/{idx} ({100*sp/idx:.1f}%), v2L={spl}/{idx}, branches={br} ({time.time()-t0:.1f}s)", flush=True)

    write_json(args.out / "index.json", dict(
        ckpt=str(args.ckpt), gain=args.gain, ema=args.ema, subset=args.subset,
        student_passed_v2=sum(r["student_passed_v2"] for r in summaries),
        student_passed_v2_lane=sum(r["student_passed_v2_lane"] for r in summaries),
        student_passed_v1=sum(r["student_passed_v1"] for r in summaries),
        total=len(summaries),
        verified_branches=sum(r["branch_ok"] for r in summaries),
        entries=all_entries,
        cases=summaries,
    ))
    print(f"Saved {len(all_entries)} DAgger entries in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
