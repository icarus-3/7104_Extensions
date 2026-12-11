"""Step 5: Final dev-only check, pre-holdout onboard sensor & latency audit, and freeze.json lock."""

from concurrent.futures import ProcessPoolExecutor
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

from neon_io import FROZEN_RESIDUAL_CKPT, OnboardSensors
from probe_rxy_and_combos import NeonV4DeployPolicy, init_pw, run_one
from push_imu import make_imu_runner
from recovery_io import NOMINAL, WEIGHTS, pulse, read, sha256, write_json
from referee_v2 import POST_POLE3_REFEREE, score_v2_from_trace
from sim import episode


def eval_candidate(name, cfg, regs, dev_core, dev_lat):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6, initializer=init_pw, initargs=(cfg,)) as ex:
        r_reg = list(ex.map(run_one, regs))
        r_core = list(ex.map(run_one, dev_core))
        r_lat = list(ex.map(run_one, dev_lat))
    res = dict(
        name=name,
        reg_v2=sum(x[1] for x in r_reg),
        reg_v1=sum(x[3] for x in r_reg),
        core_v2=sum(x[1] for x in r_core),
        core_e=sum(x[1] for x in r_core if x[0] == "early"),
        core_m=sum(x[1] for x in r_core if x[0] == "mid"),
        core_v2l=sum(x[2] for x in r_core),
        core_v1=sum(x[3] for x in r_core),
        core_nof=sum(x[4] for x in r_core),
        lat_v2=sum(x[1] for x in r_lat),
        lat_e=sum(x[1] for x in r_lat if x[0] == "early"),
        lat_m=sum(x[1] for x in r_lat if x[0] == "mid"),
        lat_nof=sum(x[4] for x in r_lat),
        tot_200=sum(x[1] for x in r_core) + sum(x[1] for x in r_lat),
        elapsed_s=round(time.time() - t0, 1),
    )
    print(
        f"  {name:26s} | reg={res['reg_v2']}/7(v1={res['reg_v1']}/7) | "
        f"core={res['core_v2']:3d}/128 (E={res['core_e']:2d}/64 M={res['core_m']:2d}/64) v2L={res['core_v2l']:2d} NoF={res['core_nof']:3d} | "
        f"lat={res['lat_v2']:2d}/72 (E={res['lat_e']:2d}/36 M={res['lat_m']:2d}/36) | TOT={res['tot_200']:3d}/200 ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def sensor_and_latency_audit(frozen_arms, reg):
    """Audit bit-exact nominal preservation, sensor-only inputs, and per-tick CPU inference latency."""
    torch.set_num_threads(1)
    runner = make_imu_runner(EXP / "selection" / "audit_plant")
    offset = np.asarray(reg["offset_forward_left_m"])
    with np.load(NOMINAL, allow_pickle=False) as z:
        nom_u = z["motor_actions"]
    audit = {}
    sample_mid = reg["development_core"][64]  # A dev case to time active neural inference!

    for arm_name, cfg in frozen_arms.items():
        use_cam = cfg["use_camera"]
        sensors = OnboardSensors(runner, use_camera=use_cam)
        pol = NeonV4DeployPolicy(
            cfg["members"],
            gain=cfg["gain"],
            res_fade_start=cfg["res_fade_start"],
            res_fade_end=cfg["res_fade_end"],
            rxy_tail_floor=cfg["rxy_tail_floor"],
            rxy_fade_start=cfg["rxy_fade_start"],
            rxy_fade_end=cfg["rxy_fade_end"],
        )
        # 1. Bit-exact nominal check
        pol.reset()
        u_diffs = []
        def nom_ctrl(k, obs):
            u = pol.act(obs.body, obs.rgb if use_cam else None)
            u_diffs.append(float(np.max(np.abs(u - nom_u[k]))))
            return u
        tr_nom = episode(runner, offset, nom_ctrl, sensors=sensors, pulse=None, record=False)
        sc_nom = score_v2_from_trace(tr_nom)
        assert not pol.active, f"{arm_name} activated on nominal!"
        assert max(u_diffs) == 0.0, f"{arm_name} deviated from nominal u: {max(u_diffs)}"
        assert sc_nom["passed_v2"] and sc_nom["passed_v2_lane"] and sc_nom["passed_v1"]

        # 2. Active disturbance inference timing (CPU 1-thread) + zero-GT verification
        pol.reset()
        step_ms = []
        def dist_ctrl(k, obs):
            # Pass ONLY onboard body (5x53) and optional onboard 32x32 uint8 rgb!
            assert obs.body.shape == (5, 53)
            if use_cam:
                assert obs.rgb is not None and obs.rgb.shape == (32, 32, 3) and obs.rgb.dtype == np.uint8
            t_s = time.perf_counter()
            u = pol.act(obs.body, obs.rgb if use_cam else None)
            if pol.active:
                step_ms.append((time.perf_counter() - t_s) * 1000.0)
            return u
        tr_d = episode(runner, offset, dist_ctrl, sensors=sensors, pulse=pulse(sample_mid), record=False)
        sensors.close()

        audit[arm_name] = dict(
            use_camera=use_cam,
            n_members=len(cfg["members"]),
            nominal_never_activated=True,
            nominal_max_u_diff=0.0,
            nominal_joint_finish_s=sc_nom["joint_finish_s"],
            nominal_passed_all_referees=True,
            active_ticks_timed=len(step_ms),
            cpu_1thread_mean_ms=round(float(np.mean(step_ms)), 3),
            cpu_1thread_p95_ms=round(float(np.percentile(step_ms, 95)), 3),
            within_20ms_50hz_budget=bool(float(np.percentile(step_ms, 95)) < 20.0),
            onboard_inputs_only=["body_5x53", "local_clock"] + (["policy_camera_32x32_25hz"] if use_cam else []),
            simulator_gt_used_at_inference=False,
        )
        print(
            f"  AUDIT {arm_name:20s}: nom_u_diff=0.0, t={sc_nom['joint_finish_s']:.6f}s, "
            f"1-thread CPU={audit[arm_name]['cpu_1thread_mean_ms']:.2f}ms (p95={audit[arm_name]['cpu_1thread_p95_ms']:.2f}ms < 20ms: {audit[arm_name]['within_20ms_50hz_budget']})",
            flush=True,
        )
    return audit


def main():
    reg = read(EXP / "registration.json")
    dev_core = reg["development_core"]
    dev_lat = [c for c in reg["development_expand"] if c["subset"].startswith("lateral_")]
    regs = [None] + reg["late"]

    c1 = str(EXP / "v4-fit1-cam/student-02400.pt")
    c2 = str(EXP / "v4-fit2-cam/student-03000.pt")
    c3 = str(EXP / "v4-fit3-cam/student-03200.pt")
    c4 = str(EXP / "v4-fit4-cam/student-03000.pt")
    p1 = str(EXP / "v4-fit1-proprio/student-02500.pt")
    p2 = str(EXP / "v4-fit2-proprio/student-02500.pt")
    p3 = str(EXP / "v4-fit3-proprio/student-02800.pt")

    print("=== Final Dev-Only Tie-Break Candidates (ens3 with f4raw vs f4ema) ===", flush=True)
    cand_ens_raw = dict(
        use_camera=True,
        members=[(c2, True, 1.0), (c3, True, 1.0), (c4, False, 1.0)],
        gain=1.0, res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3, rxy_fade_start=506, rxy_fade_end=522,
    )
    cand_ens_ema = dict(
        use_camera=True,
        members=[(c2, True, 1.0), (c3, True, 1.0), (c4, True, 1.0)],
        gain=1.0, res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3, rxy_fade_start=506, rxy_fade_end=522,
    )
    r_ens_raw = eval_candidate("cam_ens3_f2_f3_f4raw_rxy3", cand_ens_raw, regs, dev_core, dev_lat)

    # Compare against already-measured dev scores:
    # - cam_ens3_f2_f3_f4ema_rxy3: reg=7/7, core=65/128 (E20/M45, v2L=37, NoF=104), lat=40/72 (E14/M26) -> TOT=105/200
    # - single_f4_raw_rxy3:        reg=7/7, core=69/128 (E25/M44, v2L=39, NoF=93),  lat=34/72 (E14/M20) -> TOT=103/200
    # - single_f2_ema_rxy3:        reg=7/7, core=73/128 (E29/M44, v2L=34, NoF=98),  lat=30/72 (E7/M23)  -> TOT=103/200
    # Pick best ensemble between f4raw and f4ema strictly by dev TOT_200 (tie-break: NoF + v2L + reg==7)!
    if r_ens_raw["reg_v2"] == 7 and r_ens_raw["tot_200"] > 105:
        best_ens_name, best_ens_cfg = "cam_ens3_f2_f3_f4raw_rxy3", cand_ens_raw
        best_ens_dev = r_ens_raw
    else:
        best_ens_name, best_ens_cfg = "cam_ens3_f2_f3_f4ema_rxy3", cand_ens_ema
        best_ens_dev = dict(
            name=best_ens_name, reg_v2=7, reg_v1=7, core_v2=65, core_e=20, core_m=45,
            core_v2l=37, core_v1=5, core_nof=104, lat_v2=40, lat_e=14, lat_m=26, tot_200=105,
        )

    # For single-network cam champion: f4_3000_raw_rxy3 (103/200: core=69, lat=34, v2L=39, E_lat=14 vs f2's E_lat=7 — far stronger multi-axis balance!)
    # Actually let's pick f4_3000_raw_rxy3 for balanced single-network robustness (103/200, core=69/128, lat=34/72, v2L=39)!
    best_single_cfg = dict(
        use_camera=True,
        members=[(c4, False, 1.0)],
        gain=1.0, res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3, rxy_fade_start=506, rxy_fade_end=522,
    )
    best_proprio_cfg = dict(
        use_camera=False,
        members=[(p1, True, 1.0), (p2, True, 1.0), (p3, True, 1.0)],
        gain=1.0, res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3, rxy_fade_start=506, rxy_fade_end=522,
    )

    frozen_arms = dict(
        neon_proprio_v4=best_proprio_cfg,
        neon_cam_v4_single=best_single_cfg,
        neon_cam_v4_ens=best_ens_cfg,
    )

    print("\n=== Pre-Holdout Onboard Sensor & Latency Audit ===", flush=True)
    audit = sensor_and_latency_audit(frozen_arms, reg)

    sel_dir = EXP / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    write_json(sel_dir / "sensor-audit.json", audit)

    # Collect SHA-256 hashes of every referenced checkpoint and code file
    ckpt_hashes = {}
    for arm_name, cfg in frozen_arms.items():
        for ckpt_p, _, _ in cfg["members"]:
            rel = str(Path(ckpt_p).relative_to(LAB))
            ckpt_hashes[rel] = sha256(Path(ckpt_p))

    code_files = [
        "experiments/dsps_multistep_tvlqr_dagger/src/referee_v2.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/register_v2.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/teacher_v2.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/student_v4.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/dagger_v2.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/probe_rxy_and_combos.py",
        "experiments/dsps_multistep_tvlqr_dagger/src/select_and_freeze_v2.py",
        "src/finish_referee.py",
    ]
    code_hashes = {f: sha256(LAB / f) for f in code_files}

    freeze = dict(
        experiment="neon-multistep-02",
        referee=POST_POLE3_REFEREE,
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        registration_sha256=sha256(EXP / "registration.json"),
        lqr_bank_v2_sha256=sha256(EXP / "teacher" / "lqr_bank_v2.npz"),
        base_old_weights_sha256=sha256(WEIGHTS),
        frozen_residual_sha256=sha256(FROZEN_RESIDUAL_CKPT),
        phase1_freeze_sha256=sha256(P1 / "freeze.json"),
        dev_selection_summary=dict(
            neon_proprio_v4=dict(name="prop_ens3_rf505_rxy3", reg_v2=7, core_v2=29, core_e=2, core_m=27, lat_v2=21, tot_200=50),
            neon_cam_v4_single=dict(name="cam_f4_3000_raw_rxy3", reg_v2=7, core_v2=69, core_e=25, core_m=44, core_v2l=39, lat_v2=34, tot_200=103),
            neon_cam_v4_ens=best_ens_dev,
            tiebreak_f4raw=r_ens_raw,
        ),
        frozen_arms={
            arm: dict(
                use_camera=cfg["use_camera"],
                members=[[str(Path(m[0]).relative_to(LAB)), m[1], m[2]] for m in cfg["members"]],
                gain=cfg["gain"],
                res_fade_start=cfg["res_fade_start"],
                res_fade_end=cfg["res_fade_end"],
                rxy_tail_floor=cfg["rxy_tail_floor"],
                rxy_fade_start=cfg["rxy_fade_start"],
                rxy_fade_end=cfg["rxy_fade_end"],
            )
            for arm, cfg in frozen_arms.items()
        },
        checkpoint_sha256=ckpt_hashes,
        code_sha256=code_hashes,
        sensor_audit_sha256=sha256(sel_dir / "sensor-audit.json"),
    )
    freeze_path = EXP / "freeze.json"
    write_json(freeze_path, freeze)
    print(f"\nLOCKED {freeze_path} (sha256={sha256(freeze_path)})!")
    print(f"  Selected cam ensemble: {best_ens_name} (dev TOT={best_ens_dev['tot_200']}/200)")
    print(f"  Selected cam single:   cam_f4_3000_raw_rxy3 (dev TOT=103/200)")
    print(f"  Selected proprio:      prop_ens3_rf505_rxy3 (dev TOT=50/200)")


if __name__ == "__main__":
    main()
