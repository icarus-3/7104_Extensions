"""Stage 2 Native NVIDIA EGL Online DAgger for 100%-Onboard Slalom -> Goal Shot -> 2.5s Balance Hold."""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mujoco

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Sensors, Pulse
from amp_bank import DEFAULT_DOF_POS
from teacher_model import TeacherActorCritic
from eval_official import make_generalized_cases, _yaw_from_quat_np
from course_constants import GATES_XY, BALL_RADIUS, ACTION_SCALE, DT_CTRL
from course_constants import GOAL_X, GOAL_HALF_WIDTH, POST_GOAL_HOLD_TICKS
from eval_shoot_official import ShootTeacherCPUController, score_slalom_shoot_trace, run_shoot_episode
from vision_student import body_history_to_proprio, C_DEFAULT
from vision_shoot_student import VisualInertialSlalomShootNet, DeployableVisionShootController


_W_RUNNER = None
_W_SENSORS = None
_W_TEACHER = None
_W_STUDENT = None
_W_OFFSET = None
_W_REG = None


def _worker_init(student_sd, sw_gl=False):
    global _W_SENSORS, _W_STUDENT
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1" if sw_gl else "0"
    os.environ["MUJOCO_GL"] = "egl"
    if sw_gl:
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"
        mesa_icd = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
        if Path(mesa_icd).is_file():
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = mesa_icd
    torch.set_num_threads(1)
    _W_SENSORS = Sensors(_W_RUNNER)
    if student_sd is not None:
        m = VisualInertialSlalomShootNet()
        m.load_state_dict(student_sd)
        m.eval()
        _W_STUDENT = DeployableVisionShootController(m, device="cpu")
    else:
        _W_STUDENT = None


def _collect_shoot_episode(job: dict) -> dict:
    rng = np.random.default_rng(job["seed"])
    mode = job["mode"]    # "gen", "official", "official_jit"
    beta = float(job["beta"])
    steps = int(job["steps"])

    runner, sensors, teacher, student = _W_RUNNER, _W_SENSORS, _W_TEACHER, _W_STUDENT
    runner.reset(_W_OFFSET)
    d = runner.env.d
    teacher.reset_state()

    pulse = None
    if mode == "gen":
        rx = float(rng.uniform(-3.45, -2.65))
        ry = float(rng.uniform(1.90, 3.05))
        yaw = float(rng.uniform(-math.pi, math.pi))
        for _ in range(50):
            r_b = float(rng.uniform(0.24, 0.80))
            ang_b = float(rng.uniform(-math.pi, math.pi))
            bx = float(np.clip(rx + r_b * math.cos(ang_b), -3.75, -2.28))
            by = float(np.clip(ry + r_b * math.sin(ang_b), 1.68, 3.22))
            if math.hypot(bx - rx, by - ry) >= 0.23 and math.hypot(bx - GATES_XY[0][0], by - GATES_XY[0][1]) >= 0.30:
                break
        d.qpos[0], d.qpos[1], d.qpos[2] = rx, ry, 0.425
        d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        d.qpos[7:29] = DEFAULT_DOF_POS + rng.normal(0.0, 0.02, size=22)
        d.qpos[29], d.qpos[30], d.qpos[31] = bx, by, BALL_RADIUS
        d.qpos[32:36] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.env.m, d)
        if rng.random() < 0.85:
            ptick = int(rng.integers(60, 560))
            pang = float(rng.uniform(-math.pi, math.pi))
            if rng.random() < 0.20 and ptick < 380:
                dv = float(rng.uniform(0.16, 0.44))
                pulse = Pulse(ptick, "ball", (dv * math.cos(pang), dv * math.sin(pang)))
            else:
                dv = float(rng.uniform(0.06, 0.30))
                pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))
    elif mode == "official":
        if rng.random() < 0.80:
            ptick = int(rng.integers(50, 540))
            pang = float(rng.uniform(-math.pi, math.pi))
            dv = float(rng.uniform(0.0004, 0.0025)) if rng.random() < 0.45 else float(rng.uniform(0.05, 0.24))
            pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))
    else:  # official_jit
        d.qpos[0] += float(rng.uniform(-0.28, 0.28))
        d.qpos[1] += float(rng.uniform(-0.28, 0.28))
        yaw0 = _yaw_from_quat_np(d.qpos[3:7]) + float(rng.uniform(-math.radians(60), math.radians(60)))
        d.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        d.qpos[29] = d.qpos[0] + float(rng.uniform(0.24, 0.48)) * math.cos(yaw0 + float(rng.uniform(-0.8, 0.8)))
        d.qpos[30] = d.qpos[1] + float(rng.uniform(0.24, 0.48)) * math.sin(yaw0 + float(rng.uniform(-0.8, 0.8)))
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.env.m, d)
        if rng.random() < 0.80:
            ptick = int(rng.integers(60, 500))
            pang = float(rng.uniform(-math.pi, math.pi))
            dv = float(rng.uniform(0.05, 0.26))
            pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))

    env = runner.env
    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    if student is not None:
        student.reset()

    use_teacher_ep = (student is None) or (rng.random() < beta)
    rgb_25hz, prop_l, t_act_l, task_l = [], [], [], []
    rel_yaw = 0.0
    prev_exec_act = np.clip((d.qpos[7:29] - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)

    qpos_l, phys_l = [d.qpos.copy()], []
    goal_tick = None
    for tick in range(steps):
        obs = sensors.observe(runner, tick)
        cam_fresh = (tick % 2 == 0)
        if cam_fresh:
            rgb_25hz.append(obs.rgb.copy())
        if tick > 0:
            rel_yaw += 0.02 * float(obs.body[-1, 49])

        prop_flat = body_history_to_proprio(obs.body)
        extra = np.array([math.cos(rel_yaw), math.sin(rel_yaw), 1.0 if cam_fresh else 0.0], dtype=np.float32)
        prop_in = np.concatenate([prop_flat, prev_exec_act, extra], axis=0)

        if tick > 0:
            teacher.prev_act = prev_exec_act.copy()
        t_act, task_obs = teacher.extract_task_and_act(runner, tick)

        if use_teacher_ep:
            exec_act = t_act
        else:
            motor_s = student(tick, obs)
            exec_act = np.clip((motor_s - C_DEFAULT).astype(np.float32), -4.0, 4.0)

        prop_l.append(prop_in)
        t_act_l.append(t_act)
        task_l.append(task_obs)

        motor_u = C_DEFAULT + exec_act.astype(np.float64)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = p_force
        st = runner.step(motor_u)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = 0.0

        prev_exec_act = exec_act
        qpos_l.append(d.qpos.copy())
        phys_l.append(st["physical"])
        if np.any(st["physical"][:, 8]):
            break
        if goal_tick is None and teacher.goal_scored:
            goal_tick = tick
        if goal_tick is not None and (tick - goal_tick) >= (POST_GOAL_HOLD_TICKS + 12):
            break

    trace = dict(qpos=np.asarray(qpos_l), motor_actions=np.zeros((len(prop_l), 22)), physical=np.concatenate(phys_l))
    g = score_slalom_shoot_trace(trace)
    return dict(
        rgb_25hz=np.asarray(rgb_25hz, dtype=np.uint8),
        prop=np.asarray(prop_l, dtype=np.float16),
        t_act=np.asarray(t_act_l, dtype=np.float16),
        task=np.asarray(task_l, dtype=np.float16),
        full_pass=bool(g["full_pass"]),
        goal_scored=bool(g["goal_scored"]),
        stand_ok=bool(g["stand_ok"]),
        mode=mode,
    )


def _eval_s_gen(case):
    return run_shoot_episode(_W_RUNNER, _W_STUDENT, case=case, sensors=_W_SENSORS)


def _eval_s_off(cond):
    return run_shoot_episode(_W_RUNNER, _W_STUDENT, official_cond=cond, sensors=_W_SENSORS)


def eval_student_shoot(sd_cpu: dict, workers: int = 16, gen_n: int = 48, gen_seed: int = 2026, full: bool = False, sw_gl: bool = False):
    t0 = time.perf_counter()
    reg = _W_REG
    def summarize(rows):
        g_t = [r["goal_time_s"] for r in rows if r["goal_time_s"] is not None and r["goal_scored"]]
        s_v = [r["shot_speed_mps"] for r in rows if r["shot_speed_mps"] is not None]
        return dict(
            n=len(rows),
            full_pass=sum(r["full_pass"] for r in rows),
            slalom_ok=sum(r["slalom_ok"] for r in rows),
            chains_p12_ok=sum(r["chains_p12_ok"] for r in rows),
            goal_scored=sum(r["goal_scored"] for r in rows),
            stand_ok=sum(r["stand_ok"] for r in rows),
            no_fall=sum(r["no_fall"] for r in rows),
            mean_goal_s=None if not g_t else round(float(np.mean(g_t)), 2),
            mean_shot_mps=None if not s_v else round(float(np.mean(s_v)), 2),
        )
    out = {}
    with mp.get_context("fork").Pool(workers, initializer=_worker_init, initargs=(sd_cpu, sw_gl)) as pool:
        out["gen_shoot"] = summarize(pool.map(_eval_s_gen, make_generalized_cases(gen_n, seed=gen_seed)))
        off_conds = [None, *reg["late"], *(reg["development_all"] if full else reg["development_all"][::4])]
        out["development"] = summarize(pool.map(_eval_s_off, off_conds))
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


def compute_loss(act_pred, aux_raw, t_act, t_task, mask):
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    w_j = torch.ones(22, device=act_pred.device)
    w_j[:14] = 1.4

    # Extra precision weight in Pole 1/2 arcs (2.2x) AND post-goal stand / shooting (1.8x)!
    act_pole_dist = torch.linalg.norm(t_task[..., 14:16], dim=-1) * 2.0
    in_p12 = ((t_task[..., 27] > 0.5) | (t_task[..., 28] > 0.5)) & (act_pole_dist < 1.15)
    in_shoot_or_hold = (t_task[..., 30] > 0.5) | (t_task[..., 37] > 0.5)
    w_t = torch.where(in_p12, 2.2, torch.where(in_shoot_or_hold, 1.5, 1.0)) * m

    act_err = F.smooth_l1_loss(act_pred, t_act, beta=0.12, reduction="none") * w_j[None, None, :]
    loss_act = (act_err.mean(dim=-1) * w_t).sum() / w_t.sum().clamp_min(1.0)

    if act_pred.shape[1] > 1:
        m2 = m[:, 1:] * m[:, :-1]
        loss_vel = (F.smooth_l1_loss(act_pred[:, 1:] - act_pred[:, :-1], t_act[:, 1:] - t_act[:, :-1], beta=0.1, reduction="none").mean(dim=-1) * m2).sum() / m2.sum().clamp_min(1.0)
    else:
        loss_vel = act_pred.new_tensor(0.0)

    # 38-dim auxiliary local geometry supervision:
    #   [0:27] slalom geom, [27:31] stage4 CE, [31:33] r_p3/acq BCE, [33:37] goal_r/goal_b geom, [37:38] goal_scored BCE!
    loss_c1 = (F.smooth_l1_loss(aux_raw[..., :27], t_task[..., :27], beta=0.15, reduction="none").mean(dim=-1) * m).sum() / denom
    loss_c2 = (F.smooth_l1_loss(aux_raw[..., 33:37], t_task[..., 33:37], beta=0.15, reduction="none").mean(dim=-1) * m).sum() / denom
    st_tgt = t_task[..., 27:31].argmax(dim=-1)
    loss_st = (F.cross_entropy(aux_raw[..., 27:31].reshape(-1, 4), st_tgt.reshape(-1), reduction="none").reshape_as(m) * m).sum() / denom
    loss_b1 = (F.binary_cross_entropy_with_logits(aux_raw[..., 31:33], t_task[..., 31:33].clamp(0, 1), reduction="none").mean(dim=-1) * m).sum() / denom
    loss_bg = (F.binary_cross_entropy_with_logits(aux_raw[..., 37:38], t_task[..., 37:38].clamp(0, 1), reduction="none").mean(dim=-1) * m).sum() / denom

    loss_aux = loss_c1 + 1.2 * loss_c2 + 0.35 * loss_st + 0.25 * loss_b1 + 0.60 * loss_bg
    return loss_act + 0.25 * loss_vel + 0.50 * loss_aux, float(loss_act.item()), float(loss_aux.item())


def train_epoch(model, ema, opt, episodes, batch_size, device):
    model.train()
    order = np.random.permutation(len(episodes))
    tl, ta, tx, nb = 0.0, 0.0, 0.0, 0
    for s in range(0, len(episodes), batch_size):
        b_eps = [episodes[i] for i in order[s:s + batch_size]]
        B = len(b_eps)
        T_max = max(len(e["prop"]) for e in b_eps)
        Tc_max = (T_max + 1) // 2

        rgb_b = np.zeros((B, Tc_max, 32, 32, 3), dtype=np.uint8)
        prop_b = np.zeros((B, T_max, 275), dtype=np.float32)
        act_b = np.zeros((B, T_max, 22), dtype=np.float32)
        task_b = np.zeros((B, T_max, 38), dtype=np.float32)
        mask_b = np.zeros((B, T_max), dtype=np.bool_)
        for bi, e in enumerate(b_eps):
            T, Tc = len(e["prop"]), len(e["rgb_25hz"])
            rgb_b[bi, :Tc] = e["rgb_25hz"]
            prop_b[bi, :T] = e["prop"]
            act_b[bi, :T] = e["t_act"]
            task_b[bi, :T] = e["task"]
            mask_b[bi, :T] = True

        rgb_t = torch.from_numpy(rgb_b).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        gain = 1.0 + (torch.rand((B, 1, 3, 1, 1), device=device) * 2.0 - 1.0) * 0.07
        bias = (torch.rand((B, 1, 3, 1, 1), device=device) * 2.0 - 1.0) * 0.04
        rgb_t = (rgb_t * gain + bias + torch.randn_like(rgb_t) * (2.0 / 255.0)).clamp(0.0, 1.0)

        prop_t = torch.from_numpy(prop_b).to(device, non_blocking=True)
        act_t = torch.from_numpy(act_b).to(device, non_blocking=True)
        task_t = torch.from_numpy(task_b).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_b).to(device, non_blocking=True)
        cam_idx = (torch.arange(T_max, device=device) // 2).clamp(max=Tc_max - 1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ap, ax, _ = model.forward_sequence(rgb_t, prop_t, cam_idx)
            loss, la, lx = compute_loss(ap.float(), ax.float(), act_t, task_t, mask_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 0.025)
        tl += float(loss.item()); ta += la; tx += lx; nb += 1
    return tl / max(1, nb), ta / max(1, nb), tx / max(1, nb)


def main():
    global _W_RUNNER, _W_TEACHER, _W_OFFSET, _W_REG
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_rl_amp_teacher_final.pt"))
    ap.add_argument("--polish", action="store_true", help="Use with --warm-start PATH to a shoot student")
    ap.add_argument("--software-gl", action="store_true")
    ap.add_argument("--warm-start", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom/checkpoints/student_vision_gold.pt"))
    ap.add_argument("--out-dir", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/vision_student_run1"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--eps-r0", type=int, default=900)
    ap.add_argument("--eps-dagger", type=int, default=500)
    ap.add_argument("--epochs-r0", type=int, default=18)
    ap.add_argument("--epochs-dagger", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    t_ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    tm = TeacherActorCritic(t_ck["actor_dim"], t_ck["critic_dim"], t_ck["act_dim"])
    tm.load_state_dict(t_ck["model"]); tm.eval()
    _W_TEACHER = ShootTeacherCPUController(tm)
    _W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    _W_OFFSET = tuple(protocol()["offset_forward_left_m"])
    _W_REG = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    student = VisualInertialSlalomShootNet().to(device)
    if args.warm_start:
        student.warm_start_from_phase3(args.warm_start, device)
    ema = copy.deepcopy(student).eval()
    opt = torch.optim.AdamW(student.parameters(), lr=3.5e-4, weight_decay=1e-4)

    dataset = []
    is_polish = args.polish
    betas = [0.25, 0.0, 0.0, 0.0] if is_polish else [1.0, 0.20, 0.05, 0.0, 0.0]
    round_lrs = [1.2e-4, 8.0e-5, 5.0e-5, 3.5e-5] if is_polish else [3.5e-4, 2.4e-4, 1.6e-4, 1.0e-4, 6.5e-5]
    best_score = -1.0
    ctx = mp.get_context("fork")

    for r in range(args.rounds):
        t0 = time.perf_counter()
        n_eps = args.eps_r0 if r == 0 else args.eps_dagger
        beta = betas[min(r, len(betas) - 1)]
        sd_cpu = None if (r == 0 and not is_polish) else {k: v.detach().cpu() for k, v in ema.state_dict().items()}
        jobs = []
        for i in range(n_eps):
            u = (i % 20) / 20.0
            mode = "gen" if u < 0.50 else ("official" if u < 0.85 else "official_jit")
            jobs.append(dict(seed=args.seed * 10000 + r * 1000 + i, mode=mode, beta=beta, steps=1100))

        print(f"\n=== Shoot DAgger R{r}/{args.rounds-1}: collecting {n_eps} EGL eps (beta={beta:.2f}) ===", flush=True)
        with ctx.Pool(args.workers, initializer=_worker_init, initargs=(sd_cpu, args.software_gl)) as pool:
            eps = pool.map(_collect_shoot_episode, jobs)
        dt = time.perf_counter() - t0
        fp = np.mean([e["full_pass"] for e in eps])
        gs = np.mean([e["goal_scored"] for e in eps])
        ml = np.mean([len(e["prop"]) for e in eps])
        kept = [e for e in eps if e["full_pass"] or e["goal_scored"]] if (r == 0 and not is_polish) else eps
        dataset.extend(kept)
        if len(dataset) > 3000:
            dataset = dataset[-3000:]
        print(f"  Collected {len(eps)} eps in {dt:.1f}s ({len(eps)/dt:.1f} eps/s) | full_pass={fp*100:.1f}% goal={gs*100:.1f}% mean_len={ml:.0f} | buf={len(dataset)}", flush=True)

        n_ep = args.epochs_r0 if r == 0 else args.epochs_dagger
        r_lr = round_lrs[min(r, len(round_lrs) - 1)]
        for pg in opt.param_groups:
            pg["lr"] = r_lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=max(2.5e-5, r_lr * 0.2))
        for ep in range(n_ep):
            te = time.perf_counter()
            loss, la, lx = train_epoch(student, ema, opt, dataset, args.batch_size, device)
            if r == 0 and ep == 4 and not is_polish:
                ema.load_state_dict(student.state_dict())
            sched.step()
            if ep == 0 or (ep + 1) % 3 == 0 or ep == n_ep - 1:
                print(f"  [R{r} ep {ep+1:2d}/{n_ep}] loss={loss:.4f} (act={la:.4f}, aux={lx:.4f}) lr={opt.param_groups[0]['lr']:.1e} ({time.perf_counter()-te:.1f}s)", flush=True)

        ema_cpu = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
        ck = dict(round=r, model=ema_cpu, raw_model={k: v.detach().cpu() for k, v in student.state_dict().items()}, teacher_ckpt=args.teacher_ckpt)
        torch.save(ck, out_dir / f"student_shoot_r{r}.pt")
        torch.save(ck, out_dir / "latest.pt")

        ev = eval_student_shoot(ema_cpu, workers=args.workers, gen_n=48, full=(r == args.rounds - 1), sw_gl=args.software_gl)
        g, o = ev["gen_shoot"], ev["development"]
        print(
            f"  <<< VISION SHOOT EVAL R{r} ({ev['elapsed_s']}s): "
            f"GEN_FULL={g['full_pass']}/{g['n']} (slalom={g['slalom_ok']}, goal={g['goal_scored']}, stand={g['stand_ok']}, NoF={g['no_fall']}, t={g['mean_goal_s']}s, v={g['mean_shot_mps']}m/s) | "
            f"DEV_FULL={o['full_pass']}/{o['n']} (p12ch={o['chains_p12_ok']}, goal={o['goal_scored']}, stand={o['stand_ok']}, NoF={o['no_fall']})",
            flush=True,
        )
        sc = g["full_pass"] / max(1, g["n"]) + o["full_pass"] / max(1, o["n"])
        if sc > best_score:
            best_score = sc
            torch.save(ck, out_dir / "best.pt")
        with (out_dir / "dagger_log.jsonl").open("a") as f:
            f.write(json.dumps(dict(round=r, eval=ev)) + "\n")


if __name__ == "__main__":
    main()
