"""Stage 1 Warm-Started Asymmetric PPO + AMP Trainer for Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
]

from slalom_shoot_env import Q1SlalomShootWarpEnv
from teacher_model import TeacherActorCritic, AMPDiscriminator
from train_teacher_rl import AMPReplayBuffer, compute_gae


def warm_start_from_slalom_gold(model: TeacherActorCritic, disc: AMPDiscriminator, gold_path: str | Path, device):
    """Zero-shock weight transfer from 305/329-dim Slalom Gold v2 into 310/334-dim Slalom-Shoot!"""
    ck = torch.load(gold_path, map_location=device, weights_only=False)
    old_sd = ck["model"]
    new_sd = model.state_dict()
    old_a, old_c = int(ck["actor_dim"]), int(ck["critic_dim"])  # 305, 329
    new_a, new_c = new_sd["actor_norm.mean"].shape[0], new_sd["critic_norm.mean"].shape[0]  # 310, 334
    extra_c = old_c - old_a  # 24

    with torch.no_grad():
        for k, v in old_sd.items():
            if k not in new_sd:
                continue
            if new_sd[k].shape == v.shape:
                new_sd[k].copy_(v)
            elif k in ("actor_norm.mean", "actor_norm.var"):
                new_sd[k][:old_a].copy_(v)
            elif k in ("critic_norm.mean", "critic_norm.var"):
                new_sd[k][:old_a].copy_(v[:old_a])
                new_sd[k][new_a:new_a + extra_c].copy_(v[old_a:old_c])
            elif k == "actor.0.weight":
                new_sd[k].zero_()
                new_sd[k][:, :old_a].copy_(v)
            elif k in ("critic_task.0.weight", "critic_amp.0.weight"):
                new_sd[k].zero_()
                new_sd[k][:, :old_a].copy_(v[:, :old_a])
                new_sd[k][:, new_a:new_a + extra_c].copy_(v[:, old_a:old_c])
        # Slightly open up exploration std (0.17 -> 0.25) so policy discovers athletic shooting & braking fast!
        new_sd["logstd"].fill_(-1.38)
    model.load_state_dict(new_sd)
    if "disc" in ck:
        disc.load_state_dict(ck["disc"])
    print(f"[WarmStart] Transferred {old_a}/{old_c} -> {new_a}/{new_c} cleanly from {gold_path}!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-start", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom/checkpoints/teacher_stage1_gold_v2.pt"))
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/teacher_run1"))
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--max-iters", type=int, default=900)
    ap.add_argument("--eval-workers", type=int, default=16)
    ap.add_argument("--eval-interval", type=int, default=200)
    ap.add_argument("--save-interval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env = Q1SlalomShootWarpEnv(REPO, num_envs=args.num_envs, device="cuda:0", enable_dr=True, seed=args.seed)
    N, H = env.num_envs, args.horizon
    amp_trans_dim = env.AMP_DIM * 2

    model = TeacherActorCritic(env.ACTOR_OBS_DIM, env.CRITIC_OBS_DIM, env.ACTION_DIM, init_logstd=-1.35).to(device)
    disc = AMPDiscriminator(amp_trans_dim).to(device)

    lr = 2.0e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.999))
    amp_replay = AMPReplayBuffer(capacity=200_000, dim=amp_trans_dim, device=device)

    start_iter = 0
    best_score = -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        opt.load_state_dict(ck["opt"])
        disc_opt.load_state_dict(ck["disc_opt"])
        start_iter = int(ck["iter"]) + 1
        env.difficulty = float(ck.get("difficulty", 1.0))
        env.refresh_physics_dr()
        print(f"[Resume] {args.resume} iter={start_iter} diff={env.difficulty:.2f}", flush=True)
    elif args.warm_start:
        warm_start_from_slalom_gold(model, disc, args.warm_start, device)
        env.difficulty = 0.50
        env.refresh_physics_dr()

    b_aobs = torch.empty((H, N, env.ACTOR_OBS_DIM), device=device)
    b_cobs = torch.empty((H, N, env.CRITIC_OBS_DIM), device=device)
    b_act = torch.empty((H, N, env.ACTION_DIM), device=device)
    b_logp = torch.empty((H, N), device=device)
    b_mu = torch.empty((H, N, env.ACTION_DIM), device=device)
    b_std = torch.empty((H, N, env.ACTION_DIM), device=device)
    b_rew_t = torch.empty((H, N), device=device)
    b_rew_a = torch.empty((H, N), device=device)
    b_val_t = torch.empty((H, N), device=device)
    b_val_a = torch.empty((H, N), device=device)
    b_done = torch.empty((H, N), dtype=torch.bool, device=device)
    b_tout = torch.empty((H, N), dtype=torch.bool, device=device)
    b_amp = torch.empty((H, N, amp_trans_dim), device=device)

    a_obs, c_obs = env.get_observations()
    t_start = time.perf_counter()
    log_path = out_dir / "train_log.jsonl"

    gamma_t, gamma_a, lam = 0.993, 0.985, 0.95
    clip_eps, desired_kl = 0.2, 0.012
    epochs, num_mb = 4, 8
    mb_size = (H * N) // num_mb

    for it in range(start_iter, args.max_iters):
        t_it = time.perf_counter()
        model.eval()
        disc.eval()
        with torch.no_grad():
            for t in range(H):
                model.actor_norm.update(a_obs)
                model.critic_norm.update(c_obs)
                dist = model.act(a_obs)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                vt, va = model.values(c_obs)

                b_aobs[t] = a_obs
                b_cobs[t] = c_obs
                b_act[t] = act
                b_logp[t] = logp
                b_mu[t] = dist.mean
                b_std[t] = dist.stddev
                b_val_t[t] = vt
                b_val_a[t] = va

                a_obs, c_obs, rew_t, done, info = env.step(act)
                amp_tr = info["amp_transition"]
                b_rew_t[t] = rew_t
                b_done[t] = done
                b_tout[t] = info["time_outs"]
                b_amp[t] = amp_tr
                b_rew_a[t] = disc.predict_reward(amp_tr)
            next_vt, next_va = model.values(c_obs)

        adv_t, ret_t = compute_gae(b_rew_t, b_val_t, next_vt, b_done, b_tout, gamma=gamma_t, lam=lam)
        adv_a, ret_a = compute_gae(b_rew_a, b_val_a, next_va, b_done, b_tout, gamma=gamma_a, lam=lam)
        adv = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8) + 0.20 * (adv_a - adv_a.mean()) / (adv_a.std() + 1e-8)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_aobs = b_aobs.reshape(-1, env.ACTOR_OBS_DIM)
        f_cobs = b_cobs.reshape(-1, env.CRITIC_OBS_DIM)
        f_act = b_act.reshape(-1, env.ACTION_DIM)
        f_logp = b_logp.reshape(-1)
        f_mu = b_mu.reshape(-1, env.ACTION_DIM)
        f_std = b_std.reshape(-1, env.ACTION_DIM)
        f_adv = adv.reshape(-1)
        f_ret_t, f_ret_a = ret_t.reshape(-1), ret_a.reshape(-1)
        f_vt, f_va = b_val_t.reshape(-1), b_val_a.reshape(-1)

        # AMP Discriminator update
        flat_amp = b_amp.reshape(-1, amp_trans_dim)
        sub_idx = torch.randint(0, flat_amp.shape[0], (min(32768, flat_amp.shape[0]),), device=device)
        amp_replay.add(flat_amp[sub_idx])
        disc.train()
        for _ in range(4):
            pol_s = amp_replay.sample(4096)
            exp_s = env.amp_bank.sample_amp(4096)
            disc.norm.update(exp_s); disc.norm.update(pol_s)
            exp_s.requires_grad_(True)
            d_exp, d_pol = disc(exp_s), disc(pol_s)
            grad = torch.autograd.grad(outputs=d_exp.sum(), inputs=exp_s, create_graph=True, retain_graph=True)[0]
            d_loss = 0.5 * ((d_exp - 1.0)**2).mean() + 0.5 * ((d_pol + 1.0)**2).mean() + 5.0 * grad.pow(2).sum(dim=-1).mean()
            disc_opt.zero_grad(); d_loss.backward(); nn.utils.clip_grad_norm_(disc.parameters(), 1.0); disc_opt.step()

        # PPO update
        model.train()
        mean_kl, n_up = 0.0, 0
        total_n = H * N
        for _ in range(epochs):
            perm = torch.randperm(total_n, device=device)
            for mb in range(num_mb):
                idx = perm[mb * mb_size:(mb + 1) * mb_size]
                dist = model.act(f_aobs[idx])
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                with torch.no_grad():
                    kl = (torch.log(dist.stddev / f_std[idx]) + (f_std[idx].pow(2) + (f_mu[idx] - dist.mean).pow(2)) / (2.0 * dist.stddev.pow(2)) - 0.5).sum(dim=-1).mean().item()
                    mean_kl += kl
                ratio = torch.exp((new_logp - f_logp[idx]).clamp(-10.0, 10.0))
                pi_loss = -torch.min(ratio * f_adv[idx], ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * f_adv[idx]).mean()
                b_loss = ((dist.mean.abs() - 3.2).clamp_min(0.0) ** 2).mean()
                vt, va = model.values(f_cobs[idx])
                vl_t = 0.5 * torch.max((vt - f_ret_t[idx])**2, (f_vt[idx] + (vt - f_vt[idx]).clamp(-clip_eps, clip_eps) - f_ret_t[idx])**2).mean()
                vl_a = 0.5 * torch.max((va - f_ret_a[idx])**2, (f_va[idx] + (va - f_va[idx]).clamp(-clip_eps, clip_eps) - f_ret_a[idx])**2).mean()
                loss = pi_loss + vl_t + 0.5 * vl_a - 0.0025 * ent + b_loss
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                n_up += 1
        mean_kl /= n_up

        if mean_kl > desired_kl * 2.0:
            lr = max(1e-4, lr / 1.3)
        elif mean_kl < desired_kl * 0.5:
            lr = min(8e-4, lr * 1.15)
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Smooth curriculum 0.50 -> 1.00 over first 250 iters
        if it % 20 == 0:
            target_d = min(1.0, 0.50 + 0.50 * (it / 260.0))
            if env.ep_fall_ema < 0.25 and target_d > env.difficulty:
                env.difficulty = target_d
        if it % 150 == 0:
            env.refresh_physics_dr()

        dt_it = time.perf_counter() - t_it
        fps = (H * N) / dt_it
        if it % 20 == 0 or it == args.max_iters - 1:
            el = (time.perf_counter() - t_start) / 60.0
            std_m = float(torch.exp(model.logstd.clamp(-2.3, 0.3)).mean().item())
            print(
                f"it={it:4d}/{args.max_iters} | {fps:8,.0f} stp/s ({dt_it:.2f}s) | diff={env.difficulty:.2f} | "
                f"goal={env.ep_goal_ema*100:5.1f}% stand={env.ep_stand_succ_ema*100:5.1f}% | "
                f"fcGoal={env.fc_goal_ema*100:4.1f}% fcStand={env.fc_stand_ema*100:4.1f}% | "
                f"fall={env.ep_fall_ema*100:4.1f}% pole={env.ep_pole_ema*100:4.1f}% len={env.ep_len_ema:5.1f} | "
                f"rt={float(b_rew_t.mean().item()):+.3f} kl={mean_kl:.4f} std={std_m:.3f} lr={lr:.1e} [{el:.1f}m]",
                flush=True,
            )
            with log_path.open("a") as f:
                f.write(json.dumps(dict(
                    iter=it, diff=round(env.difficulty, 2), goal=round(env.ep_goal_ema, 4),
                    stand=round(env.ep_stand_succ_ema, 4), fc_goal=round(env.fc_goal_ema, 4),
                    fc_stand=round(env.fc_stand_ema, 4), fall=round(env.ep_fall_ema, 4),
                    len=round(env.ep_len_ema, 1), rt=round(float(b_rew_t.mean().item()), 4),
                )) + "\n")

        if (it > 0 and it % args.save_interval == 0) or it == args.max_iters - 1:
            ck = dict(
                iter=it, difficulty=env.difficulty,
                actor_dim=env.ACTOR_OBS_DIM, critic_dim=env.CRITIC_OBS_DIM, act_dim=env.ACTION_DIM,
                model=model.state_dict(), disc=disc.state_dict(), opt=opt.state_dict(), disc_opt=disc_opt.state_dict(),
            )
            ck_p = out_dir / f"ckpt_{it:05d}.pt"
            torch.save(ck, ck_p)
            torch.save(ck, out_dir / "latest.pt")
            if env.fc_stand_ema > best_score and env.difficulty >= 0.9:
                best_score = env.fc_stand_ema
                torch.save(ck, out_dir / "best.pt")

            if it % args.eval_interval == 0 or it == args.max_iters - 1:
                print(f"  >>> Development CPU MuJoCo 3.17.0 eval on {ck_p.name} ...", flush=True)
                res = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("eval_shoot_official.py")), str(ck_p.resolve()), "--development", "--workers", str(args.eval_workers), "--gen-n", "48"],
                    cwd=str(REPO), capture_output=True, text=True,
                )
                if res.returncode == 0:
                    txt = res.stdout
                    ev = json.loads(txt[txt.find("{"):])
                    gs, os_r = ev["gen_shoot"], ev["development"]
                    print(
                        f"  <<< CPU EVAL (iter {it}, {ev['elapsed_s']}s): "
                        f"GEN_FULL={gs['full_pass']}/{gs['n']} (slalom={gs['slalom_ok']}, goal={gs['goal_scored']}, stand={gs['stand_ok']}, NoF={gs['no_fall']}, t={gs['mean_goal_s']}s, v={gs['mean_shot_mps']}m/s) | "
                        f"DEV_FULL={os_r['full_pass']}/{os_r['n']} (p12ch={os_r['chains_p12_ok']}, goal={os_r['goal_scored']}, stand={os_r['stand_ok']}, NoF={os_r['no_fall']})",
                        flush=True,
                    )
                    with (out_dir / "eval_log.jsonl").open("a") as f:
                        f.write(json.dumps(dict(iter=it, eval=ev)) + "\n")
                else:
                    raise RuntimeError(f"CPU evaluation failed: {res.stderr[-1600:]}")


if __name__ == "__main__":
    main()
