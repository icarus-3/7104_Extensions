"""Stage 1 GPU-Parallel Asymmetric PPO + AMP Trainer for Generalized Q1 Dribble-Slalom."""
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
sys.path.insert(0, str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"))

from slalom_env import Q1SlalomWarpEnv
from teacher_model import TeacherActorCritic, AMPDiscriminator


class AMPReplayBuffer:
    def __init__(self, capacity: int, dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.buf = torch.empty((self.capacity, dim), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor):
        n = x.shape[0]
        if n >= self.capacity:
            self.buf.copy_(x[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.buf[self.ptr:end].copy_(x)
        else:
            k = self.capacity - self.ptr
            self.buf[self.ptr:].copy_(x[:k])
            self.buf[:n - k].copy_(x[k:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        idx = torch.randint(0, self.size, (batch_size,), device=self.buf.device)
        return self.buf[idx]


def compute_gae(rewards, values, next_value, dones, time_outs, gamma=0.992, lam=0.95):
    T, N = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        next_v = next_value if t == T - 1 else values[t + 1]
        non_term = ((~dones[t]).float() + time_outs[t].float()).clamp(0.0, 1.0)
        delta = rewards[t] + gamma * next_v * non_term - values[t]
        last_gae = delta + gamma * lam * (~dones[t]).float() * last_gae
        adv[t] = last_gae
    return adv, adv + values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom/teacher_run1"))
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--max-iters", type=int, default=2000)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-interval", type=int, default=400)
    ap.add_argument("--save-interval", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env = Q1SlalomWarpEnv(REPO, num_envs=args.num_envs, device="cuda:0", enable_dr=True, seed=args.seed)
    N = env.num_envs
    H = args.horizon
    amp_trans_dim = env.AMP_DIM * 2

    model = TeacherActorCritic(env.ACTOR_OBS_DIM, env.CRITIC_OBS_DIM, env.ACTION_DIM, init_logstd=-0.7).to(device)
    disc = AMPDiscriminator(amp_trans_dim).to(device)

    lr = 8e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.999))
    amp_replay = AMPReplayBuffer(capacity=200_000, dim=amp_trans_dim, device=device)

    start_iter = 0
    best_score = -1e9
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        opt.load_state_dict(ck["opt"])
        disc_opt.load_state_dict(ck["disc_opt"])
        lr = 2.5e-4
        for pg in opt.param_groups:
            pg["lr"] = lr
        start_iter = int(ck["iter"]) + 1
        env.difficulty = float(ck.get("difficulty", 0.0))
        env.refresh_physics_dr()
        print(f"[Resume] Loaded {args.resume} at iter={start_iter} diff={env.difficulty:.3f}", flush=True)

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

    gamma_t, gamma_a, lam = 0.992, 0.985, 0.95
    clip_eps = 0.2
    desired_kl = 0.012
    epochs = 4
    num_mb = 8
    mb_size = (H * N) // num_mb
    ent_coef = 0.003
    bound_coef = 1.0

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

        adv_t_n = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        adv_a_n = (adv_a - adv_a.mean()) / (adv_a.std() + 1e-8)
        amp_w = 0.35 if it < 600 else 0.22
        adv = adv_t_n + amp_w * adv_a_n
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_aobs = b_aobs.reshape(-1, env.ACTOR_OBS_DIM)
        f_cobs = b_cobs.reshape(-1, env.CRITIC_OBS_DIM)
        f_act = b_act.reshape(-1, env.ACTION_DIM)
        f_logp = b_logp.reshape(-1)
        f_mu = b_mu.reshape(-1, env.ACTION_DIM)
        f_std = b_std.reshape(-1, env.ACTION_DIM)
        f_adv = adv.reshape(-1)
        f_ret_t = ret_t.reshape(-1)
        f_ret_a = ret_a.reshape(-1)
        f_vt = b_val_t.reshape(-1)
        f_va = b_val_a.reshape(-1)

        # Update AMP Discriminator
        flat_amp = b_amp.reshape(-1, amp_trans_dim)
        sub_idx = torch.randint(0, flat_amp.shape[0], (min(32768, flat_amp.shape[0]),), device=device)
        amp_replay.add(flat_amp[sub_idx])
        disc.train()
        disc_loss_val, expert_acc, policy_acc = 0.0, 0.0, 0.0
        for _ in range(4):
            pol_s = amp_replay.sample(4096)
            exp_s = env.amp_bank.sample_amp(4096)
            disc.norm.update(exp_s)
            disc.norm.update(pol_s)
            exp_s.requires_grad_(True)
            d_exp = disc(exp_s)
            d_pol = disc(pol_s)
            loss_exp = 0.5 * ((d_exp - 1.0) ** 2).mean()
            loss_pol = 0.5 * ((d_pol + 1.0) ** 2).mean()
            grad = torch.autograd.grad(outputs=d_exp.sum(), inputs=exp_s, create_graph=True, retain_graph=True)[0]
            gp = 5.0 * (grad.pow(2).sum(dim=-1)).mean()
            d_loss = loss_exp + loss_pol + gp
            disc_opt.zero_grad()
            d_loss.backward()
            nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            disc_opt.step()
            disc_loss_val += float(d_loss.item())
            expert_acc += float((d_exp > 0.0).float().mean().item())
            policy_acc += float((d_pol < 0.0).float().mean().item())
        disc_loss_val /= 4.0
        expert_acc /= 4.0
        policy_acc /= 4.0

        # PPO Mini-Batch Updates
        model.train()
        mean_kl, n_updates = 0.0, 0
        total_n = H * N
        for _ in range(epochs):
            perm = torch.randperm(total_n, device=device)
            for mb in range(num_mb):
                idx = perm[mb * mb_size:(mb + 1) * mb_size]
                dist = model.act(f_aobs[idx])
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                with torch.no_grad():
                    kl = (
                        torch.log(dist.stddev / f_std[idx])
                        + (f_std[idx].pow(2) + (f_mu[idx] - dist.mean).pow(2)) / (2.0 * dist.stddev.pow(2))
                        - 0.5
                    ).sum(dim=-1).mean().item()
                    mean_kl += kl

                ratio = torch.exp((new_logp - f_logp[idx]).clamp(-10.0, 10.0))
                surr1 = ratio * f_adv[idx]
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * f_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()

                over = (dist.mean.abs() - 3.2).clamp_min(0.0)
                b_loss = bound_coef * (over ** 2).mean()

                vt, va = model.values(f_cobs[idx])
                vt_clip = f_vt[idx] + (vt - f_vt[idx]).clamp(-clip_eps, clip_eps)
                va_clip = f_va[idx] + (va - f_va[idx]).clamp(-clip_eps, clip_eps)
                vl_t = 0.5 * torch.max((vt - f_ret_t[idx])**2, (vt_clip - f_ret_t[idx])**2).mean()
                vl_a = 0.5 * torch.max((va - f_ret_a[idx])**2, (va_clip - f_ret_a[idx])**2).mean()
                v_loss = vl_t + 0.5 * vl_a

                loss = pi_loss + v_loss - ent_coef * ent + b_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                n_updates += 1

        mean_kl /= n_updates
        if mean_kl > desired_kl * 2.0:
            lr = max(1e-4, lr / 1.3)
        elif mean_kl < desired_kl * 0.5:
            lr = min(1.5e-3, lr * 1.2)
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Automatic Curriculum (0.0 -> 1.0)
        old_diff = env.difficulty
        if it >= 80 and it % 20 == 0:
            if env.fc_succ_ema >= 0.12 or env.fc_p1_ema >= 0.30 or env.ep_success_ema >= 0.25:
                env.difficulty = min(1.0, env.difficulty + 0.04)
            elif env.ep_fall_ema > 0.65 and env.difficulty > 0.05:
                env.difficulty = max(0.0, env.difficulty - 0.02)
            if it >= 250 and env.ep_fall_ema < 0.30:
                floor_diff = min(1.0, (it - 200) / 700.0)
                env.difficulty = max(env.difficulty, floor_diff)
        if it % 200 == 0 or (abs(env.difficulty - old_diff) >= 0.09):
            env.refresh_physics_dr()

        dt_it = time.perf_counter() - t_it
        fps = (H * N) / dt_it
        mean_rew_t = float(b_rew_t.mean().item())
        mean_rew_a = float(b_rew_a.mean().item())
        std_mean = float(torch.exp(model.logstd.clamp(-3.0, 0.5)).mean().item())

        if it % 20 == 0 or it == args.max_iters - 1:
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            print(
                f"it={it:4d}/{args.max_iters} | {fps:8,.0f} stp/s ({dt_it:.2f}s) | diff={env.difficulty:.2f} | "
                f"succ={env.ep_success_ema*100:5.1f}% fcS={env.fc_succ_ema*100:4.1f}% fcP1={env.fc_p1_ema*100:4.1f}% p3={env.ep_p3_ema*100:4.1f}% "
                f"fall={env.ep_fall_ema*100:4.1f}% pole={env.ep_pole_hit_ema*100:4.1f}% len={env.ep_len_ema:5.1f} | "
                f"rt={mean_rew_t:+.3f} ra={mean_rew_a:.3f} kl={mean_kl:.4f} std={std_mean:.3f} lr={lr:.1e} [{elapsed_m:.1f}m]",
                flush=True,
            )
            with log_path.open("a") as f:
                f.write(json.dumps(dict(
                    iter=it, fps=round(fps, 1), diff=round(env.difficulty, 3),
                    succ=round(env.ep_success_ema, 4), p1=round(env.ep_p1_ema, 4),
                    p2=round(env.ep_p2_ema, 4), p3=round(env.ep_p3_ema, 4),
                    fall=round(env.ep_fall_ema, 4), pole=round(env.ep_pole_hit_ema, 4),
                    ep_len=round(env.ep_len_ema, 1), rt=round(mean_rew_t, 4),
                    ra=round(mean_rew_a, 4), kl=round(mean_kl, 5), std=round(std_mean, 4),
                    lr=lr, disc_loss=round(disc_loss_val, 4),
                    exp_acc=round(expert_acc, 3), pol_acc=round(policy_acc, 3),
                    elapsed_min=round(elapsed_m, 2),
                )) + "\n")

        if (it > 0 and it % args.save_interval == 0) or it == args.max_iters - 1:
            ck = dict(
                iter=it,
                difficulty=env.difficulty,
                actor_dim=env.ACTOR_OBS_DIM,
                critic_dim=env.CRITIC_OBS_DIM,
                act_dim=env.ACTION_DIM,
                model=model.state_dict(),
                disc=disc.state_dict(),
                opt=opt.state_dict(),
                disc_opt=disc_opt.state_dict(),
                metrics=dict(succ=env.ep_success_ema, p1=env.ep_p1_ema, p2=env.ep_p2_ema, p3=env.ep_p3_ema, fall=env.ep_fall_ema),
            )
            ck_path = out_dir / f"ckpt_{it:05d}.pt"
            torch.save(ck, ck_path)
            torch.save(ck, out_dir / "latest.pt")
            score = env.ep_success_ema + 0.3 * env.difficulty
            if score > best_score and env.difficulty >= 0.4:
                best_score = score
                torch.save(ck, out_dir / "best.pt")

            if it % args.eval_interval == 0 or it == args.max_iters - 1:
                print(f"  >>> Running official CPU MuJoCo 3.17.0 eval on {ck_path.name} ...", flush=True)
                res = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("eval_official.py")), str(ck_path.resolve()), "--workers", "18", "--gen-n", "48"],
                    cwd=str(REPO), capture_output=True, text=True, check=True,
                )
                if res.returncode == 0:
                    txt = res.stdout
                    jstart = txt.find("{")
                    if jstart >= 0:
                        ev = json.loads(txt[jstart:])
                        g = ev["generalized"]
                        reg_r = ev["regression"]
                        h = ev["holdout_sample_24"]
                        ma = ev["multi_axis_sample_24"]
                        hi = ev["high_imp_sample_16"]
                        print(
                            f"  <<< OFFICIAL CPU EVAL (iter {it}, {ev['elapsed_s']}s): "
                            f"GEN={g['pass_cnt']}/{g['n']} (NoF={g['no_fall_cnt']}/{g['n']}, meanP={g['mean_poles_ball']:.2f}) | "
                            f"REG={reg_r['pass_v2']}/{reg_r['n']} | "
                            f"H24={h['pass_v2']}/{h['n']} (pair3={h['paired_3']}) | "
                            f"MA24={ma['pass_v2']}/{ma['n']} | HI16={hi['pass_v2']}/{hi['n']} | "
                            f"H24_fails={h['fail_hist']}",
                            flush=True,
                        )
                        with (out_dir / "eval_log.jsonl").open("a") as f:
                            f.write(json.dumps(dict(iter=it, diff=round(env.difficulty, 3), eval=ev)) + "\n")
                else:
                    print(f"  <<< EVAL FAILED: {res.stderr[-400:]}", flush=True)


if __name__ == "__main__":
    main()
