"""Fine-tune the locked RouteStudent for a new confirmed shot inside the zone."""

import argparse, copy
from torch import nn
from train_ppo27_scratch_gpu import ScratchGPUTrainer, MEMORY_SIZE
PRIOR_FORMAT = "q1_route2_zone_gpu_v2"
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from q1_task.student_route2 import RouteStudent
from train_ppo27_scratch_gpu import make_env
from train_vision_student_zone_gpu import (
     FrontalZoneCurriculum, HistoryActor,
)
from train_zone_dribble_shot_gpu import MIN_TRAIN_SEED, PROTECTED, ZoneDribbleCurriculum, sha256


BASE_SHA256 = "8e01735f0286e6602e6ddfdb4c2c9750d31818d48406c982516b9ed0e3294af1"
FORMAT = "q1_route2_zone_gpu_v3"
EARLY_SPEED = .45
BONUS_GAIN = .25


class ZoneRetouchCurriculum(FrontalZoneCurriculum):
    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if not hasattr(self, "bonus_paid"):
            self.bonus_paid = torch.zeros_like(self.zone_milestone)
            self.retouch_bonus = torch.zeros_like(self.zone_milestone)
            self.had_zone_release = torch.zeros_like(self.zone_milestone)
            self.rollout_penalty = torch.zeros_like(self.zone_milestone)
            self.post_release_frames = torch.zeros_like(self.goal_frames)
            self.stopped_frames = torch.zeros_like(self.goal_frames)
            self.episode_strike_speed = torch.zeros_like(self.strike_speed)
            self.aim = torch.zeros_like(self.strike_speed)
        for field in (self.post_release_frames, self.stopped_frames, self.episode_strike_speed, self.aim):
            field[ids] = 0
        self.bonus_paid[ids] = False
        self.retouch_bonus[ids] = False
        self.had_zone_release[ids] = False
        self.rollout_penalty[ids] = False

    def _step_physics(self):
        forward_at_contact = self._heading_ok()
        was_touching = self.touching.clone()
        was_controlled = self.controlled_in_zone.clone()
        previous_x = self.qpos[:, self.ball_addr].clone()
        ZoneDribbleCurriculum._step_physics(self)
        opened = self.touching & ~was_touching
        self.contact_eligible[:] &= ~opened | forward_at_contact

        ball = self.qpos[:, self.ball_addr:self.ball_addr + 2]
        velocity = self.qvel[:, self.ball_vel_addr:self.ball_vel_addr + 2]
        toward_goal = F.normalize(self.goal - ball, dim=-1)
        goalward_speed = (toward_goal * velocity).sum(dim=-1)
        speed_gain = (toward_goal * (velocity - self.contact_velocity)).sum(dim=-1)
        closing = was_touching & ~self.touching & (self.outcome == 0)
        confirmed = closing & (self.contact_impulse >= .01) & (goalward_speed > .2) & (speed_gain >= .05)
        qualified = confirmed & self.contact_eligible
        self.last_kick_in_zone[:] = torch.where(confirmed, qualified, self.last_kick_in_zone)
        self.had_zone_release[:] |= qualified
        self.frontal_strike[:] |= qualified
        self.episode_strike_speed[:] = torch.maximum(self.episode_strike_speed, torch.where(qualified, goalward_speed, 0.))
        new_bonus = qualified & (speed_gain >= BONUS_GAIN) & ~self.bonus_paid
        forecast_y = self._project_goal_y(ball, velocity)
        self.aim[:] = torch.where(new_bonus, torch.exp(-.5 * (forecast_y / .70).square()), self.aim)
        self.retouch_bonus[:] |= new_bonus
        self.bonus_paid[:] |= new_bonus
        self.strike_speed[:] = torch.maximum(self.strike_speed, torch.where(new_bonus, goalward_speed, 0.))

        rejected = self.controlled_in_zone & ~was_controlled & ~self._heading_ok()
        self.controlled_in_zone[:] &= ~rejected
        self.zone_milestone[:] &= ~rejected
        # A rolling ball crossing the far edge supplies no shot credit. Give feedback
        # here as well as at the goal line so PPO can attribute the error to release.
        self.rollout_penalty[:] |= (
            self.controlled_in_zone & ~self.had_zone_release & ~(self.touching & self.contact_eligible)
            & (previous_x <= 5.85) & (ball[:, 0] > 5.85))

    def _check_termination(self):
        super(ZoneDribbleCurriculum, self)._check_termination()
        self.post_release_frames += self.had_zone_release
        still = (self.had_zone_release & (-self.projected_gravity[:, 2] > .88)
                 & (self.base_pos[:, 2] > .34) & (self.base_lin_vel[:, :2].norm(dim=-1) < .12)
                 & (self.base_ang_vel[:, 2].abs() < .25) & (self.dof_vel.abs().mean(-1) < .45))
        self.stopped_frames[:] = torch.where(still, self.stopped_frames + 1, 0)
        fall = self.extras["fall"].bool()
        goal = self.outcome == 1
        self.goal_frames[:] += goal
        complete = (self.goal_frames >= 22) & (~self.had_zone_release | (self.post_release_frames >= 75))
        standing_ok = (-self.projected_gravity[:, 2] > .85) & (self.base_pos[:, 2] > .34)
        self.ball_out_buf[:] = self.outcome == 2
        expired = self.episode_length_buf >= round(self.cfg["rewards"]["episode_length_s"] / self.dt)
        self.time_out_buf[:] = expired & ~goal
        self.reset_buf[:] = fall | self.ball_out_buf | complete | self.time_out_buf
        self.extras["success"] = (complete & ~fall & standing_ok & self.last_kick_in_zone).float()
        self.extras["unqualified_goal"] = complete & ~self.extras["success"].bool() & ~fall

    def _compute_reward(self):
        ball, body = self.ball_pos[:, :2], self.base_pos[:, :2]
        old_ball, old_body = self.last_ball_pos, self.last_base_pos
        velocity = self.ball_vel
        upright = -self.projected_gravity[:, 2]
        fall = self.extras["fall"]
        facing = self._heading_ok()
        seeking = ~self.had_zone_release & (self.outcome == 0)
        approached = self.controlled_in_zone
        dx = ((old_ball - self.center).norm(dim=-1) - (ball - self.center).norm(dim=-1)).clamp(-.08, .08)
        gap = (ball - body).norm(dim=-1)
        old_gap = (old_ball - old_body).norm(dim=-1)
        follow = (old_gap - gap).clamp(-.08, .08) * (gap > .33)
        excess = (ball[:, 0] < 5.15) * (velocity.norm(dim=-1) - EARLY_SPEED).clamp(0., 3.)
        pre_entry = ~approached * (5.5 * dx.clamp_max(0.) + 5.5 * dx.clamp_min(0.) * facing)
        # Distance-to-ball potential gives a moving reward after entry, with zero
        # reward for standing still and no dependence on a high shot speed.
        follow_weight = torch.where(approached, 4., 2.5)
        follow_reward = seeking * follow_weight * follow
        effort = (self.actions - self.last_actions).square().mean(dim=-1)
        hip_roll = self.dof_pos[:, self.hip_roll_indices].square().mean(dim=-1)
        side_motion = self.base_lin_vel[:, 1].abs().clamp_max(1.5)
        stable = (upright > .88) & (self.base_pos[:, 2] > .34) & ~fall.bool()
        v = self.strike_speed.clamp(0., 6.)
        shot = self.retouch_bonus * stable * (4. + self.aim * (
            7.5 * v + self.power * (v - 1.25).clamp_min(0.).pow(1.5)))
        speed = self.base_lin_vel[:, :2].norm(dim=-1)
        yaw = self.base_ang_vel[:, 2].abs()
        ramp = ((self.post_release_frames.float() - self.delay) / 16.).clamp(0., 1.)
        ramp = ramp.square() * (3. - 2. * ramp)
        landing = .04 * ((upright - .80) / .20).clamp(-1., 1.) - .025 * side_motion - .04 * hip_roll
        pose = (self.dof_pos - self.default_dof_pos).square().mean(-1)
        dwell = stable * torch.exp(-8. * speed.square() - 2. * yaw.square())
        brake = (.15 * dwell - .12 * (1. - upright) + .06 * (self.stopped_frames > 0) - .105 * speed
                 - .022 * yaw - .004 * self.dof_vel.square().mean(-1)
                 - .015 * effort - .12 * pose)
        recovery = self.had_zone_release * ((1. - ramp) * landing + ramp * brake)
        finish = self.extras["success"] * (22. + 6. * self.episode_strike_speed.clamp(0., 6.)
                                           + 8. * (self.stopped_frames >= 20))
        self.rew_buf[:, 0] = (
            pre_entry + follow_reward - .42 * excess
            + 5. * self.zone_milestone
            + shot
            - 2. * self.rollout_penalty
            + recovery - .008 - .025 * (1. - upright) - .045 * hip_roll - .014 * side_motion
            - .008 * effort - 10. * fall - 1. * self.ball_out_buf
            + finish - 3. * self.extras["unqualified_goal"])
        self.rew_buf[:, 1] = 0.
        self.extras["controlled_entries"] = self.zone_milestone.float()
        self.extras["frontal_releases"] = self.frontal_strike.float()
        self.extras["retouch_bonuses"] = self.retouch_bonus.float()
        self.extras["direct_goals"] = self.extras["unqualified_goal"].float()
        self.strike_speed.zero_()
        self.frontal_strike.zero_()
        self.zone_release.zero_()
        self.zone_milestone.zero_()
        self.retouch_bonus.zero_()
        self.rollout_penalty.zero_()


class AnchoredRoutePPO(ScratchGPUTrainer):
    def __init__(self, args, env, actor):
        self.args = args
        self.env = env
        self.actor = actor
        self.device = args.device
        self.critic = nn.Sequential(
            nn.Linear(env.num_critic_obs + 5, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 192),
            nn.ELU(),
            nn.Linear(192, 1),
        ).to(self.device)
        self.log_std = nn.Parameter(
            torch.full((22,), float(np.log(args.std)), dtype=torch.float32, device=self.device)
        )
        self.noise_correlation = args.exploration_correlation
        self.log_std_min = getattr(args, "log_std_min", -3.2)
        self.log_std_max = getattr(args, "log_std_max", -0.35)
        self.noise_innovation = (1.0 - self.noise_correlation ** 2) ** 0.5
        self.vision_assistance = 1.0 if args.precise_vision_updates > 0 else 0.0

        self.optimizer = torch.optim.AdamW(
            [
                dict(params=actor.parameters(), lr=args.actor_lr, weight_decay=1e-4),
                dict(params=self.critic.parameters(), lr=args.critic_lr, weight_decay=1e-4),
                dict(params=[self.log_std], lr=args.actor_lr, weight_decay=0.0),
            ],
            eps=1e-5,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.updates, eta_min=args.actor_lr * 0.2
        )

        obs, _ = env.reset()
        self.history = obs[:, None].expand(-1, 50, -1).clone()
        self.camera_state = obs.new_zeros((args.envs, MEMORY_SIZE))
        self.anchor = copy.deepcopy(actor.model).eval().requires_grad_(False)
        self.assistance = 0.

        T, N = args.horizon, args.envs
        self.x = torch.empty((T, N, 50, 79), device=self.device)
        self.priv = torch.empty((T, N, env.num_critic_obs + 5), device=self.device)
        self.camera = torch.empty((T, N, MEMORY_SIZE), device=self.device)
        self.ball_xy = torch.empty((T, N, 2), device=self.device)
        self.action = torch.empty((T, N, 22), device=self.device)
        self.logp = torch.empty((T, N), device=self.device)
        self.rewards = torch.empty((T, N), device=self.device)
        self.active = torch.empty((T, N), device=self.device)
        self.values = torch.empty((T, N), device=self.device)
        self.adv = torch.empty((T, N), device=self.device)
        self.ball_error = 0.0
        if self.noise_correlation > 0:
            self.exploration_state = obs.new_zeros((N, 22))
            self.exploration_shift = obs.new_empty((T, N, 22))

        self.anchor_scale = torch.empty_like(self.logp)

    def features(self):
        e = self.env
        return torch.cat((e.critic_obs_buf, torch.stack((
            e.had_zone_release.float(), (e.post_release_frames / 75.).clamp_max(1.),
            e.base_lin_vel[:, :2].norm(dim=-1), e.base_ang_vel[:, 2].abs(),
            (e.stopped_frames / 20.).clamp_max(1.)), -1)), -1)

    def logprob(self, value, center, shift=None):
        std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        mean = center
        if shift is not None:
            mean = mean + shift * std.exp()
            std = std + float(np.log(self.noise_innovation))
        return (-0.5 * ((value - mean) * (-std).exp()).square() - std).sum(dim=-1)

    @torch.no_grad()
    def collect(self, *, extra_counts=()):
        env = self.env
        ends = torch.zeros(4 + len(extra_counts), device=self.device)  # success, fall, out, done
        for t in range(self.args.horizon):
            self.x[t].copy_(self.history)
            self.priv[t].copy_(self.features())
            self.anchor_scale[t].copy_(torch.where(env.had_zone_release, 0.,
                torch.where(env.controlled_in_zone, .10, 1.)))
            mean = self.actor(self.history)

            noise = torch.randn_like(mean)
            shift = None
            if self.noise_correlation > 0:
                shift = self.noise_correlation * self.exploration_state
                self.exploration_shift[t].copy_(shift)
                noise = shift + self.noise_innovation * noise
            std = self.log_std.clamp(self.log_std_min, self.log_std_max).exp()
            act = mean + noise * std

            self.action[t].copy_(act)
            self.logp[t].copy_(self.logprob(act, mean, shift))
            self.values[t].copy_(self.critic(self.priv[t]).squeeze(-1))

            obs, reward, done, info = env.step(act)
            if self.noise_correlation > 0:
                self.exploration_state.copy_(noise.masked_fill(done[:, None], 0.0))
            self.rewards[t].copy_(reward[:, 0])
            self.active[t].copy_((~done).float())

            ends[0] += info["success"].sum()
            ends[1] += info["fall"].sum()
            ends[2] += env.ball_out_buf.float().sum()
            ends[3] += done.sum()
            for index, key in enumerate(extra_counts, start=4):
                ends[index] += info[key].sum()

            recent = torch.cat((obs[:, None], self.history[:, :-1]), dim=1)
            self.history = torch.where(done[:, None, None], obs[:, None], recent)


        vnext = self.critic(self.features()).squeeze(-1)
        delta = torch.zeros_like(vnext)
        for t in reversed(range(self.args.horizon)):
            td = self.rewards[t] + 0.995 * self.active[t] * vnext - self.values[t]
            delta = td + 0.995 * 0.96 * self.active[t] * delta
            self.adv[t].copy_(delta)
            vnext = self.values[t]
        return ends.tolist()

    def improve(self):
        x = self.x.flatten(0, 1)
        priv = self.priv.flatten(0, 1)
        actions = self.action.flatten(0, 1)
        old_log = self.logp.flatten()
        advantages = self.adv.flatten()
        returns = advantages + self.values.flatten()
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-5)
        shifts = self.exploration_shift.flatten(0, 1) if self.noise_correlation > 0 else None
        losses = []
        anchors = []
        for _ in range(self.args.epochs):
            for ids in torch.randperm(len(x), device=self.device).split(self.args.minibatch):
                frames = x[ids]
                mean = self.actor(frames)
                with torch.no_grad():
                    baseline = self.anchor(frames)
                anchor_loss = ((mean - baseline).square().mean(-1) * self.anchor_scale.flatten()[ids]).mean()
                shift = shifts[ids] if shifts is not None else None
                ratio = (self.logprob(actions[ids], mean, shift) - old_log[ids]).clamp(-6., 6.).exp()
                adv = advantages[ids]
                pg = -torch.minimum(ratio * adv, ratio.clamp(.82, 1.18) * adv).mean()
                value = F.smooth_l1_loss(self.critic(priv[ids]).squeeze(-1), returns[ids], beta=2.)
                loss = pg + .45 * value + self.args.anchor_weight * anchor_loss
                loss -= self.args.entropy_coef * self.log_std.mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), *self.critic.parameters(), self.log_std], 1.)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite PPO gradient")
                self.optimizer.step()
                losses.append(loss.detach())
                anchors.append(anchor_loss.detach())
        self.scheduler.step()
        return float(torch.stack(losses).mean()), float(torch.stack(anchors).mean())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--envs", type=int, default=1024)
    cli.add_argument("--horizon", type=int, default=32)
    cli.add_argument("--updates", type=int, default=700)
    cli.add_argument("--epochs", type=int, default=4)
    cli.add_argument("--minibatch", type=int, default=2048)
    cli.add_argument("--training-duration", type=float, default=14.)
    cli.add_argument("--vision-fade-updates", type=int, default=0, choices=[0])
    cli.add_argument("--actor-lr", type=float, default=4.e-5)
    cli.add_argument("--critic-lr", type=float, default=7.e-4)
    cli.add_argument("--std", type=float, default=.07)
    cli.add_argument("--anchor-weight", type=float, default=.028)
    cli.add_argument("--entropy-coef", type=float, default=.001)
    cli.add_argument("--exploration-correlation", type=float, default=.65)
    cli.add_argument("--save-interval", type=int, default=100)
    cli.add_argument("--seed", type=int, default=61730001)
    cli.add_argument("--delay", type=int, default=12)
    cli.add_argument("--power", type=float, default=2.5)
    args = cli.parse_args()
    if not MIN_TRAIN_SEED <= args.seed < 2**31:
        cli.error("Training seed outside isolated range")
    if (min(args.envs, args.horizon, args.epochs, args.minibatch, args.save_interval, args.updates) < 1
            or not 0 <= args.vision_fade_updates <= min(150, args.updates // 2)):
        cli.error("Invalid rollout size or vision schedule")
    args.upstream = args.upstream.resolve()
    args.base = args.base.resolve()
    args.precise_vision_updates = 0
    args.device = "cuda:0"
    args.nominal_control = True
    args.approach_reward = True
    args.kick_reward = False
    args.rolling_impact_reward = True
    args.stand_updates = 0
    args.stance_shaping = False
    args.short_shot_updates = 0
    args.motion_prior = 0.
    for path, digest in PROTECTED.items():
        if sha256(args.upstream / path) != digest:
            raise ValueError(f"Official asset SHA-256 mismatch: {path}")
    if sha256(args.base) != BASE_SHA256:
        raise ValueError("Warm start must be the locked V2 update 700 checkpoint")
    saved = torch.load(args.base, map_location="cpu", weights_only=True)
    if (saved.get("format"), saved.get("step"), saved.get("architecture"), saved.get("vision_assistance")) != (
            PRIOR_FORMAT, 700, "RouteStudent", 0.):
        raise ValueError("Unexpected starting checkpoint metadata")
    actor = RouteStudent()
    actor.load_state_dict(saved["actor"], strict=True)

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env, config = make_env(args, ZoneRetouchCurriculum)
    env.delay, env.power = args.delay, args.power
    env.prepare_contact_audit()
    trainer = AnchoredRoutePPO(args, env, HistoryActor(actor.to(args.device)))
    restart = args.output.parent / "round1/ppo-00600.pt"
    state = torch.load(restart, map_location="cpu", weights_only=True)
    assert state["base_sha256"] == BASE_SHA256 and state["vision_assistance"] == 0 and state["step"] == 600
    actor.load_state_dict(state["actor"], strict=True)
    config["power_stop_v3"] = dict(restart_sha256=sha256(restart), offset=600,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        base_sha256=BASE_SHA256, actor="RouteStudent", protected=PROTECTED, heading_limit_rad=.45,
        early_speed_m_s=EARLY_SPEED, immediate_bonus_min_gain_m_s=BONUS_GAIN, minimum_shot_speed_m_s=None,
        vision_initial_assistance=0., goal_reward=22., direct_goal_reward=-3., first_retouch_reward=4.)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    counts = np.zeros(8)
    with (args.output / "training.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.updates + 1):

            counts += trainer.collect(extra_counts=("controlled_entries", "frontal_releases",
                                                    "retouch_bonuses", "direct_goals"))
            loss, anchor_loss = trainer.improve()
            if step == 1 or step % 20 == 0 or step == args.vision_fade_updates or step == args.updates:
                env.batch.check()
                if not torch.isfinite(env.qpos).all() or not torch.isfinite(env.qvel).all():
                    raise FloatingPointError("Non-finite physics state")
                goals, falls, outs, completed, entries, releases, bonuses, direct = map(int, counts)
                row = dict(update=step+600, transitions=args.envs * args.horizon * (step+600), zone_goals=goals,
                           falls=falls, outs=outs, completed=completed, controlled_entries=entries,
                           frontal_releases=releases, retouch_bonuses=bonuses, direct_goals=direct,
                           zone_goal_rate=goals / max(1, completed), loss=loss, anchor_loss=anchor_loss,
                           vision_assistance=trainer.assistance, std=float(trainer.log_std.detach().exp().mean()),
                           lr=trainer.optimizer.param_groups[0]["lr"], elapsed_s=time.monotonic() - started)
                counts.fill(0)
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
            if step % args.save_interval == 0 or step == args.updates:
                path = args.output / f"ppo-{step+600:05}.pt"
                temporary = path.with_suffix(".tmp")
                state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
                torch.save(dict(format=FORMAT, actor=state, architecture="RouteStudent",
                                initialization="locked_vision_zone_v2_step700", base_sha256=BASE_SHA256,
                                restart_sha256=sha256(restart), step=step+600, train_seed=args.seed, vision_assistance=trainer.assistance), temporary)
                temporary.replace(path)
    for path, digest in PROTECTED.items():
        if sha256(args.upstream / path) != digest:
            raise ValueError(f"Official asset changed during training: {path}")


if __name__ == "__main__":
    main()
