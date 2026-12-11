"""Train a small PPO leg correction for cushioning real incoming passes."""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from .receive_and_shoot import (
    ARRIVAL_CARRY, CHECKPOINT, DT, MatchEnv, ReceiveStatus,
    load_actor, sha256, write_json,
)
from q1_task.dribble import CarryPolicy
from q1_task.kick_envelope import kick_state
from q1_train.ppo import advantages
from .waypoint_receive import (
    ARRIVAL_HOLD, PHASE_BLEND_S, ReceiveAssist, arrival_count, make_setup,
    run_action, serve_at_arrival,
)

FORMAT = 'q1_receive_ppo_v1'
WINDOW = 5
START_SECONDS = .8
SCALE = .18
ROLLOUT_WAYPOINT = np.array([4.6, 0.])
RECEIVE_SECONDS = 4.
ACTOR_LR = 1e-5
REFERENCE_KL_WEIGHT = .5
REFERENCE_KL_LIMIT = .10
PARITY_SEEDS = (*range(1921101, 1921106), *range(1940000, 1940007))
WIDE = dict(dx=(.12, .65), dy=(-.30, .27), speed=.45, heading=.65, hold=.12)
STRICT = dict(dx=(.25, .45), dy=(-.15, 0.), speed=.25, heading=.35, hold=.24)
TRAIN_SEEDS = (1930000, 1940000)
VALIDATION_START = 1940000
TEST_START = 1950000
REWARD = dict(time=.005, upright=.004, residual=.003, first_touch=1.5, slow=.55,
              position=.40, heading=.12, acceleration=.40, escape=.03, hold=1.,
              max_escape_cost=.75, max_acceleration_cost=.50,
              receive=4., failure=3., fall=8., miss=1.)
LEG_NAMES = tuple(f'{side}_{joint}_joint' for side in ('left','right')
                  for joint in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))


def features(obs, history):
    return np.concatenate((obs, history[5, 6:13], history[10, 6:13])).astype(np.float32,copy=False)


def load_receive_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location=device, weights_only=True)
    if (saved.get('format') != FORMAT or tuple(saved.get('leg_names', ())) != LEG_NAMES
            or saved.get('window') != WINDOW or saved.get('start_seconds') != START_SECONDS
            or saved.get('carry_sha256') != sha256(ARRIVAL_CARRY)
            or saved.get('expert_sha256') != sha256(CHECKPOINT)):
        raise ValueError('Receive checkpoint does not match the actor, timing or base policies')
    return saved


class ReceivePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(93, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, len(LEG_NAMES)))
        self.critic = nn.Sequential(nn.Linear(93, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.full((len(LEG_NAMES),), -1.))

    def forward(self, obs):
        mean = self.actor(obs)
        return torch.distributions.Normal(mean,self.logstd.exp().expand_as(mean)),self.critic(obs).squeeze(-1)


class ReceiveCorrection:
    def __init__(self, policy, dof_names, *, scale=SCALE):
        if not math.isfinite(scale) or not 0. < scale <= .30:
            raise ValueError('Residual scale must be in (0, 0.30]')
        self.policy = policy
        self.scale = scale
        self.indices = [dof_names.index(name) for name in LEG_NAMES]
        self.reset()

    def reset(self):
        self.ticks = 0
        self.latent = None

    def correct(self, base, latent):
        result = base.copy()
        result[self.indices] += self.scale * np.tanh(latent)
        return result

    @torch.no_grad()
    def apply(self, obs, history, time, base):
        if time+1e-8 < START_SECONDS:
            return base
        if self.ticks%WINDOW == 0:
            device = self.policy.actor[-1].weight.device
            self.latent = self.policy.actor(torch.as_tensor(features(obs, history),device=device)).cpu().numpy()
        self.ticks += 1
        return self.correct(base, self.latent)


class ReceiveEnv:
    def __init__(self, expert, carry, policy, seed, *, scale):
        self.env = MatchEnv(seed, 'dribble', 16.)
        self.expert, self.carry = expert, carry
        self.correction = ReceiveCorrection(policy, self.env.player.cfg['asset']['dof_names'], scale=scale)
        self.criteria = WIDE

    @torch.inference_mode()
    def reset(self, seed):
        self.seed = seed
        p = self.env.player
        p.rng = np.random.default_rng(seed)
        self.env.seconds = 16.
        self.layout, pass_speed = make_setup(seed, ROLLOUT_WAYPOINT)
        self.obs = self.env.reset(seed, self.layout)
        self.history = np.repeat(self.obs[None], 50, axis=0)
        self.receiver = CarryPolicy(self.carry, self.expert)
        feet = sorted(set(int(p.model.geom_bodyid[g]) for g in self.env.base.foot_geoms))
        self.assist = ReceiveAssist(self.expert, feet)
        self.cause = self.receive_s = None
        self.held = self.peak_hold = self.strict_hold = self.peak_strict_hold = 0.
        self.fast_seconds = self.escape_seconds = self.slow_seconds = self.zone_seconds = 0.
        self.peak_release_speed = self.peak_speed_gain = 0.
        self.release_speed_estimates = self.releases_checked = 0
        self.acceleration_cost = self.escape_cost = 0.
        self.last_precontact_speed = self.incoming_speed = pass_speed
        self.best_slowdown = self.best_position = self.best_heading = 0.
        self.production_status = ReceiveStatus()
        self.production_receive_s = None
        self.steps = 0
        self.entry = None
        navigation_history = None
        held = 0
        address = int(p.model.jnt_dofadr[p.root_joint])
        run_anchor = p.actions.copy()
        while not self.cause:
            root = p.data.qpos[p.root_addr:p.root_addr + 2]
            delta = ROLLOUT_WAYPOINT - root
            speed = np.linalg.norm(p.data.qvel[address:address + 2])
            held = arrival_count(held, np.linalg.norm(delta), speed, self.obs)
            if held >= ARRIVAL_HOLD:
                velocity = serve_at_arrival(self.env, root, pass_speed)
                self.entry_time = float(p.data.time)
                self.anchor = p.actions.copy()
                self.entry = dict(time_s=self.entry_time, served_velocity=velocity,
                                  qpos=p.data.qpos.tolist(), qvel=p.data.qvel.tolist(),
                                  previous_action=self.anchor.tolist(),
                                  history=self.history.tolist())
                self.env.seconds = self.entry_time + RECEIVE_SECONDS
                break
            action, navigation_history = run_action(
                self.expert, self.obs, delta, ROLLOUT_WAYPOINT, navigation_history,
            )
            blend = min(1., float(p.data.time) / PHASE_BLEND_S)
            self.observe_step((1. - blend) * run_anchor + blend * action)
        while not self.done and self.env.player.data.time - self.entry_time + 1e-8 < START_SECONDS:
            self.advance(None)
        return features(self.obs, self.history)

    @property
    def done(self):
        return self.cause is not None or self.receive_s is not None

    def observe_step(self, action):
        self.obs, self.cause = self.env.step(action)
        self.history = np.concatenate((self.obs[None], self.history[:-1]))

    def ball_speed(self):
        p = self.env.player
        return float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]))

    def advance(self, latent):
        now = float(self.env.player.data.time)
        self.assist.observe(self.env, now)
        if (self.production_receive_s is None and self.production_status.time is not None
                and not self.assist.avoid_frames
                and (not self.assist.avoidance_steps or self.production_status.held >= .12)):
            self.production_receive_s = now
        if not self.env.touching:
            self.last_precontact_speed = self.ball_speed()
        if self.env.first_touch is None:
            self.incoming_speed = self.last_precontact_speed
        with torch.inference_mode():
            observation = torch.from_numpy(self.obs[None])
            base = self.receiver(observation, torch.from_numpy(self.history[None]))[0].numpy()
            action = base if latent is None else self.correction.correct(base, latent)
            action = self.assist.apply(self.env, self.obs, observation, action)
        blend = min(1., (now - self.entry_time) / PHASE_BLEND_S)
        self.observe_step((1. - blend) * self.anchor + blend * action)
        self.steps += 1
        self.production_status.update(self.env)
        return self.control_reward()

    def control_reward(self):
        upright = self.obs[2] < -.88
        reward = REWARD['upright'] if upright and self.cause is None else 0.
        if self.env.first_touch is None or self.cause == 'fall':
            return reward
        state = kick_state(self.env.player)
        speed = self.ball_speed()
        dx, dy = state['dx'], state['dy']
        heading = abs(state['heading_error'])
        opening = (dx * state['relative_vx'] + dy * state['relative_vy']) / max(state['distance'], 1.e-6)
        escaping = (state['distance'] > .65 and opening > .10) or dx < -.05
        self.fast_seconds += DT * (speed > .55)
        self.escape_seconds += DT * escaping
        self.slow_seconds += DT * (speed < STRICT['speed'])
        in_zone = STRICT['dx'][0] <= dx <= STRICT['dx'][1] and STRICT['dy'][0] <= dy <= STRICT['dy'][1]
        self.zone_seconds += DT * in_zone
        for release in self.env.physical_releases[self.releases_checked:]:
            velocity = release.get('ball_velocity_m_s')
            before = release.get('ball_velocity_before_contact_m_s')
            after_speed = float(np.linalg.norm(velocity[:2])) if velocity is not None else speed
            before_speed = float(np.linalg.norm(before[:2])) if before is not None else self.last_precontact_speed
            self.release_speed_estimates += int(velocity is None or before is None)
            self.peak_release_speed = max(self.peak_release_speed, after_speed)
            gain = max(0., after_speed - before_speed - .08)
            self.peak_speed_gain = max(self.peak_speed_gain, gain)
            cost = min(REWARD['acceleration'] * gain, REWARD['max_acceleration_cost'] - self.acceleration_cost)
            self.acceleration_cost += cost
            reward -= cost
        self.releases_checked = len(self.env.physical_releases)
        if escaping:
            cost = min(REWARD['escape'], REWARD['max_escape_cost'] - self.escape_cost)
            self.escape_cost += cost
            reward -= cost

        criteria = self.criteria
        stays = not self.env.touching and state['speed'] <= .35 and upright
        error_x = max(criteria['dx'][0] - dx, dx - criteria['dx'][1], 0.)
        error_y = max(criteria['dy'][0] - dy, dy - criteria['dy'][1], 0.)
        ready = stays and error_x == 0. and error_y == 0. and speed < criteria['speed'] and heading <= criteria['heading']
        strict = stays and in_zone and speed < STRICT['speed'] and heading <= STRICT['heading']
        old_hold = self.held
        self.held = self.held + DT if ready else 0.
        self.strict_hold = self.strict_hold + DT if strict else 0.
        self.peak_hold = max(self.peak_hold, self.held)
        self.peak_strict_hold = max(self.peak_strict_hold, self.strict_hold)
        if self.held + 1.e-8 >= criteria['hold'] and self.cause is None:
            self.receive_s = float(self.env.player.data.time)

        proximity = float(np.clip((.85 - state['distance']) / .35, 0., 1.))
        closeness = max(0., 1. - error_x / .30 - error_y / .20)
        slowdown = proximity * float(np.clip((self.incoming_speed - speed) / .4, 0., 1.))
        position = closeness * slowdown
        facing = max(0., math.cos(heading)) * position
        # Pay each improvement once per episode to avoid reward from loitering.
        gain = (REWARD['slow'] * max(0., slowdown - self.best_slowdown)
                + REWARD['position'] * max(0., position - self.best_position)
                + REWARD['heading'] * max(0., facing - self.best_heading))
        self.best_slowdown = max(self.best_slowdown, slowdown)
        self.best_position = max(self.best_position, position)
        self.best_heading = max(self.best_heading, facing)
        return reward + gain + REWARD['hold'] * (self.held - old_hold)

    def step(self, latent):
        reward = 0.
        action_cost = REWARD['residual'] * float(np.square(np.tanh(latent)).mean())
        for _ in range(WINDOW):
            if self.done:
                break
            had_touch = self.env.first_touch is not None
            reward += self.advance(latent) - REWARD['time'] - action_cost
            if not had_touch and self.env.first_touch is not None and self.cause is None:
                reward += REWARD['first_touch']
        if self.receive_s is not None and self.cause is None:
            reward += REWARD['receive']
        elif self.cause == 'fall':
            reward -= REWARD['fall']
        elif self.cause is not None:
            reward -= REWARD['miss'] if self.cause == 'collector_limit' else REWARD['failure']
        return features(self.obs, self.history), reward, self.done

    def result(self):
        return dict(seed=self.seed, received=self.receive_s is not None, receive_s=self.receive_s,
                    first_touch_s=self.env.first_touch, termination=self.cause or 'received',
                    reached_receive=self.entry is not None, production_receive_s=self.production_receive_s,
                    peak_control_hold_s=self.peak_hold, peak_strict_hold_s=self.peak_strict_hold,
                    fast_ball_seconds=self.fast_seconds, escaped_ball_seconds=self.escape_seconds,
                    slow_ball_seconds=self.slow_seconds, preparation_zone_seconds=self.zone_seconds,
                    peak_planar_release_m_s=self.peak_release_speed, peak_speed_gain_m_s=self.peak_speed_gain,
                    release_speed_estimate_count=self.release_speed_estimates, control_steps=self.steps)


def evaluate(policy, env, seeds, reference):
    rows, entries, kl, residuals = [], [], [], []
    env.criteria = STRICT
    for seed in seeds:
        obs = env.reset(seed)
        entries.append(dict(seed=seed, entry=env.entry))
        while not env.done:
            with torch.no_grad():
                state = torch.from_numpy(obs)
                dist, _ = policy(state)
                anchor, _ = reference(state)
                kl.append(float(torch.distributions.kl_divergence(anchor, dist).sum()))
                latent = dist.mean.numpy()
                residuals.append(np.abs(np.tanh(latent)) * SCALE)
            obs, _, _ = env.step(latent)
        rows.append(env.result())
    summary = dict(
        episodes=len(rows), reached_receive=sum(r['reached_receive'] for r in rows),
        received=sum(r['received'] for r in rows),
        production_handoffs=sum(r['production_receive_s'] is not None for r in rows), falls=sum(r['termination'] == 'fall' for r in rows),
        touched=sum(r['first_touch_s'] is not None for r in rows),
        slow_ball_seconds=sum(r['slow_ball_seconds'] for r in rows),
        preparation_zone_seconds=sum(r['preparation_zone_seconds'] for r in rows),
        escaped_ball_seconds=sum(r['escaped_ball_seconds'] for r in rows),
        reference_kl_mean=float(np.mean(kl)) if kl else None,
        reference_kl_p95=float(np.quantile(kl, .95)) if kl else None,
        mean_abs_residual=float(np.mean(residuals)) if residuals else None,
        max_abs_residual=float(np.max(residuals)) if residuals else None,
    )
    return rows, entries, summary


def score(summary):
    return (summary['received'], summary['slow_ball_seconds'], summary['preparation_zone_seconds'],
            -summary['escaped_ball_seconds'])


def parity_files():
    root = Path(__file__).resolve().parents[1]
    paths = [root / 'tools' / name for name in (
        'train_receive_ppo.py', 'receive_and_shoot.py', 'waypoint_receive.py', 'run_receive_at_point.py',
    )]
    for folder in ('q1_demo', 'q1_task', 'q1_train', 'vendor/expert'):
        paths.extend((root / folder).glob('*.py'))
    for folder in ('vendor/expert/configs', 'vendor/expert/resources/q1_description'):
        paths.extend(p for p in (root / folder).rglob('*') if p.is_file())
    return root, sorted(paths)


def entry_fingerprint():
    root, files = parity_files()
    return dict(mujoco=mujoco.__version__, torch=str(torch.__version__).split('+')[0],
                numpy=np.__version__, source_hashes={p.relative_to(root).as_posix(): sha256(p) for p in files})


def verify_baseline(expected, actual):
    for key in ('fingerprint', 'init_sha256', 'seeds'):
        if expected[key] != actual[key]:
            if key == 'fingerprint':
                versions = [name for name in ('mujoco', 'torch', 'numpy') if expected[key][name] != actual[key][name]]
                files = sorted(set(expected[key]['source_hashes']) | set(actual[key]['source_hashes']))
                changed = [name for name in files if expected[key]['source_hashes'].get(name) != actual[key]['source_hashes'].get(name)]
                raise ValueError(f'Frozen baseline mismatch in versions={versions} files={changed}')
            raise ValueError(f'Frozen baseline mismatch in {key}')
    for old, new in zip(expected['entries'], actual['entries'], strict=True):
        a, b = old['entry'], new['entry']
        if (a is None) != (b is None):
            raise ValueError(f"Receive arrival mismatch for {old['seed']}")
        if a is not None:
            for key in a:
                if not np.allclose(a[key], b[key], atol=1.e-5, rtol=0.):
                    raise ValueError(f"Receive entry {key} differs for seed {old['seed']}")
    for old, new in zip(expected['episodes'], actual['episodes'], strict=True):
        for key in ('termination', 'received', 'first_touch_s', 'production_receive_s'):
            a, b = old[key], new[key]
            if a != b and not (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= DT):
                raise ValueError(f"Frozen verification {key} differs for seed {old['seed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path, help='Warm-start weights from an existing receive checkpoint')
    parser.add_argument('--residual-scale', type=float, choices=[SCALE], default=SCALE)
    parser.add_argument('--lr', type=float, choices=[ACTOR_LR], default=ACTOR_LR)
    parser.add_argument('--iterations',type=int,default=6)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--validation-count',type=int,default=12)
    parser.add_argument('--test-count',type=int,default=24)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--baseline-only', action='store_true', help='Run frozen CPU validation and exit')
    parser.add_argument('--match-baseline', type=Path, help='VM baseline JSON required for CUDA training')
    args = parser.parse_args()
    if args.init_checkpoint is None:
        parser.error('--init-checkpoint is required for reference-anchored training')
    if args.baseline_only and args.device != 'cpu':
        parser.error('--baseline-only uses --device cpu for cross-machine parity')
    if args.device != 'cpu' and not args.match_baseline:
        parser.error('CUDA training requires --match-baseline from the VM frozen run')
    if args.match_baseline and not args.match_baseline.is_file():
        parser.error('--match-baseline file does not exist')
    if min(args.iterations,args.batch,args.validation_count,args.test_count)<1 or args.batch<64:
        parser.error('At least 64 samples per batch and positive counts required')
    if args.validation_count > TEST_START - VALIDATION_START + 5:
        parser.error('Validation and test seeds must be disjoint')
    started_at = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device(args.device)
    source = load_receive_checkpoint(args.init_checkpoint)
    if source['scale'] != SCALE:
        parser.error('The reference checkpoint must use residual scale 0.18')
    reference_cpu = ReceivePolicy().eval().requires_grad_(False)
    reference_cpu.load_state_dict(source['policy'], strict=True)
    policy = copy.deepcopy(reference_cpu).requires_grad_(True).to(device)
    policy.logstd.requires_grad_(False)
    reference = copy.deepcopy(reference_cpu).to(device)
    evaluation_policy = copy.deepcopy(reference_cpu)
    scale, lr = SCALE, ACTOR_LR
    template = MatchEnv(TRAIN_SEEDS[0], 'dribble', 16.)
    expert = load_actor(CHECKPOINT, template.player.cfg)
    carry = load_actor(ARRIVAL_CARRY, template.player.cfg)
    del template
    env = ReceiveEnv(expert, carry, policy, TRAIN_SEEDS[0], scale=scale)
    validation_env = ReceiveEnv(expert, carry, evaluation_policy, VALIDATION_START, scale=scale)
    validation_seeds = (*PARITY_SEEDS, *range(VALIDATION_START + 7, VALIDATION_START + args.validation_count - 5))[:args.validation_count]
    test_seeds = range(TEST_START, TEST_START + args.test_count)
    rng = np.random.default_rng(42)
    optimizer = torch.optim.Adam([
        {'params': policy.actor.parameters(), 'lr': ACTOR_LR},
        {'params': policy.critic.parameters(), 'lr': 5e-5},
    ])

    def reset_training():
        for _ in range(32):
            obs = env.reset(int(rng.integers(*TRAIN_SEEDS)))
            if not env.done:
                return obs
        raise RuntimeError('Could not reach a trainable receive phase in 32 waypoint starts')

    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(format=FORMAT,leg_names=LEG_NAMES,window=WINDOW,start_seconds=START_SECONDS,
                  scale=scale, iterations=args.iterations, rollout_decisions=args.batch, device=str(device),
                  learning_rate=lr,
                  initialized_from=dict(path=str(args.init_checkpoint.resolve()),
                                        sha256=sha256(args.init_checkpoint), iteration=source['iteration'])
                  if source else None,
                  training_seed_sampling=list(TRAIN_SEEDS), validation_seeds=list(validation_seeds),
                  test_seeds=list(test_seeds), reward=REWARD, waypoint_xy_m=ROLLOUT_WAYPOINT.tolist(),
                  curriculum=dict(first_four=WIDE, strict=STRICT, receive_seconds=RECEIVE_SECONDS),
                  reference_kl_weight=REFERENCE_KL_WEIGHT, reference_kl_limit=REFERENCE_KL_LIMIT,
                  carry_sha256=sha256(ARRIVAL_CARRY),expert_sha256=sha256(CHECKPOINT))
    write_json(args.output/'config.json',config)

    def save(name, iteration):
        torch.save(dict(**config,iteration=iteration,policy=policy.state_dict()),args.output/name)

    baseline, entries, baseline_summary = evaluate(
        evaluation_policy, validation_env, validation_seeds, reference_cpu,
    )
    alignment_report = dict(fingerprint=entry_fingerprint(), init_sha256=config['initialized_from']['sha256'],
                            seeds=list(validation_seeds), entries=entries, episodes=baseline,
                            summary=baseline_summary)
    write_json(args.output / 'alignment-0.json', alignment_report)
    write_json(args.output / 'validation-0.json', baseline)
    print('Validation 0', baseline_summary, flush=True)
    if args.match_baseline:
        verify_baseline(json.loads(args.match_baseline.read_text()), alignment_report)
        print('VM frozen baseline matched', flush=True)
    if args.baseline_only:
        return
    best = score(baseline_summary)
    save('initial.pt', 0)
    save('best.pt', 0)
    obs = reset_training()
    updates = 0
    episode_count = 0
    with (args.output/'metrics.jsonl').open('w') as stream:
        for iteration in range(1,args.iterations+1):
            iteration_started = time.perf_counter()
            env.criteria = WIDE if iteration <= 4 else STRICT
            states, latents, logps, values, rewards, dones = [],[],[],[],[],[]
            for _ in range(args.batch):
                state = torch.as_tensor(obs,device=device)
                with torch.no_grad():
                    dist,v = policy(state)
                    latent = dist.sample()
                    logp = dist.log_prob(latent).sum()
                obs,reward,done = env.step(latent.cpu().numpy())
                for target,item in zip((states,latents,logps,values,rewards,dones),(state,latent,logp,v,reward,done)):
                    target.append(item)
                if done:
                    episode_count += 1
                    obs = reset_training()
            with torch.no_grad():
                next_value = policy.critic(torch.as_tensor(obs, device=device)).squeeze(-1)
                value_batch = torch.stack(values)
                next_values = torch.cat((value_batch[1:], next_value[None]))
                done_batch = torch.as_tensor(dones, dtype=torch.bool, device=device)
                advantage, returns = advantages(
                    torch.as_tensor(rewards, dtype=torch.float32, device=device),
                    value_batch, next_values, done_batch, done_batch, gamma=.975,
                )
                advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
            s,a,old = map(torch.stack,(states,latents,logps))
            rollout_finished = time.perf_counter()
            with torch.no_grad():
                anchor, _ = reference(s)
            for _ in range(3):
                for indices in torch.randperm(len(s),device=device).split(64):
                    dist,v = policy(s[indices])
                    log_ratio = dist.log_prob(a[indices]).sum(-1)-old[indices]
                    ratio = log_ratio.exp()
                    kl = (ratio-1-log_ratio).mean()
                    if kl.detach()>.025:
                        break
                    pg = -torch.minimum(ratio*advantage[indices],ratio.clamp(.85,1.15)*advantage[indices]).mean()
                    anchor_batch = torch.distributions.Normal(anchor.loc[indices], anchor.scale[indices])
                    reference_kl = torch.distributions.kl_divergence(anchor_batch, dist).sum(-1).mean()
                    loss = pg + .5 * (returns[indices] - v).square().mean() + REFERENCE_KL_WEIGHT * reference_kl
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                if kl.detach()>.025:
                    break
            record = dict(iteration=iteration,decisions=iteration*args.batch,updates=updates,
                          training_episodes=episode_count, mean_reward=float(np.mean(rewards)),
                          rollout_and_gae_seconds=rollout_finished - iteration_started,
                          update_seconds=time.perf_counter() - rollout_finished,
                          mean_residual_cap_fraction=float(a.tanh().abs().mean()),
                          residual_near_cap_fraction=float((a.tanh().abs() > .9).float().mean()))
            evaluation_policy.load_state_dict(policy.state_dict())
            validation, _, summary = evaluate(evaluation_policy, validation_env, validation_seeds, reference_cpu)
            write_json(args.output / f'validation-{iteration}.json', validation)
            safe = (summary['falls'] <= baseline_summary['falls'] and summary['touched'] >= baseline_summary['touched']
                    and summary['reference_kl_p95'] is not None and summary['reference_kl_p95'] <= REFERENCE_KL_LIMIT)
            if safe and score(summary) > best:
                best = score(summary)
                save('best.pt', iteration)
            save('last.pt', iteration)
            print('Validation', iteration, summary, flush=True)
            record['validation'] = summary
            record['passes_stability_gate'] = safe
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            if summary['reference_kl_p95'] is not None and summary['reference_kl_p95'] > REFERENCE_KL_LIMIT:
                print('Stopped at frozen reference KL limit', flush=True)
                break
    comparison = {}
    for method, name in [('baseline', 'initial.pt'), ('ppo_receive', 'best.pt'), ('last', 'last.pt')]:
        saved = torch.load(args.output / name, map_location='cpu', weights_only=True)
        evaluation_policy.load_state_dict(saved['policy'])
        rows, _, summary = evaluate(evaluation_policy, validation_env, test_seeds, reference_cpu)
        count = summary.pop('episodes')
        comparison[method] = dict(iteration=saved['iteration'], episodes=rows, episode_count=count, **summary)
    write_json(args.output/'test_comparison.json',comparison)
    elapsed = time.perf_counter() - started_at
    print({m:{k:v for k,v in r.items() if k!='episodes'} for m,r in comparison.items()}, flush=True)
    print(f'Total wall time: {elapsed:.2f} s', flush=True)


if __name__=='__main__':
    main()
