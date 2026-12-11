"""Learn bounded corrections to a frozen rolling-ball shot policy."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from q1_demo.config import ROOT
from q1_task.rolling_shot import ActorCritic, ShootingEnv
from q1_task.shot_states import load_bank

WINDOW = 8
FORMAT = 'q1_shot_ddpg_v1'
SHOT = ROOT / 'training_runs/rolling-shot-v1/iteration-0200.pth'


def actor_model():
    model = nn.Sequential(nn.Linear(79, 64), nn.ELU(), nn.Linear(64, 2), nn.Tanh())
    nn.init.zeros_(model[-2].weight)
    nn.init.zeros_(model[-2].bias)
    return model


def corrected_action(shooter, obs, history, correction):
    angle, gain = np.clip(correction, -1., 1.) * [.18, .10]
    x, h = obs.clone(), history.clone()
    for tensor in (x, h):
        gx, gy = tensor[..., 9].clone(), tensor[..., 10].clone()
        tensor[..., 9] = np.cos(angle)*gx - np.sin(angle)*gy
        tensor[..., 10] = np.sin(angle)*gx + np.cos(angle)*gy
    return shooter(x, h) * (1.+gain)


class ShotPolicy:
    def __init__(self, actor, shooter):
        self.actor, self.shooter = actor.eval(), shooter
        self.reset()

    def reset(self):
        self.tick = 0

    def __call__(self, obs, history):
        if self.tick % WINDOW == 0:
            self.correction = self.actor(obs)[0].numpy()
        self.tick += 1
        return corrected_action(self.shooter, obs, history, self.correction)


def step_window(env, shooter, obs, history, correction, blend_seconds=0.):
    total = 0.
    for tick in range(WINDOW):
        with torch.inference_mode():
            raw = corrected_action(shooter, torch.from_numpy(obs[None]),
                                   torch.from_numpy(history[None]), correction)[0].numpy()
        if blend_seconds:
            blend = min(1., float(env.env.player.data.time)/blend_seconds)
            raw = (1.-blend)*env.frame['actions'] + blend*raw
        obs, _, reward, terminal, truncated, meta = env.step(raw)
        history = np.concatenate((obs[None], history[:-1]))
        total += .99**tick * reward
        if terminal or truncated:
            break
    return obs, history, total, terminal, truncated, meta, tick+1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-bank', required=True, type=Path)
    parser.add_argument('--validation-bank', required=True, type=Path)
    parser.add_argument('--test-bank', type=Path)
    parser.add_argument('--prior-correction', type=Path, help='Existing DDPG correction to include in held-out testing')
    parser.add_argument('--init-correction', type=Path, help='Warm-start the actor from an existing shot correction')
    parser.add_argument('--actor-lr', type=float, default=1e-5)
    parser.add_argument('--anchor-weight', type=float, default=0.,
                        help='Penalty on action changes from the initialized actor')
    parser.add_argument('--aim-weight', type=float, default=0.,
                        help='Training-only reward weight for the first confirmed shot toward the goal mouth')
    parser.add_argument('--device', default='cpu', help='Device for trainable actor and critic; MuJoCo remains on CPU')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--shooter', default=SHOT, type=Path)
    parser.add_argument('--decisions', type=int, default=900)
    args = parser.parse_args()
    if args.decisions < 128:
        parser.error('At least 128 decisions are required')
    if args.prior_correction is not None and args.test_bank is None:
        parser.error('--prior-correction requires --test-bank')
    if not math.isfinite(args.actor_lr) or args.actor_lr <= 0:
        parser.error('--actor-lr must be positive and finite')
    if not math.isfinite(args.anchor_weight) or args.anchor_weight < 0:
        parser.error('--anchor-weight must be finite and nonnegative')
    if not math.isfinite(args.aim_weight) or args.aim_weight < 0:
        parser.error('--aim-weight must be finite and nonnegative')
    if args.anchor_weight and args.init_correction is None:
        parser.error('--anchor-weight requires --init-correction')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    train_meta, train = load_bank(args.train_bank)
    valid_meta, valid = load_bank(args.validation_bank)
    test_meta, test = load_bank(args.test_bank) if args.test_bank else ({}, [])
    source_sets = [{int(row['source_seed']) for row in split} for split in (train, valid, test)]
    if sum(map(len, source_sets)) != len(set.union(*source_sets)):
        raise ValueError('Training, validation or test trajectory seeds overlap')
    blend_seconds = train_meta.get('handoff_blend_seconds', 0.)
    if any(meta.get('handoff_blend_seconds', 0.) != blend_seconds
           for meta in ([valid_meta, test_meta] if test else [valid_meta])):
        raise ValueError('Shot handoff blend differs between state banks')
    env = ShootingEnv(42, train, seconds=8, aim_weight=args.aim_weight)
    val = ShootingEnv(43, valid, seconds=8)
    shooter = ActorCritic(env.env.player.cfg)
    shooter.load_state_dict(torch.load(args.shooter, map_location='cpu', weights_only=True)['model'])
    shooter.eval().requires_grad_(False)
    with args.shooter.open('rb') as stream:
        shooter_hash = hashlib.file_digest(stream, 'sha256').hexdigest()

    def read_correction(path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('format') != FORMAT or state.get('shooter_sha256') != shooter_hash:
            raise ValueError(f'Correction does not match the base shooter: {path}')
        return state

    initial = read_correction(args.init_correction) if args.init_correction else None
    prior = read_correction(args.prior_correction) if args.prior_correction else None
    actor = actor_model().to(device)
    if initial is not None:
        actor.load_state_dict(initial['actor'])
    anchor = copy.deepcopy(actor).requires_grad_(False) if args.anchor_weight else None
    critic = nn.Sequential(nn.Linear(81, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1)).to(device)
    target_actor, target_critic = (copy.deepcopy(model).requires_grad_(False) for model in (actor, critic))
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    args.output.mkdir(parents=True)

    def save(name, i):
        torch.save(dict(format=FORMAT, actor=actor.state_dict(), decision=i,
                        shooter_sha256=shooter_hash), args.output/name)

    def evaluate_bank(environment, correction_model):
        rows = []
        indices = {int(row['source_seed']): i for i, row in enumerate(environment.frames)}
        for seed, index in indices.items():
            obs, _, hist = environment.reset(index)
            score = 0.
            while True:
                with torch.no_grad():
                    correction = correction_model(torch.from_numpy(obs).to(device)).cpu().numpy()
                obs, hist, reward, terminal, truncated, meta, _ = step_window(
                    environment, shooter, obs, hist, correction, blend_seconds)
                score += reward
                if terminal or truncated:
                    rows.append(dict(frame=index, source_seed=seed, score=score,
                                     result=meta['termination'], success=meta['task_success'],
                                     confirmed_kicks=meta['new_confirmed_kicks']))
                    break
        return rows

    def evaluate(i):
        rows = evaluate_bank(val, actor)
        (args.output/f'validation-{i}.json').write_text(json.dumps(rows, indent=2))
        score = sum(row['success'] for row in rows), float(np.mean([row['score'] for row in rows]))
        print('shot DDPG', i, score, flush=True)
        return score

    best = evaluate(0)
    save('best.pt', 0)
    obs, _, history = env.reset()
    replay = []
    control_steps = 0
    for i in range(1, args.decisions+1):
        with torch.no_grad():
            correction = actor(torch.from_numpy(obs).to(device)).cpu().numpy()
        action = np.clip(correction+rng.normal(0., .20, 2), -1., 1.)
        following, history, reward, terminal, truncated, _, steps = step_window(
            env, shooter, obs, history, action, blend_seconds)
        replay.append((obs, action, reward, following, 0. if terminal else .99**steps))
        control_steps += steps
        obs = following
        if terminal or truncated:
            obs, _, history = env.reset()
        if len(replay) >= 128:
            batch = [replay[j] for j in rng.integers(len(replay), size=64)]
            s, a, rewards, ns, discount = [torch.as_tensor(np.asarray(column), dtype=torch.float32, device=device)
                                            for column in zip(*batch)]
            with torch.no_grad():
                target = rewards + discount*target_critic(torch.cat((ns, target_actor(ns)), -1)).flatten()
            loss = smooth_l1_loss(critic(torch.cat((s, a), -1)).flatten(), target)
            critic_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            critic_opt.step()
            critic.requires_grad_(False)
            actor_opt.zero_grad(set_to_none=True)
            proposal = actor(s)
            actor_loss = -critic(torch.cat((s, proposal), -1)).mean()
            if anchor is not None:
                actor_loss = actor_loss + args.anchor_weight * (proposal-anchor(s)).square().mean()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            actor_opt.step()
            critic.requires_grad_(True)
            with torch.no_grad():
                for delayed, online in ((target_actor, actor), (target_critic, critic)):
                    for p, q in zip(delayed.parameters(), online.parameters()):
                        p.lerp_(q, .01)
        if i % 300 == 0 or i == args.decisions:
            score = evaluate(i)
            if score > best:
                best = score
                save('best.pt', i)
    save('last.pt', args.decisions)
    selected = torch.load(args.output/'best.pt', map_location='cpu', weights_only=True)
    (args.output/'summary.json').write_text(json.dumps(dict(
        best_validation=best, control_steps=control_steps, decisions=args.decisions,
        train_bank=str(args.train_bank), validation_bank=str(args.validation_bank),
        shooter=str(args.shooter), shooter_sha256=shooter_hash, window_steps=WINDOW, seed=42,
        handoff_blend_seconds=blend_seconds, selected_decision=selected['decision'],
        device=str(device), actor_lr=args.actor_lr, anchor_weight=args.anchor_weight, aim_weight=args.aim_weight,
        initialized_from=str(args.init_correction) if initial is not None else None,
    ), indent=2))
    if test:
        test_env = ShootingEnv(44, test, seconds=8)
        tuned = actor_model().to(device).eval()
        tuned.load_state_dict(selected['actor'])
        methods = {'frozen_ppo': actor_model().to(device).eval(), 'receive_trained_ddpg': tuned}
        if prior is not None:
            methods['prior_ddpg'] = actor_model().to(device).eval()
            methods['prior_ddpg'].load_state_dict(prior['actor'])
        reports = {name: evaluate_bank(test_env, model) for name, model in methods.items()}
        (args.output/'test_comparison.json').write_text(json.dumps(reports, indent=2))
        for name, rows in reports.items():
            print(name, sum(r['success'] for r in rows), '/', len(rows), flush=True)


if __name__ == '__main__':
    main()
