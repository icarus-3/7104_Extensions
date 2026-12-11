"""A learned neural navigator correction with an explicitly anchored motion prior."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from local_student import LocalStudent, VISION_DIM, correction_labels, features


class Residual(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.register_buffer("frequencies", 2 * torch.pi * torch.arange(1, 33) / 800.)
        self.joint_net = nn.Sequential(nn.Linear(input_size + 64, 192), nn.Tanh(),
                                       nn.Linear(192, 112), nn.Tanh(), nn.Linear(112, 22))

    def forward(self, tick, error):
        theta = tick[:, None] * self.frequencies
        phase = torch.cat((theta.sin(), theta.cos()), dim=-1)
        shape = torch.cat((phase, error), dim=-1)
        anchor = torch.cat((phase, torch.zeros_like(error)), dim=-1)
        return self.joint_net(shape) - self.joint_net(anchor)


class ResidualStudent(LocalStudent):
    def __init__(self, path, *, gain=1., body_only=False, observed_phase=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != "q1-dsp-anchored-residual-v1":
            raise ValueError("Unrecognized DSP residual student format")
        self.phase_motor = checkpoint["phase_motor"].numpy()
        self.phase_sensors = checkpoint["phase_sensors"].numpy()
        self.model = Residual(self.phase_sensors.shape[1]).eval()
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.gain = gain
        self.body_only = body_only
        self.observed_phase = observed_phase
        self.reset()

    @torch.inference_mode()
    def act(self, seconds, body, rgb):
        observed = features(body, rgb)
        phase = (self.estimate_phase(observed) if self.observed_phase
                 else np.clip(round(seconds * 50.), 0, len(self.phase_motor) - 1))
        tick = int(phase)
        error = (observed - self.phase_sensors[tick]).clip(-5., 5.)
        if self.body_only:
            error[-VISION_DIM:] = 0.
        residual = self.model(torch.tensor([tick], dtype=torch.float32),
                              torch.tensor(error[None], dtype=torch.float32))[0].numpy()
        return self.phase_motor[tick] + (self.gain * residual).clip(-.25, .25)


def train(args):
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    nominal, expected, dx, dy, ticks, proximity = correction_labels(
        args.data, args.extra_data, args.holdout, args.success_weight)
    x, target, phase, weights = [torch.as_tensor(a, device=args.device, dtype=torch.float32)
                                 for a in (dx, dy, ticks, proximity)]
    model = Residual(x.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.00004)
    metrics = []
    for step in range(1, args.updates + 1):
        index = torch.multinomial(weights, args.batch, replacement=True)
        error = model(phase[index], x[index]) - target[index]
        loss = error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step in (1, args.updates) or step % 400 == 0:
            report = {"step": step, "weighted_batch_action_rmse": float(loss.detach().sqrt())}
            metrics.append(report)
            print(report, flush=True)
    torch.save(dict(format="q1-dsp-anchored-residual-v1", model=model.state_dict(),
                    phase_motor=torch.from_numpy(nominal), phase_sensors=torch.from_numpy(expected)),
               args.out / "student.pt")
    (args.out / "fit.json").write_text(json.dumps(dict(active_frames=len(ticks), seed=args.seed,
        training_directories=[str(p) for p in (args.data, *args.extra_data)],
        held_out=args.holdout, success_weight=args.success_weight, history=metrics), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-data", type=Path, action="append", default=[])
    parser.add_argument("--holdout", action="append", default=[])
    parser.add_argument("--success-weight", type=float, default=4.)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261209)
    train(parser.parse_args())
