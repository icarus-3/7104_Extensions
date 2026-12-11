"""Train and load a sensor-only Q1 motor policy without importing the simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Student(nn.Module):
    def __init__(self, history=5, body_dim=50, harmonics=96):
        super().__init__()
        self.register_buffer("body_mean", torch.zeros(body_dim))
        self.register_buffer("body_scale", torch.ones(body_dim))
        self.register_buffer("action_mean", torch.zeros(22))
        self.register_buffer("action_scale", torch.ones(22))
        self.register_buffer("action_min", torch.full((22,), -10.))
        self.register_buffer("action_max", torch.full((22,), 10.))
        self.register_buffer("frequencies", 2 * torch.pi * torch.arange(1, harmonics + 1) / 16.)
        self.vision = nn.Sequential(nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                                    nn.Flatten(), nn.Linear(512, 80), nn.SiLU())
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(history * body_dim, 128), nn.SiLU(),
                                     nn.Linear(128, 96), nn.SiLU())
        self.motor = nn.Sequential(nn.Linear(176 + 2 * harmonics, 256), nn.SiLU(),
                                   nn.Linear(256, 160), nn.SiLU(), nn.Linear(160, 22))

    def forward(self, seconds, body, rgb):
        phase = seconds[:, None] * self.frequencies
        phase = torch.cat((phase.sin(), phase.cos()), dim=-1)
        proprio = self.encoder(((body - self.body_mean) / self.body_scale).clamp(-8., 8.))
        vision = self.vision(rgb.permute(0, 3, 1, 2).float() / 255. - .5)
        return self.motor(torch.cat((phase, proprio, vision), dim=-1))

    @torch.inference_mode()
    def act(self, seconds, body, rgb):
        device = self.frequencies.device
        standardized = self(torch.tensor([seconds], dtype=torch.float32, device=device),
                            torch.as_tensor(body, dtype=torch.float32, device=device)[None],
                            torch.as_tensor(rgb, dtype=torch.uint8, device=device)[None])[0]
        return (standardized * self.action_scale + self.action_mean).clamp(
            self.action_min, self.action_max).cpu().numpy()


def load_student(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["format"] != "q1-dsp-sensor-bc-v1":
        raise ValueError("Unexpected DSP weights format")
    student = Student(**saved["model_args"]).to(device)
    student.load_state_dict(saved["model"], strict=True)
    return student.eval()


def labeled_episodes(directory):
    index = directory / "index.json"
    if index.exists():
        records = json.loads(index.read_text())
        return [directory / row["file"] for row in records]
    if (directory / "nominal.npz").is_file():
        return [directory / "nominal.npz"]
    raise FileNotFoundError(index)


def load_labels(paths):
    columns = {"seconds": [], "body": [], "rgb": [], "actions": []}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            action = data["motor_actions"]
            if not len(action) or action.shape[1:] != (22,):
                raise ValueError(f"Unexpected motor labels in {path}")
            # Retain the causal prefix on departures that end in fall or illegal contact.
            illegal = np.flatnonzero(data["physical"][:, 6:9].any(axis=1))
            end = len(action) if not len(illegal) else int(illegal[0] // 10) + 1
            columns["body"].append(data["body"][:end])
            columns["rgb"].append(data["rgb"][:end])
            columns["actions"].append(action[:end].astype(np.float32))
            columns["seconds"].append(np.arange(end, dtype=np.float32) * .02)
    return {name: torch.from_numpy(np.concatenate(parts)) for name, parts in columns.items()}


def train(args):
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    paths = labeled_episodes(args.data)
    holdout = [path for path in paths if path.stem in args.holdout]
    train_paths = [path for path in paths if path not in holdout]
    data = {k: v.to(args.device) for k, v in load_labels(train_paths).items()}
    validation = ({k: v.to(args.device) for k, v in load_labels(holdout).items()}
                  if holdout else None)
    model_args = dict(history=data["body"].shape[1], body_dim=data["body"].shape[2])
    model = Student(**model_args).to(args.device)
    actions = data["actions"]
    body = data["body"]
    with torch.no_grad():
        model.body_mean.copy_(body.mean(dim=(0, 1)))
        model.body_scale.copy_(body.std(dim=(0, 1)).clamp_min(.025))
        model.action_mean.copy_(actions.mean(dim=0))
        model.action_scale.copy_(actions.std(dim=0).clamp_min(.06))
        model.action_min.copy_(actions.amin(dim=0) - .24)
        model.action_max.copy_(actions.amax(dim=0) + .24)
    target = (actions - model.action_mean) / model.action_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=2e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.00006)
    audit = dict(format="q1-dsp-sensor-bc-v1", device=args.device, seed=args.seed,
                 train_episodes=[str(path) for path in train_paths],
                 held_out_episodes=[str(path) for path in holdout], frames=len(actions), labels=[])
    for update in range(1, args.updates + 1):
        idx = torch.randint(len(actions), (args.batch,), device=args.device)
        pred = model(data["seconds"][idx], body[idx], data["rgb"][idx])
        error = pred - target[idx]
        loss = error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        scheduler.step()
        if update in (1, args.updates) or update % 250 == 0:
            row = dict(update=update, batch_rmse=float((error.detach() * model.action_scale).square().mean().sqrt()))
            if validation is not None:
                with torch.inference_mode():
                    valid = model(validation["seconds"], validation["body"], validation["rgb"])
                    error_valid = valid * model.action_scale + model.action_mean - validation["actions"]
                    row["held_out_rmse"] = float(error_valid.square().mean().sqrt())
            audit["labels"].append(row)
            print(json.dumps(row), flush=True)
    torch.save(dict(format=audit["format"], model_args=model_args, model=model.state_dict()), args.out / "student.pt")
    (args.out / "fit.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=3500)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--holdout", action="append", default=[])
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
