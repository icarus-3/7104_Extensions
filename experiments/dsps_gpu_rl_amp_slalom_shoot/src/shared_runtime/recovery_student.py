"""Causal support estimator and residual policy distilled from verified teacher rollouts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
PREVIOUS = LAB / "runs/push-fixed-02"
WEIGHTS = PREVIOUS / "push-student/student.npz"
NOMINAL = PREVIOUS / "impulse-ball-452-neg/0x-student-01.npz"
sys.path.insert(0, str(LAB / "src"))
from push_student import PushStudent

PHASE_BOUND = .34
LEG_BOUND = .22
PHASE_LEAK = .91
ACCEL_SCALE = (.80, .80, 1.20)
SCALE = np.r_[np.full(22, .037), np.full(22, .70), np.full(3, .055),
              np.full(3, .45), ACCEL_SCALE].astype(np.float32)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(53))
        self.register_buffer("scale", torch.tensor(SCALE))
        self.features = nn.Sequential(nn.Conv1d(106, 56, 3), nn.SiLU(),
                                      nn.Conv1d(56, 56, 3), nn.SiLU(), nn.Flatten())
        self.support = nn.Linear(56, 2)
        self.motor = nn.Sequential(nn.Linear(58, 64), nn.Tanh(), nn.Linear(64, 13))
        nn.init.zeros_(self.motor[-1].weight)
        nn.init.zeros_(self.motor[-1].bias)

    def forward(self, body, expected):
        anchors = torch.cat((body, expected), dim=0)
        baseline = torch.cat((expected, expected), dim=0)
        raw = ((anchors - self.mean) / self.scale).clip(-12., 12.)
        delta = ((anchors - baseline) / self.scale).clip(-7., 7.)
        feat = self.features(torch.cat((raw, delta), dim=-1).transpose(1, 2))
        contact = self.support(feat)
        command = self.motor(torch.cat((feat, contact.sigmoid()), dim=-1))
        actual, nominal = command.chunk(2)
        residual = (actual - nominal).tanh()
        return residual[:, 0] * PHASE_BOUND, residual[:, 1:] * LEG_BOUND, contact.chunk(2)[0]


class RecoveryStudent:
    """Only the 5×53 encoder/IMU history enters act at runtime."""

    def __init__(self, path, *, gain=1., old=None):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["format"] != "dsp-proprioceptive-recovery-v1" or saved["old_sha256"] != sha256(WEIGHTS):
            raise ValueError("The recovery checkpoint needs its registered base student")
        self.old = PushStudent(WEIGHTS) if old is None else old
        self.model = Residual().eval()
        self.model.load_state_dict(saved["weights"], strict=True)
        self.gain = gain
        self.reset()

    def reset(self):
        self.old.reset()
        self.phase_offset = 0.
        self.last_base = None
        self.last_support = np.zeros(2)

    @torch.inference_mode()
    def act(self, body):
        k = min(self.old.phase, len(self.old.motor) - 1)
        b = torch.as_tensor(body, dtype=torch.float32)[None]
        expected = torch.from_numpy(self.old.body_ref[k:k + 1])
        step, legs, support = self.model(b, expected)
        self.last_support = support[0].sigmoid().numpy()
        self.last_base = self.old.act(body)
        if self.phase_offset == 0. and np.array_equal(body, self.old.body_ref[k]):
            # Preserve the frozen motor command at the nominal sensor anchor bit for bit.
            return self.last_base.copy()
        self.phase_offset = float(np.clip(PHASE_LEAK * self.phase_offset + self.gain * float(step[0]), -2., 2.))
        phase = float(np.clip(k + self.phase_offset, 0., len(self.old.motor) - 1))
        when = int(phase)
        after = min(when + 1, len(self.old.motor) - 1)
        correction = self.old.motor[when] + (phase - when) * (self.old.motor[after] - self.old.motor[when]) - self.old.motor[k]
        target = self.last_base + correction
        target[:12] += (self.gain * legs[0].numpy()).clip(-LEG_BOUND, LEG_BOUND)
        return target


def teacher_labels(include_rounds):
    verified = {}
    for method in ("teacher", "beam", "feedback"):
        for path in sorted((EXP / method).glob("*/result.json")):
            row = read(path)
            if row["success"]:
                start = (row["best"]["start"] if method == "teacher" else row["plans"][0]["start"]
                         if method == "beam" else row["start"])
                verified[row["case"]] = dict(case=row["case"], stage=row["stage"], start=start,
                                             trace=str(path.parent / "fresh-replay.npz"), source=method)
    aggregate = list(verified.values())
    for number in include_rounds:
        log = EXP / f"dagger{number}" / "query-results.json"
        for row in read(log):
            if row["success"]:
                aggregate.append(dict(case=row["case"], stage=row["stage"], start=row["start"],
                                      trace=str(EXP / row["replay"]), source=f"dagger{number}"))
    if not aggregate:
        raise RuntimeError("No teacher rollout has a verified full DSP pass; training is gated")
    return aggregate


def data(rows):
    with np.load(WEIGHTS, allow_pickle=False) as base:
        expected = base["body_ref"]
    with np.load(NOMINAL, allow_pickle=False) as source:
        contacts = source["physical"][:, 9:11].reshape(-1, 10, 2).mean(axis=1)
    keep = dict(body=[], ref=[], phase=[], legs=[], support=[], case_weight=[])
    for row in rows:
        with np.load(row["trace"], allow_pickle=False) as t:
            body = t["body"]
            raw = t["physical"]
            at = row["start"]
            # Keep teacher controls through the time both actors have crossed the finish plane.
            joint = np.minimum(raw[:, 13], raw[:, 1]); target = float(t["route_xy"][-1, 0])
            crossings = np.flatnonzero(joint >= target)
            end = min(len(body), int(crossings[0] // 10 + 2)) if len(crossings) else len(body)
            if end <= at:
                raise ValueError(f"Empty verified training window {row['case']}")
            phase = t["phase_delta"]
            change = phase - PHASE_LEAK * np.r_[0., phase[:-1]]
            keep["body"].append(body[at:end])
            keep["ref"].append(expected[at:end])
            keep["phase"].append(change[at:end].clip(-PHASE_BOUND, PHASE_BOUND))
            keep["legs"].append(t["legs_delta"][at:end].clip(-LEG_BOUND, LEG_BOUND))
            keep["support"].append(t["prior_support"][at:end])
            # Emphasize the first three recovering footfalls while retaining closed-loop tail labels.
            weight = np.ones(end - at)
            weight[:115] *= 1.8
            if row["source"].startswith("dagger"):
                weight *= 1.5
            keep["case_weight"].append(weight)
    nominal = dict(body=expected, ref=expected, phase=np.zeros(len(expected)),
                   legs=np.zeros((len(expected), 12)), support=np.vstack((np.zeros(2), contacts[:-1])))
    return {k: np.concatenate(v) for k, v in keep.items()}, nominal


def train(args):
    from recovery_io import write_json

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "fit.json").exists():
        raise FileExistsError(args.out / "fit.json")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    labels = teacher_labels(args.include_dagger)
    dev, nominal = data(labels)
    device = torch.device(args.device)
    gpu = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in dev.items()}
    clean = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in nominal.items()}
    model = Residual().to(device)
    if args.initialize:
        model.load_state_dict(torch.load(args.initialize, map_location=device, weights_only=True)["weights"], strict=True)
    else:
        model.mean.copy_(clean["body"].mean(dim=(0, 1)))
    optim = torch.optim.AdamW(model.parameters(), lr=.0011 if not args.initialize else .00048, weight_decay=.0002)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.updates, eta_min=.00007)
    loss_contact = nn.BCEWithLogitsLoss()
    history, checkpoints = [], []
    for i in range(1, args.updates + 1):
        a = torch.multinomial(gpu["case_weight"], 192, replacement=True)
        b = torch.randint(len(clean["body"]), (64,), device=device)
        batch = {key: torch.cat((gpu[key][a], clean[key][b])) for key in clean}
        phase, legs, support = model(batch["body"], batch["ref"])
        phase_error = (phase - batch["phase"]) / .18
        leg_error = (legs - batch["legs"]) / .085
        loss = .35 * phase_error.square().mean() + leg_error.square().mean() + .30 * loss_contact(support, batch["support"])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.6)
        optim.step()
        anneal.step()
        if i == 1 or i % 150 == 0 or i == args.updates:
            item = dict(step=i, loss=float(loss.detach()), nominal_action_max=float(legs[-64:].detach().abs().max()))
            print(item, flush=True)
            history.append(item)
        if i in {max(1, args.updates // 3), max(1, 2 * args.updates // 3), args.updates}:
            path = args.out / f"student-{i:05d}.pt"
            torch.save(dict(format="dsp-proprioceptive-recovery-v1", old_sha256=sha256(WEIGHTS),
                            weights=model.state_dict()), path)
            checkpoints.append(str(path.relative_to(EXP)))
    write_json(args.out / "fit.json", dict(label_rollouts=labels, supervised_frames=len(dev["body"]),
        unpushed_batch_fraction=.25, checkpoints=checkpoints, training_history=history, seed=args.seed,
        initialized_from=str(args.initialize) if args.initialize else None))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--updates", type=int, default=1300)
    cli.add_argument("--initialize", type=Path)
    cli.add_argument("--include-dagger", type=int, action="append", default=[])
    cli.add_argument("--seed", type=int, default=202612094)
    args = cli.parse_args()
    args.out = args.out.resolve()
    train(args)
