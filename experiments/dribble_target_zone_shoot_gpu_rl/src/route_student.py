"""Deployable 100%-onboard RouteStudent policy for Dribble to Target Zone and Shoot.

Author: Zhu Ruijie (MC65809)
Architecture: Multi-scale pooled 50x79 history -> 16x79 = 1264
              (8 raw frames [0:8], 6x3-frame means [8:26], 2x12-frame means [26:50])
              -> Linear(256) -> LayerNorm -> SiLU -> Linear(192) -> SiLU
              -> Linear(128) -> SiLU -> Linear(22)  (401,238 parameters, ~1.54 MB float32)
Inputs: Full 50-frame (1.00 s at 50 Hz, newest-first) unmodified official onboard sensor
        buffer (native 25-degree camera with 0.75 m blind zone, ~0.12 s delay, Gaussian
        noise, and 10% dropout; zero privileged ground truth at inference).
Outputs: 22D normalized Q1 joint target actions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


FULL_HISTORY_FRAMES = 50
POOLED_FRAMES = 16
OBS_DIM = 79
INPUT_DIM = POOLED_FRAMES * OBS_DIM  # 1264
ACTION_DIM = 22


def pool_history_50x79(history: torch.Tensor) -> torch.Tensor:
    """Compress (B, 50, 79) newest-first history into (B, 1264) multi-scale features:
    - frames [0:8]   -> 8 raw frames (0.00-0.16 s at 50 Hz)
    - frames [8:26]  -> 6 x 3-frame means (0.16-0.52 s)
    - frames [26:50] -> 2 x 12-frame means (0.52-1.00 s, spanning the 0.75 m blind zone)
    """
    if history.ndim == 2 and history.shape == (FULL_HISTORY_FRAMES, OBS_DIM):
        history = history.unsqueeze(0)
    if history.ndim == 3 and history.shape[1] == FULL_HISTORY_FRAMES and history.shape[2] == OBS_DIM:
        bsz = history.shape[0]
        recent = history[:, :8, :]
        mid = history[:, 8:26, :].reshape(bsz, 6, 3, OBS_DIM).mean(dim=2)
        far = history[:, 26:50, :].reshape(bsz, 2, 12, OBS_DIM).mean(dim=2)
        return torch.cat((recent, mid, far), dim=1).reshape(bsz, INPUT_DIM)
    if history.ndim == 3 and history.shape[1] == POOLED_FRAMES and history.shape[2] == OBS_DIM:
        return history.reshape(history.shape[0], INPUT_DIM)
    if history.ndim == 2 and history.shape == (POOLED_FRAMES, OBS_DIM):
        return history.reshape(1, INPUT_DIM)
    if history.ndim == 2 and history.shape[-1] == INPUT_DIM:
        return history
    raise ValueError(f"Unsupported RouteStudent input shape: {tuple(history.shape)}")


class RouteStudent(nn.Module):
    """Single-network deployable actor for Dribble to Target Zone and Shoot (V2 & V3 Power-Stop)."""

    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(INPUT_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, ACTION_DIM),
        )

    def forward(self, history_50x79: torch.Tensor) -> torch.Tensor:
        """Accept (B, 50, 79), (50, 79), pre-pooled (B, 16, 79), or flattened (B, 1264)."""
        return self.actor(pool_history_50x79(history_50x79))

    @torch.inference_mode()
    def act_numpy(self, history_50x79: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(history_50x79, dtype=np.float32))
        return self.forward(x)[0].cpu().numpy()


class StudentControl:
    """Stateful 50-frame newest-first history driver for native closed-loop evaluation."""

    def __init__(self, actor: RouteStudent) -> None:
        self.actor = actor
        self.history: np.ndarray | None = None

    def action(self, obs: np.ndarray) -> np.ndarray:
        frame = np.asarray(obs, dtype=np.float32)
        if self.history is None:
            self.history = np.repeat(frame[None], FULL_HISTORY_FRAMES, axis=0)
        else:
            self.history = np.concatenate((frame[None], self.history[:-1]), axis=0)
        return self.actor.act_numpy(self.history)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_route_student(checkpoint_path: str | Path, device: str = "cpu") -> Tuple[RouteStudent, dict]:
    """Load frozen RouteStudent checkpoint (V2 or V3 Power-Stop) and return (eval_model, metadata)."""
    ckpt_path = Path(checkpoint_path)
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    if saved.get("architecture") != "RouteStudent":
        raise ValueError(f"Expected RouteStudent checkpoint, got {saved.get('architecture')!r}")
    model = RouteStudent().to(device)
    model.load_state_dict(saved["actor"], strict=True)
    model.eval()
    meta = {
        "checkpoint": str(ckpt_path),
        "sha256": file_sha256(ckpt_path),
        "format": saved.get("format"),
        "step": saved.get("step"),
        "train_seed": saved.get("train_seed"),
        "vision_assistance": saved.get("vision_assistance"),
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    return model, meta
