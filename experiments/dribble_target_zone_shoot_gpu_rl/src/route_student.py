"""Deployable 100%-onboard RouteStudent policy for Controlled Target-Zone Entry & Frontal Shooting.

Author: Zhu Ruijie (MC65809)
Architecture: 16x79 = 1264 -> Linear(256) -> LayerNorm -> SiLU -> Linear(192) -> SiLU
              -> Linear(128) -> SiLU -> Linear(22)  (401,238 parameters, ~1.61 MB float32)
Inputs: Newest 16 consecutive frames (0.32 s at 50 Hz) of the unmodified official 50x79
        onboard sensor buffer (native 25-degree camera with 0.75 m blind zone, ~0.12 s
        delay, Gaussian noise, and 10% dropout; zero privileged ground truth at inference).
Outputs: 22D normalized Q1 joint target actions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


HISTORY_FRAMES = 16
OBS_DIM = 79
INPUT_DIM = HISTORY_FRAMES * OBS_DIM  # 1264
ACTION_DIM = 22


class RouteStudent(nn.Module):
    """Single-network deployable actor for target-zone dribble entry and frontal shooting."""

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
        """Accept either (B, 50, 79), (B, 16, 79), or flattened (B, 1264)."""
        if history_50x79.ndim == 3:
            x = history_50x79[:, :HISTORY_FRAMES, :].reshape(history_50x79.shape[0], INPUT_DIM)
        elif history_50x79.ndim == 2 and history_50x79.shape[-1] == OBS_DIM:
            x = history_50x79[:HISTORY_FRAMES, :].reshape(1, INPUT_DIM)
        else:
            x = history_50x79
        return self.actor(x)

    @torch.inference_mode()
    def act_numpy(self, history_50x79: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(
            np.ascontiguousarray(history_50x79[:HISTORY_FRAMES], dtype=np.float32)
        ).reshape(1, INPUT_DIM)
        return self.actor(x)[0].cpu().numpy()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_route_student(checkpoint_path: str | Path, device: str = "cpu") -> Tuple[RouteStudent, dict]:
    """Load frozen RouteStudent checkpoint and return (eval_model, metadata)."""
    ckpt_path = Path(checkpoint_path)
    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    if saved.get("architecture") != "RouteStudent":
        raise ValueError(f"Expected RouteStudent checkpoint, got {saved.get('architecture')!r}")
    model = RouteStudent().to(device)
    model.load_state_dict(saved["actor"])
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
