"""Stage 2 Deployable Phase-Free Onboard Visual-Inertial Student Network.

100% deployable onboard inputs ONLY:
  - obs.body: (5, 50) onboard joint pos/vel + pelvis gravity + pelvis gyro
  - obs.rgb:  (32, 32, 3) uint8 onboard policy_camera refreshed at 25 Hz (CAMERA_INTERVAL=2)
  - prev_action: (22,)
  - onboard gyro-integrated relative yaw (cos, sin)

ZERO simulator ground truth, ZERO rgb_ref[k], ZERO fixed nominal clock k!
Uses CoordConv + 25 Hz Optical Flow + Dual-Scale Spatial Soft-Argmax + 2-Layer 512-dim
Causal Residual GRU + 33-dim Privileged Local-Frame Auxiliary State Estimator.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from amp_bank import DEFAULT_DOF_POS
from course_constants import ACTION_SCALE, HISTORY_LEN

C_DEFAULT = (2.0 * DEFAULT_DOF_POS).astype(np.float64)


class SpatialSoftArgmax2d(nn.Module):
    """Differentiable keypoint (x, y) + presence logit extractor over feature maps."""

    def __init__(self, in_ch: int, num_kp: int, h: int, w: int):
        super().__init__()
        self.head = nn.Conv2d(in_ch, num_kp, kernel_size=1)
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 1, h * w))
        self.register_buffer("gy", gy.reshape(1, 1, h * w))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W)
        logits = self.head(feat).flatten(2)  # (B, K, HW)
        probs = F.softmax(logits, dim=-1)
        ex = (probs * self.gx).sum(dim=-1)
        ey = (probs * self.gy).sum(dim=-1)
        # Log-sum-exp presence strength (normalized)
        pres = torch.tanh(0.25 * logits.amax(dim=-1))
        return torch.cat([ex, ey, pres], dim=-1)  # (B, 3*K)


class CoordFlowVisionEncoder(nn.Module):
    """25 Hz 32x32 RGB + Optical Flow + CoordConv -> Dual-Scale Spatial Soft-Argmax + Pool."""

    def __init__(self, out_dim: int = 192):
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, 32)
        xs = torch.linspace(-1.0, 1.0, 32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord", torch.stack([gx, gy], dim=0).unsqueeze(0))  # (1, 2, 32, 32)

        self.stem = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.kp16 = SpatialSoftArgmax2d(64, num_kp=16, h=16, w=16)  # 48

        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
        )
        self.kp8 = SpatialSoftArgmax2d(96, num_kp=16, h=8, w=8)  # 48

        self.proj = nn.Sequential(
            nn.Linear(48 + 48 + 96 * 2, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, rgb: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        # rgb, flow: (B, 3, 32, 32) in [0, 1] and [-1, 1]
        B = rgb.shape[0]
        coord = self.coord.expand(B, -1, -1, -1)
        x = torch.cat([rgb, flow, coord], dim=1)
        f16 = self.stem(x)
        k16 = self.kp16(f16)
        f8 = self.stage2(f16)
        k8 = self.kp8(f8)
        g_avg = f8.mean(dim=(2, 3))
        g_max = f8.amax(dim=(2, 3))
        return self.proj(torch.cat([k16, k8, g_avg, g_max], dim=-1))


class VisualInertialSlalomNet(nn.Module):
    """Phase-free Visual-Inertial Recurrent Policy with Auxiliary 33-dim State Estimator."""

    PROPRIO_FLAT_DIM = HISTORY_LEN * 50  # 250
    INERTIAL_EXTRA_DIM = 22 + 3          # prev_action(22) + [cos_yaw, sin_yaw, cam_fresh](3) = 25
    PROP_IN_DIM = PROPRIO_FLAT_DIM + INERTIAL_EXTRA_DIM  # 275
    TASK_AUX_DIM = 33
    ACT_DIM = 22

    def __init__(self, vis_dim: int = 192, prop_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.vis_dim = vis_dim
        self.hidden_dim = hidden_dim

        self.vision = CoordFlowVisionEncoder(out_dim=vis_dim)
        self.prop_enc = nn.Sequential(
            nn.Linear(self.PROP_IN_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, prop_dim),
            nn.LayerNorm(prop_dim),
            nn.SiLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=vis_dim + prop_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
        )
        self.gru_norm = nn.LayerNorm(hidden_dim)

        # Predicts exact 33-dim teacher local task state (0..27 reg, 27..31 stage logits, 31..33 bin logits)
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, self.TASK_AUX_DIM),
        )

        # Action head fuses recurrent belief + instant proprio + estimated local task state
        self.act_head = nn.Sequential(
            nn.Linear(hidden_dim + prop_dim + self.TASK_AUX_DIM, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, self.ACT_DIM),
        )

    def _decode_aux_for_policy(self, aux_raw: torch.Tensor) -> torch.Tensor:
        """Convert raw aux logits into clean probability features matching teacher task_obs."""
        cont = aux_raw[..., :27]
        stage_p = F.softmax(aux_raw[..., 27:31], dim=-1)
        bins_p = torch.sigmoid(aux_raw[..., 31:33])
        return torch.cat([cont, stage_p, bins_p], dim=-1)

    def forward_sequence(
        self,
        rgb_25hz: torch.Tensor,      # (B, Tc, 3, 32, 32) float32 in [0, 1] (unique camera frames)
        prop_seq: torch.Tensor,      # (B, T, 275)
        cam_idx: torch.Tensor,       # (T,) long index mapping tick t -> unique camera frame idx
        h0: torch.Tensor | None = None,
    ):
        """Fast 25 Hz-cached full-sequence forward for training."""
        B, Tc, C, H, W = rgb_25hz.shape
        T = prop_seq.shape[1]

        # 25 Hz optical flow: frame[c] - frame[max(c-1, 0)]
        prev_rgb = torch.cat([rgb_25hz[:, :1], rgb_25hz[:, :-1]], dim=1)
        flow_25hz = rgb_25hz - prev_rgb

        vis_25hz = self.vision(
            rgb_25hz.reshape(B * Tc, C, H, W),
            flow_25hz.reshape(B * Tc, C, H, W),
        ).reshape(B, Tc, self.vis_dim)

        # Gather cached 25 Hz visual features to 50 Hz ticks (ZERO duplicate CNN work!)
        vis_seq = vis_25hz[:, cam_idx, :]  # (B, T, vis_dim)
        prop_emb = self.prop_enc(prop_seq)  # (B, T, prop_dim)

        gru_in = torch.cat([vis_seq, prop_emb], dim=-1)
        gru_out, hn = self.gru(gru_in, h0)
        h = self.gru_norm(gru_out)

        aux_raw = self.aux_head(h)
        aux_clean = self._decode_aux_for_policy(aux_raw)
        act = self.act_head(torch.cat([h, prop_emb, aux_clean], dim=-1))
        return act, aux_raw, hn

    @torch.no_grad()
    def step_online(
        self,
        rgb_u8: np.ndarray | None,
        prev_rgb_u8: np.ndarray | None,
        cached_vis: torch.Tensor | None,
        prop_in: torch.Tensor,       # (1, 275)
        h: torch.Tensor | None,
        device: torch.device,
    ):
        """Single-tick online inference with automatic 25 Hz CNN caching."""
        if rgb_u8 is not None or cached_vis is None:
            r = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            pr = r if prev_rgb_u8 is None else torch.from_numpy(prev_rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            vis = self.vision(r, r - pr)  # (1, vis_dim)
        else:
            vis = cached_vis

        prop_emb = self.prop_enc(prop_in.to(device))  # (1, prop_dim)
        gru_in = torch.cat([vis, prop_emb], dim=-1).unsqueeze(1)  # (1, 1, D)
        gru_out, hn = self.gru(gru_in, h)
        h_norm = self.gru_norm(gru_out.squeeze(1))
        aux_raw = self.aux_head(h_norm)
        aux_clean = self._decode_aux_for_policy(aux_raw)
        act = self.act_head(torch.cat([h_norm, prop_emb, aux_clean], dim=-1))
        return act.squeeze(0), aux_clean.squeeze(0), vis, hn


def body_history_to_proprio(body_hist_5x50: np.ndarray) -> np.ndarray:
    """Convert raw src/sim.py obs.body (5, 50) to normalized teacher-compatible proprio (250,).

    obs.body layout from src/sim.py:
      [0:22]  q_dof
      [22:44] dq_dof
      [44:47] proj_g (-R[2,:])
      [47:50] base_ang_vel
    """
    out = np.empty_like(body_hist_5x50, dtype=np.float32)
    out[:, 0:22] = body_hist_5x50[:, 0:22] - DEFAULT_DOF_POS[None, :]
    out[:, 22:44] = body_hist_5x50[:, 22:44] * 0.1
    out[:, 44:47] = body_hist_5x50[:, 44:47]
    out[:, 47:50] = body_hist_5x50[:, 47:50] * 0.25
    return out.reshape(-1)


class DeployableVisionController:
    """100% onboard deployable controller plugging directly into src/sim.py episode()."""

    def __init__(self, model: VisualInertialSlalomNet, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        self.h = None
        self.cached_vis = None
        self.prev_rgb = None
        self.prev_act = None
        self.rel_yaw = 0.0

    def __call__(self, tick: int, obs) -> np.ndarray:
        if tick == 0 or self.prev_act is None:
            self.reset()
            q0 = obs.body[-1, 0:22]
            self.prev_act = np.clip((q0 - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)
        else:
            # Purely onboard gyro-z yaw integration (zero simulator GT!)
            wz = float(obs.body[-1, 49])
            self.rel_yaw += 0.02 * wz

        cam_fresh = (tick % 2 == 0)
        prop_flat = body_history_to_proprio(obs.body)
        extra = np.array([math.cos(self.rel_yaw), math.sin(self.rel_yaw), 1.0 if cam_fresh else 0.0], dtype=np.float32)
        prop_in = torch.from_numpy(np.concatenate([prop_flat, self.prev_act, extra], axis=0)).unsqueeze(0)

        rgb_arg = obs.rgb if cam_fresh else None
        act_t, _, vis, hn = self.model.step_online(rgb_arg, self.prev_rgb, self.cached_vis, prop_in, self.h, self.device)
        if cam_fresh:
            self.prev_rgb = obs.rgb.copy()
            self.cached_vis = vis
        self.h = hn
        act = np.clip(act_t.cpu().numpy(), -4.0, 4.0).astype(np.float32)
        self.prev_act = act
        return C_DEFAULT + act.astype(np.float64)
