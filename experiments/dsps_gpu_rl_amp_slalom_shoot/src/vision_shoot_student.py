"""Stage 2 Deployable 100%-Onboard Visual-Inertial Student for Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold.

Inputs (100% onboard deployable ONLY):
  - obs.body (5, 50): joint pos/vel + pelvis gravity + pelvis gyro
  - obs.rgb  (32, 32, 3): 25 Hz policy_camera (CAMERA_INTERVAL=2)
  - prev_action (22) + onboard gyro-integrated relative yaw (cos, sin)
ZERO simulator GT, ZERO rgb_ref[k], ZERO fixed nominal clock k!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"))

from amp_bank import DEFAULT_DOF_POS
from course_constants import ACTION_SCALE, HISTORY_LEN
from vision_student import CoordFlowVisionEncoder, body_history_to_proprio, C_DEFAULT


class VisualInertialSlalomShootNet(nn.Module):
    """Phase-free Visual-Inertial Recurrent Policy with 38-dim Slalom+Goal Auxiliary Estimator."""

    PROPRIO_FLAT_DIM = HISTORY_LEN * 50  # 250
    INERTIAL_EXTRA_DIM = 22 + 3          # 25
    PROP_IN_DIM = 275
    TASK_AUX_DIM = 38                    # 33 slalom + [goal_r_loc(2), goal_b_loc(2), goal_scored(1)]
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

        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, self.TASK_AUX_DIM),
        )
        self.act_head = nn.Sequential(
            nn.Linear(hidden_dim + prop_dim + self.TASK_AUX_DIM, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, self.ACT_DIM),
        )

    def warm_start_from_phase3(self, phase3_ckpt: str | Path, device):
        """Copy 100% of trained CNN, Spatial Soft-Argmax, GRU, and overlapping aux/act heads!"""
        ck = torch.load(phase3_ckpt, map_location=device, weights_only=False)
        old_sd = ck["model"]
        new_sd = self.state_dict()
        with torch.no_grad():
            for k, v in old_sd.items():
                if k not in new_sd:
                    continue
                if new_sd[k].shape == v.shape:
                    new_sd[k].copy_(v)
                elif k == "aux_head.2.weight":      # (38, 256) <- (33, 256)
                    new_sd[k].zero_()
                    new_sd[k][:33].copy_(v)
                elif k == "aux_head.2.bias":        # (38,) <- (33,)
                    new_sd[k].zero_()
                    new_sd[k][:33].copy_(v)
                elif k == "act_head.0.weight":      # (512, 512+256+38) <- (512, 512+256+33)
                    new_sd[k].zero_()
                    new_sd[k][:, :v.shape[1]].copy_(v)
        self.load_state_dict(new_sd)
        print(f"[WarmStart Vision] Transferred Phase 3 vision student cleanly from {phase3_ckpt}", flush=True)

    def _decode_aux(self, aux_raw: torch.Tensor) -> torch.Tensor:
        cont1 = aux_raw[..., :27]
        stage_p = F.softmax(aux_raw[..., 27:31], dim=-1)
        bins_p = torch.sigmoid(aux_raw[..., 31:33])
        goal_cont = aux_raw[..., 33:37]
        goal_p = torch.sigmoid(aux_raw[..., 37:38])
        return torch.cat([cont1, stage_p, bins_p, goal_cont, goal_p], dim=-1)

    def forward_sequence(self, rgb_25hz: torch.Tensor, prop_seq: torch.Tensor, cam_idx: torch.Tensor, h0=None):
        B, Tc, C, H, W = rgb_25hz.shape
        prev_rgb = torch.cat([rgb_25hz[:, :1], rgb_25hz[:, :-1]], dim=1)
        vis_25hz = self.vision(
            rgb_25hz.reshape(B * Tc, C, H, W),
            (rgb_25hz - prev_rgb).reshape(B * Tc, C, H, W),
        ).reshape(B, Tc, self.vis_dim)
        vis_seq = vis_25hz[:, cam_idx, :]
        prop_emb = self.prop_enc(prop_seq)
        gru_out, hn = self.gru(torch.cat([vis_seq, prop_emb], dim=-1), h0)
        h = self.gru_norm(gru_out)
        aux_raw = self.aux_head(h)
        aux_clean = self._decode_aux(aux_raw)
        act = self.act_head(torch.cat([h, prop_emb, aux_clean], dim=-1))
        return act, aux_raw, hn

    @torch.no_grad()
    def step_online(self, rgb_u8, prev_rgb_u8, cached_vis, prop_in, h, device):
        if rgb_u8 is not None or cached_vis is None:
            r = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            pr = r if prev_rgb_u8 is None else torch.from_numpy(prev_rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            vis = self.vision(r, r - pr)
        else:
            vis = cached_vis
        prop_emb = self.prop_enc(prop_in.to(device))
        gru_out, hn = self.gru(torch.cat([vis, prop_emb], dim=-1).unsqueeze(1), h)
        h_norm = self.gru_norm(gru_out.squeeze(1))
        aux_raw = self.aux_head(h_norm)
        aux_clean = self._decode_aux(aux_raw)
        act = self.act_head(torch.cat([h_norm, prop_emb, aux_clean], dim=-1))
        return act.squeeze(0), aux_clean.squeeze(0), vis, hn


class DeployableVisionShootController:
    """100% onboard deployable controller for Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold."""

    def __init__(self, model: VisualInertialSlalomShootNet, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        self.h = None
        self.cached_vis = None
        self.prev_rgb = None
        self.prev_act = None
        self.rel_yaw = 0.0
        self.last_aux = None

    def __call__(self, tick: int, obs) -> np.ndarray:
        if tick == 0 or self.prev_act is None:
            self.reset()
            q0 = obs.body[-1, 0:22]
            self.prev_act = np.clip((q0 - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)
        else:
            self.rel_yaw += 0.02 * float(obs.body[-1, 49])

        cam_fresh = (tick % 2 == 0)
        prop_flat = body_history_to_proprio(obs.body)
        extra = np.array([math.cos(self.rel_yaw), math.sin(self.rel_yaw), 1.0 if cam_fresh else 0.0], dtype=np.float32)
        prop_in = torch.from_numpy(np.concatenate([prop_flat, self.prev_act, extra], axis=0)).unsqueeze(0)

        rgb_arg = obs.rgb if cam_fresh else None
        act_t, aux_t, vis, hn = self.model.step_online(rgb_arg, self.prev_rgb, self.cached_vis, prop_in, self.h, self.device)
        if cam_fresh:
            self.prev_rgb = obs.rgb.copy()
            self.cached_vis = vis
        self.h = hn
        self.last_aux = aux_t.cpu().numpy()
        act = np.clip(act_t.cpu().numpy(), -4.0, 4.0).astype(np.float32)
        self.prev_act = act
        return C_DEFAULT + act.astype(np.float64)
