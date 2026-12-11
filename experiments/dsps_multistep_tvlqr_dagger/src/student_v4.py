"""v4: Dual-Scale Optical-Flow CoordConv Camera + Aux Visual Odometry + 4-Law Adaptive Post-Pole-3 LQG + 512-ResGRU + EMA."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from neon_io import FROZEN_RESIDUAL_CKPT, FROZEN_RESIDUAL_GAIN, OnboardSensors
from neon_student import LATENT_IDX, LATENT_SCALES
from neon_student_v2 import OnboardImuIntegrator
from push_imu import make_imu_runner
from push_student import PushStudent
from recovery_io import NOMINAL, WEIGHTS, pulse, read, sha256, write_json
from recovery_student import LEG_BOUND, SCALE, Residual as LegacyResidual
from referee_v2 import score_v2_from_trace
from sim import STEPS, episode

ACTION_CLIP_V4 = 0.55
# Normalization scales for 7-dim local_aux: [dp_ball_rel_local(3), dp_rob_xy_local(2), dv_ball_rel_local(2)]
LOCAL_AUX_SCALES = np.array([0.08, 0.08, 0.04, 0.06, 0.06, 0.25, 0.25], dtype=np.float32)


def prev_fresh_index(k):
    """Previous distinct 25 Hz onboard camera tick for tick k (CAMERA_INTERVAL=2)."""
    return max(0, (int(k) // 2) * 2 - 2)


class CoordFlowCameraEncoder(nn.Module):
    """Strict 32x32 @ 25Hz onboard RGB encoder with Dual-Scale Spatial Soft-Argmax + 25Hz Optical Flow."""

    def __init__(self, n_kp_fine=16, n_kp_coarse=20, global_dim=24):
        super().__init__()
        self.n_kp_fine = n_kp_fine
        self.n_kp_coarse = n_kp_coarse
        self.out_dim = (n_kp_fine + n_kp_coarse) * 3 + global_dim  # 132

        g32 = torch.linspace(-1.0, 1.0, 32)
        yy32, xx32 = torch.meshgrid(g32, g32, indexing="ij")
        self.register_buffer("coord32", torch.stack((xx32, yy32), dim=0)[None])
        self.register_buffer("grid_x32", xx32.reshape(1, 1, 1024))
        self.register_buffer("grid_y32", yy32.reshape(1, 1, 1024))

        g16 = torch.linspace(-1.0, 1.0, 16)
        yy16, xx16 = torch.meshgrid(g16, g16, indexing="ij")
        self.register_buffer("grid_x16", xx16.reshape(1, 1, 256))
        self.register_buffer("grid_y16", yy16.reshape(1, 1, 256))

        # Fine 32x32 stride-1 tower preserves sub-pixel centroid of 2-4px soccer ball!
        self.fine_conv = nn.Sequential(
            nn.Conv2d(14, 32, kernel_size=3, stride=1, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1), nn.SiLU(),
        )
        self.fine_kp = nn.Conv2d(32, n_kp_fine, kernel_size=1)

        # Coarse 16x16 tower captures poles, horizon, and ground stripes for visual odometry!
        self.coarse_conv = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.SiLU(),  # 16x16
            nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1), nn.SiLU(),  # 16x16
        )
        self.coarse_kp = nn.Conv2d(48, n_kp_coarse, kernel_size=1)

        self.glob_head = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, stride=2, padding=1), nn.SiLU(),  # 8x8
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),                              # 128
            nn.Linear(128, global_dim), nn.SiLU(),
        )
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(self, rgb_cur, rgb_ref, rgb_prev, rgb_ref_prev):
        lead = rgb_cur.shape[:-3]
        N = int(np.prod(lead))
        cur = rgb_cur.reshape(N, 32, 32, 3).permute(0, 3, 1, 2)
        ref = rgb_ref.reshape(N, 32, 32, 3).permute(0, 3, 1, 2)
        prv = rgb_prev.reshape(N, 32, 32, 3).permute(0, 3, 1, 2)
        rpr = rgb_ref_prev.reshape(N, 32, 32, 3).permute(0, 3, 1, 2)

        x_raw = cur / 255.0 - 0.5
        x_dif = ((cur - ref) / 48.0).clamp(-5.0, 5.0)
        flow_cur = cur - prv
        flow_ref = ref - rpr
        x_flow = (flow_cur / 48.0).clamp(-5.0, 5.0)
        x_dflow = ((flow_cur - flow_ref) / 48.0).clamp(-5.0, 5.0)
        coords = self.coord32.expand(N, -1, -1, -1)

        f32 = self.fine_conv(torch.cat((x_raw, x_dif, x_flow, x_dflow, coords), dim=1))
        lg32 = self.fine_kp(f32).reshape(N, self.n_kp_fine, 1024)
        at32 = F.softmax(lg32, dim=-1)
        ex32 = (at32 * self.grid_x32).sum(dim=-1)
        ey32 = (at32 * self.grid_y32).sum(dim=-1)
        pk32 = lg32.amax(dim=-1).tanh()

        f16 = self.coarse_conv(f32)
        lg16 = self.coarse_kp(f16).reshape(N, self.n_kp_coarse, 256)
        at16 = F.softmax(lg16, dim=-1)
        ex16 = (at16 * self.grid_x16).sum(dim=-1)
        ey16 = (at16 * self.grid_y16).sum(dim=-1)
        pk16 = lg16.amax(dim=-1).tanh()

        glob = self.glob_head(f16)
        feat = self.out_norm(torch.cat((ex32, ey32, pk32, ex16, ey16, pk16, glob), dim=-1))
        return feat.reshape(*lead, self.out_dim)


class NeonV4Net(nn.Module):
    """v4 zero-anchored causal neural-LQG with 4-law post-Pole-3 adaptive blending & dual-scale camera flow."""

    def __init__(self, *, use_camera=False, hidden_dim=512, n_layers=2, n_laws=4):
        super().__init__()
        self.use_camera = use_camera
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_laws = n_laws

        self.legacy = LegacyResidual()
        self.register_buffer("body_scale", torch.tensor(SCALE, dtype=torch.float32))
        self.register_buffer("latent_scale", torch.tensor(LATENT_SCALES, dtype=torch.float32))
        self.register_buffer("aux_scale", torch.tensor(LOCAL_AUX_SCALES, dtype=torch.float32))
        self.register_buffer("phase_freqs", 2.0 * torch.pi * torch.arange(1, 21, dtype=torch.float32) / 725.0)
        self.register_buffer("K_bank", torch.zeros(n_laws, 725, 22, 68, dtype=torch.float32))

        if use_camera:
            self.cam_enc = CoordFlowCameraEncoder(n_kp_fine=16, n_kp_coarse=20, global_dim=24)
            cam_dim = self.cam_enc.out_dim  # 132
            self.cam_aux_head = nn.Sequential(
                nn.Linear(cam_dim + 40, 128), nn.SiLU(),
                nn.Linear(128, 7),
            )
        else:
            self.cam_enc = None
            self.cam_aux_head = None
            cam_dim = 0

        # Features: dy_cur(53) + dy_lag(53) + dy_diff(53) + imu_odom(15) + prev_du(22) + phase(40) + legacy_feat(96) + sup(2) + cam
        in_dim = 53 * 3 + 15 + 22 + 40 + 56 + 2 + cam_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.gru_norm = nn.LayerNorm(hidden_dim)

        st_in_dim = hidden_dim + cam_dim + 53
        self.state_head = nn.Sequential(
            nn.Linear(st_in_dim, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 18),
        )

        # Adaptive 4-law mixing + 5 per-block gain gates (rpos, rrot, joint, bpos, bvel)
        ctrl_ctx_dim = hidden_dim + 40 + 18
        self.law_head = nn.Sequential(
            nn.Linear(ctrl_ctx_dim, 128), nn.SiLU(),
            nn.Linear(128, n_laws),
        )
        nn.init.zeros_(self.law_head[-1].weight)
        with torch.no_grad():
            self.law_head[-1].bias.zero_()
            self.law_head[-1].bias[0] = 1.2  # Start anchored on primary post-Pole-3 law K0

        self.block_gate_head = nn.Sequential(
            nn.Linear(ctrl_ctx_dim, 128), nn.SiLU(),
            nn.Linear(128, 5),
        )
        nn.init.zeros_(self.block_gate_head[-1].weight)
        nn.init.zeros_(self.block_gate_head[-1].bias)

        self.lqg_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        res_in_dim = hidden_dim + 53 + 15 + 40 + 18
        self.res_head = nn.Sequential(
            nn.Linear(res_in_dim, 384), nn.LayerNorm(384), nn.SiLU(),
            nn.Linear(384, 256), nn.SiLU(),
            nn.Linear(256, 22),
        )
        nn.init.normal_(self.res_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.res_head[-1].bias)

    def load_frozen_legacy(self, frozen_ckpt_path, K_bank_np):
        saved = torch.load(frozen_ckpt_path, map_location="cpu", weights_only=True)
        self.legacy.load_state_dict(saved["weights"], strict=True)
        self.K_bank.copy_(torch.from_numpy(K_bank_np[:self.n_laws].astype(np.float32)))

    def _legacy_pass(self, body, expected):
        B, T = body.shape[:2]
        flat_b = body.reshape(B * T, 5, 53)
        flat_r = expected.reshape(B * T, 5, 53)
        raw = ((flat_b - self.legacy.mean) / self.legacy.scale).clamp(-12.0, 12.0)
        delta = ((flat_b - flat_r) / self.legacy.scale).clamp(-7.0, 7.0)
        feat = self.legacy.features(torch.cat((raw, delta), dim=-1).transpose(1, 2))
        sup = self.legacy.support(feat)
        cmd = self.legacy.motor(torch.cat((feat, sup.sigmoid()), dim=-1))
        return feat.reshape(B, T, 56), sup.reshape(B, T, 2), cmd.reshape(B, T, 13)

    def _branch(self, body, body_ref, ticks, imu_odom, prev_du, rgb, rgb_ref, rgb_prev, rgb_ref_prev, h0, cam_precomputed=None):
        leg_feat, sup_logits, leg_cmd = self._legacy_pass(body, body_ref)
        dy_cur = ((body[:, :, -1] - body_ref[:, :, -1]) / self.body_scale).clamp(-12.0, 12.0)
        dy_lag = ((body[:, :, 0] - body_ref[:, :, 0]) / self.body_scale).clamp(-12.0, 12.0)
        diff_cur = body[:, :, -1] - body[:, :, -2]
        diff_ref = body_ref[:, :, -1] - body_ref[:, :, -2]
        dy_diff = ((diff_cur - diff_ref) / self.body_scale).clamp(-12.0, 12.0)

        theta = ticks.float().unsqueeze(-1) * self.phase_freqs
        phase_emb = torch.cat((theta.sin(), theta.cos()), dim=-1)

        feats = [
            dy_cur, dy_lag, dy_diff, imu_odom.clamp(-8.0, 8.0),
            (prev_du / 0.25).clamp(-4.0, 4.0), phase_emb, leg_feat, sup_logits.sigmoid(),
        ]
        cam_f = None
        if self.use_camera:
            if cam_precomputed is not None:
                cam_f = cam_precomputed
            elif self.training and torch.is_grad_enabled():
                cam_f = checkpoint(self.cam_enc, rgb, rgb_ref, rgb_prev, rgb_ref_prev, use_reentrant=False)
            else:
                cam_f = self.cam_enc(rgb, rgb_ref, rgb_prev, rgb_ref_prev)
            feats.append(cam_f)

        x = self.in_proj(torch.cat(feats, dim=-1))
        h_gru, h_last = self.gru(x, h0)
        h_seq = self.gru_norm(h_gru + 0.35 * x)  # Residual skip around GRU for crisp reaction!
        st_in = torch.cat((h_seq, cam_f, dy_cur), dim=-1) if self.use_camera else torch.cat((h_seq, dy_cur), dim=-1)
        lat_raw = self.state_head(st_in)
        return h_seq, h_last, lat_raw, dy_cur, phase_emb, sup_logits, leg_cmd, cam_f

    def forward_seq(
        self, body, body_ref, ticks, imu_odom, prev_du,
        rgb=None, rgb_ref=None, rgb_prev=None, rgb_ref_prev=None,
        h_act=None, h_nom=None, cam_nom_table=None, cam_act_pre=None,
    ):
        B, T = body.shape[:2]
        h_a, h_a_last, lat_a, dy_cur, phase_emb, sup_a, cmd_a, cam_a = self._branch(
            body, body_ref, ticks, imu_odom, prev_du, rgb, rgb_ref, rgb_prev, rgb_ref_prev, h_act,
            cam_precomputed=cam_act_pre,
        )
        zeros_odom = torch.zeros_like(imu_odom)
        zeros_pdu = torch.zeros_like(prev_du)
        cam_n_pre = cam_nom_table[ticks.clamp(0, 724)] if (self.use_camera and cam_nom_table is not None) else None
        h_n, h_n_last, lat_n, dy_zero, _, _, cmd_n, cam_n = self._branch(
            body_ref, body_ref, ticks, zeros_odom, zeros_pdu, rgb_ref, rgb_ref, rgb_ref_prev, rgb_ref_prev, h_nom,
            cam_precomputed=cam_n_pre,
        )

        # Twin-pass exact zero-anchored state estimate!
        latent_norm = lat_a - lat_n
        latent_phys = latent_norm * self.latent_scale
        leg_res = (cmd_a - cmd_n).tanh()[:, :, 1:] * (LEG_BOUND * FROZEN_RESIDUAL_GAIN)

        # Auxiliary direct visual odometry prediction (used only in training loss!)
        cam_aux_pred = None
        if self.use_camera:
            cam_aux_pred = self.cam_aux_head(torch.cat((cam_a - cam_n, phase_emb), dim=-1))

        # State-and-phase conditioned adaptive 4-law LQG control
        ctrl_ctx = torch.cat((h_a, phase_emb, latent_norm.detach()), dim=-1)
        law_w = F.softmax(self.law_head(ctrl_ctx), dim=-1)  # (B, T, n_laws)
        bg = 1.0 + 0.60 * torch.tanh(self.block_gate_head(ctrl_ctx))  # (B, T, 5) in [0.4, 1.6]
        g_rpos, g_rrot, g_joint, g_bpos, g_bvel = bg[..., 0:1], bg[..., 1:2], bg[..., 2:3], bg[..., 3:4], bg[..., 4:5]

        zeros3 = torch.zeros(B, T, 3, device=body.device, dtype=body.dtype)
        dq_j = (body[:, :, -1, 0:22] - body_ref[:, :, -1, 0:22]) * g_joint
        dv_j = (body[:, :, -1, 22:44] - body_ref[:, :, -1, 22:44]) * g_joint
        e_for_k = torch.cat((
            latent_phys[:, :, 0:3] * g_rpos,
            latent_phys[:, :, 3:6] * g_rrot,
            dq_j,
            latent_phys[:, :, 6:9] * g_bpos,
            zeros3,
            latent_phys[:, :, 9:12] * g_rpos,
            latent_phys[:, :, 12:15] * g_rrot,
            dv_j,
            latent_phys[:, :, 15:18] * g_bvel,
            zeros3,
        ), dim=-1)  # (B, T, 68)

        tk = ticks.clamp(0, 724)
        # Compute each basis law action efficiently without huge 4-way matrix blend tensor
        du_lqg = torch.zeros(B, T, 22, device=body.device, dtype=body.dtype)
        for m_idx in range(self.n_laws):
            Km = self.K_bank[m_idx, tk]  # (B, T, 22, 68)
            du_m = -torch.einsum("btij,btj->bti", Km, e_for_k)
            du_lqg = du_lqg + law_w[:, :, m_idx:m_idx + 1] * du_m
        du_lqg = self.lqg_scale * du_lqg

        # Twin-pass zero-anchored nonlinear residual head
        res_in_a = torch.cat((h_a, dy_cur, imu_odom.clamp(-8.0, 8.0), phase_emb, latent_norm.detach()), dim=-1)
        res_in_n = torch.cat((h_n, dy_zero, zeros_odom, phase_emb, torch.zeros_like(latent_norm)), dim=-1)
        du_res = self.res_head(res_in_a) - self.res_head(res_in_n)

        du_raw = du_lqg + du_res
        du_raw = torch.cat((du_raw[:, :, :12] + leg_res, du_raw[:, :, 12:]), dim=-1)
        du_out = ACTION_CLIP_V4 * torch.tanh(du_raw / ACTION_CLIP_V4)
        return du_out, du_lqg, du_res, latent_norm, cam_aux_pred, sup_a, h_a_last, h_n_last


class NeonStudentV4Policy:
    """100% deployable onboard student v4 (zero ground truth at inference, exact 32x32 @ 25Hz)."""

    def __init__(self, ckpt_path, *, gain=1.0, use_ema=True, old=None):
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if saved["format"] != "neon-multistep-student-v4":
            raise ValueError(f"Unknown format: {saved.get('format')}")
        if saved["old_sha256"] != sha256(WEIGHTS):
            raise ValueError("Base PushStudent weights SHA-256 mismatch")
        self.use_camera = bool(saved["use_camera"])
        self.model = NeonV4Net(
            use_camera=self.use_camera,
            hidden_dim=int(saved["hidden_dim"]),
            n_layers=int(saved["n_layers"]),
            n_laws=int(saved["n_laws"]),
        ).eval()
        w_key = "ema_weights" if (use_ema and "ema_weights" in saved) else "weights"
        self.model.load_state_dict(saved[w_key], strict=True)
        self.old = PushStudent(WEIGHTS) if old is None else old
        self.body_ref = saved["body_ref"].numpy()
        self.motor_ref = saved["motor_ref"].numpy()
        self.rgb_ref = saved["rgb_ref"].numpy() if self.use_camera else None
        self.imu = OnboardImuIntegrator(
            saved["nom_R_imu"].numpy(), saved["nom_aw_imu"].numpy(), saved["init_R_imu"].numpy()
        )
        self.gain = float(gain)
        self.reset()

    def reset(self):
        self.old.reset()
        self.imu.reset()
        self.h_act = None
        self.h_nom = None
        self.prev_du = np.zeros(22, dtype=np.float32)
        self.active = False
        self.cur_fresh_rgb = None
        self.prev_fresh_rgb = None

    @torch.inference_mode()
    def act(self, body, rgb=None):
        k = min(self.old.phase, len(self.motor_ref) - 1)
        old_u = self.old.act(body)
        odom_feat = self.imu.step(k, body[-1])

        if self.use_camera:
            if k == 0 or self.cur_fresh_rgb is None:
                self.cur_fresh_rgb = np.asarray(rgb, dtype=np.uint8).copy()
                self.prev_fresh_rgb = self.cur_fresh_rgb.copy()
            elif k % 2 == 0:
                self.prev_fresh_rgb = self.cur_fresh_rgb
                self.cur_fresh_rgb = np.asarray(rgb, dtype=np.uint8).copy()

        if not self.active:
            same_b = np.array_equal(body, self.body_ref[k])
            same_r = (not self.use_camera) or np.array_equal(rgb, self.rgb_ref[k]) or (k >= 440)
            if same_b and same_r:
                return old_u.copy()
            self.active = True

        b_t = torch.from_numpy(np.asarray(body, dtype=np.float32))[None, None]
        br_t = torch.from_numpy(self.body_ref[k])[None, None]
        tk_t = torch.tensor([[k]], dtype=torch.long)
        od_t = torch.from_numpy(odom_feat)[None, None]
        pdu_t = torch.from_numpy(self.prev_du)[None, None]
        if self.use_camera:
            kp = prev_fresh_index(k)
            r_t = torch.from_numpy(np.asarray(rgb, dtype=np.float32))[None, None]
            rr_t = torch.from_numpy(self.rgb_ref[k].astype(np.float32))[None, None]
            rp_t = torch.from_numpy(self.prev_fresh_rgb.astype(np.float32))[None, None]
            rrp_t = torch.from_numpy(self.rgb_ref[kp].astype(np.float32))[None, None]
        else:
            r_t = rr_t = rp_t = rrp_t = None

        du_out, _, _, _, _, _, self.h_act, self.h_nom = self.model.forward_seq(
            b_t, br_t, tk_t, od_t, pdu_t, r_t, rr_t, rp_t, rrp_t, self.h_act, self.h_nom
        )
        du = du_out[0, 0].numpy().astype(np.float64) * self.gain
        self.prev_du = du.astype(np.float32)
        return self.motor_ref[k] + du


def build_rgb_prev_array(rgb_ep, start, rgb_ref):
    """Exact offline match to online prev_fresh_rgb for episode starting at tick `start`."""
    L = len(rgb_ep)
    out = np.empty_like(rgb_ep)
    for i in range(L):
        kp = prev_fresh_index(start + i)
        if kp >= start and (kp - start) < L:
            out[i] = rgb_ep[kp - start]
        else:
            out[i] = rgb_ref[kp]
    return out


def load_v4_episodes(dagger_dirs, use_camera=False, clean_only=False, drop_r1_fail=False):
    ref_path = EXP / "teacher" / "nominal-onboard-ref.npz"
    with np.load(ref_path, allow_pickle=False) as z:
        body_ref = z["body_ref"].astype(np.float32)
        rgb_ref = z["rgb_ref"].astype(np.uint8)
        motor_ref = z["motor_ref"].astype(np.float64)

    with np.load(NOMINAL, allow_pickle=False) as nz:
        qpos0_quat = nz['qpos'][0, 3:7].copy()
    imu = OnboardImuIntegrator.from_nominal_ref(body_ref, qpos0_quat)
    # Precompute rgb_ref_prev for all 725 nominal ticks
    rgb_ref_prev = np.stack([rgb_ref[prev_fresh_index(k)] for k in range(len(rgb_ref))], axis=0)

    def _compute_odom(body_ep, start):
        imu.reset()
        for k in range(start):
            imu.step(k, body_ref[k, -1])
        L = len(body_ep)
        od = np.empty((L, 15), dtype=np.float32)
        for i in range(L):
            od[i] = imu.step(start + i, body_ep[i, -1])
        return od

    episodes = []
    # 1. Load all 346 verified post-Pole-3 teacher episodes
    t_sum = read(EXP / "teacher" / "teacher_v2_summary.json")
    for item in t_sum["cases"]:
        if not item["passed_v2"]:
            continue
        p = EXP / item["npz_rel"]
        with np.load(p, allow_pickle=False) as z:
            start = int(z["start"])
            push_tick = int(z["push_tick"])
            body = z["body"].astype(np.float32)
            ep = dict(
                case=item["case"], stage=item["stage"], subset=item["subset"],
                source="teacher", start=start, push_tick=push_tick,
                body=body,
                odom=_compute_odom(body, start),
                prev_du=z["executed_prev_du"].astype(np.float32),
                target=z["target_nom_delta"].astype(np.float32),
                state_err=z["state_err"].astype(np.float32),
                local_aux=z["local_aux"].astype(np.float32),
                support=z["prior_support"].astype(np.float32),
                weight=1.35 if item["stage"] in ("early", "transition") else 1.0,
            )
            if use_camera:
                rgb = z["rgb"].astype(np.uint8)
                ep["rgb"] = rgb
                ep["rgb_prev"] = build_rgb_prev_array(rgb, start, rgb_ref)
            episodes.append(ep)

    # 2. Load any DAgger rounds (with recency weighting so latest on-policy distribution dominates!)
    n_dag = len(dagger_dirs)
    for d_idx, ddir in enumerate(dagger_dirs):
        is_latest = (d_idx == n_dag - 1)
        idx_path = Path(ddir) / "index.json"
        if not idx_path.exists():
            continue
        idx = read(idx_path)
        for item in idx["entries"]:
            if clean_only and item["kind"] == "onpolicy" and not item.get("student_passed_v2", False):
                continue
            if drop_r1_fail and d_idx == 0 and n_dag >= 2 and item["kind"] == "onpolicy" and not item.get("student_passed_v2", False):
                continue
            p = Path(ddir) / item["file"]
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                body = z["body"].astype(np.float32)
                if len(body) < 12:
                    continue
                start = int(item["start"])
                ep = dict(
                    case=item["case"], stage=item["stage"], subset=item.get("subset", "dagger"),
                    source=item["kind"], start=start, push_tick=int(item["tick"]),
                    body=body,
                    odom=_compute_odom(body, start),
                    prev_du=z["executed_prev_du"].astype(np.float32),
                    target=z["target_nom_delta"].astype(np.float32),
                    state_err=z["state_err"].astype(np.float32),
                    local_aux=z["local_aux"].astype(np.float32),
                    support=z["prior_support"].astype(np.float32),
                    weight=float(item.get("weight", 1.2)) * (1.15 if is_latest else (0.55 if item["kind"] == "onpolicy" else 0.90)),
                )
                if use_camera:
                    if "rgb" not in z:
                        continue
                    rgb = z["rgb"].astype(np.uint8)
                    ep["rgb"] = rgb
                    ep["rgb_prev"] = build_rgb_prev_array(rgb, start, rgb_ref)
                episodes.append(ep)

    return episodes, body_ref, rgb_ref, rgb_ref_prev, motor_ref, imu


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    with np.load(EXP / "teacher" / "lqr_bank_v2.npz", allow_pickle=False) as z:
        K_bank = z["Ks"][:4]  # First 4 orthogonal post-Pole-3 basis laws!

    episodes, body_ref, rgb_ref, rgb_ref_prev, motor_ref, imu = load_v4_episodes(
        args.dagger_dir, use_camera=args.use_camera, clean_only=args.clean_only, drop_r1_fail=args.drop_r1_fail
    )
    max_len = max(len(ep["body"]) for ep in episodes)
    seq_len = min(args.seq_len, max_len)
    n_t = sum(1 for e in episodes if e["source"] == "teacher")
    n_b = sum(1 for e in episodes if e["source"] == "verified_branch")
    n_o = sum(1 for e in episodes if e["source"] == "onpolicy")
    print(f"V4 Loaded {len(episodes)} eps (teacher={n_t}, branch={n_b}, onpolicy={n_o}, cam={args.use_camera}), seq_len={seq_len}", flush=True)

    model = NeonV4Net(use_camera=args.use_camera, hidden_dim=args.hidden, n_layers=args.layers, n_laws=4).to(device)
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=True)
        w_key = "ema_weights" if (args.resume_ema and "ema_weights" in saved) else "weights"
        model.load_state_dict(saved[w_key], strict=True)
        print(f"Resumed V4 ({w_key}) from {args.resume}", flush=True)
    else:
        model.load_frozen_legacy(FROZEN_RESIDUAL_CKPT, K_bank)
        print(f"Initialized V4 legacy strict=True from frozen {FROZEN_RESIDUAL_CKPT} + 4-law post-P3 K_bank", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    body_ref_t = torch.from_numpy(body_ref).to(device)
    rgb_ref_t = torch.from_numpy(rgb_ref).to(device) if args.use_camera else None
    rgb_ref_prev_t = torch.from_numpy(rgb_ref_prev).to(device) if args.use_camera else None
    body_scale_t = torch.tensor(SCALE, dtype=torch.float32, device=device)

    gpu_eps = []
    ep_weights = []
    for ep in episodes:
        item = dict(
            start=ep["start"], push_tick=ep["push_tick"], length=len(ep["body"]),
            body=torch.from_numpy(ep["body"]).to(device),
            odom=torch.from_numpy(ep["odom"]).to(device),
            prev_du=torch.from_numpy(ep["prev_du"]).to(device),
            target=torch.from_numpy(ep["target"]).to(device),
            state_err=torch.from_numpy(ep["state_err"]).to(device),
            local_aux=torch.from_numpy(ep["local_aux"]).to(device),
            support=torch.from_numpy(ep["support"]).to(device),
        )
        if args.use_camera:
            item["rgb"] = torch.from_numpy(ep["rgb"])
            item["rgb_prev"] = torch.from_numpy(ep["rgb_prev"])
        gpu_eps.append(item)
        w_ep = ep["weight"]
        if ep["stage"] in ("early", "transition"):
            w_ep *= args.early_mult
        if ep.get("subset", "").startswith("lateral_"):
            w_ep *= 1.25
        if ep["source"] == "verified_branch":
            w_ep *= 1.50  # Gold-standard verified recoveries from actual student drifted states!
        ep_weights.append(w_ep)
    ep_probs = np.asarray(ep_weights, dtype=np.float64)
    ep_probs /= ep_probs.sum()

    legacy_params = list(model.legacy.parameters())
    legacy_ids = {id(p) for p in legacy_params}
    new_params = [p for p in model.parameters() if id(p) not in legacy_ids]
    optim = torch.optim.AdamW([
        {"params": legacy_params, "lr": args.lr * 0.15},
        {"params": new_params, "lr": args.lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr * 0.04)

    latent_idx_t = torch.tensor(LATENT_IDX, dtype=torch.long, device=device)
    latent_scale_t = torch.tensor(LATENT_SCALES, dtype=torch.float32, device=device)
    aux_scale_t = torch.tensor(LOCAL_AUX_SCALES, dtype=torch.float32, device=device)
    lat_w = torch.tensor([
        2.5, 2.5, 1.0, 2.0, 2.0, 2.2,   # rpos(3), rrot(3)
        3.2, 3.2, 0.8,                  # bpos(3)
        1.5, 1.5, 0.7, 1.2, 1.2, 1.2,   # rvel(6)
        2.4, 2.4, 0.6,                  # bvel(3)
    ], dtype=torch.float32, device=device)
    act_w = torch.tensor([1.35] * 12 + [0.85] * 10, dtype=torch.float32, device=device)

    B = args.batch_size
    GA = max(1, int(args.grad_accum))
    T = seq_len
    use_amp = (device.type == "cuda")

    def save_ckpt(step_idx):
        ckpt = dict(
            format="neon-multistep-student-v4",
            use_camera=bool(args.use_camera),
            hidden_dim=int(args.hidden),
            n_layers=int(args.layers),
            n_laws=4,
            step=int(step_idx),
            old_sha256=sha256(WEIGHTS),
            frozen_residual_sha256=sha256(FROZEN_RESIDUAL_CKPT),
            lqr_bank_v2_sha256=sha256(EXP / "teacher" / "lqr_bank_v2.npz"),
            weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ema_weights={k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            body_ref=torch.from_numpy(body_ref),
            motor_ref=torch.from_numpy(motor_ref),
            nom_R_imu=torch.from_numpy(imu.nom_R),
            nom_aw_imu=torch.from_numpy(imu.nom_aw),
            init_R_imu=torch.from_numpy(imu.init_R),
        )
        if args.use_camera:
            ckpt["rgb_ref"] = torch.from_numpy(rgb_ref)
        p = args.out / f"student-{step_idx:05d}.pt"
        torch.save(ckpt, p)
        return p

    ema_decay = 0.991
    for step in range(1, args.steps + 1):
        optim.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ga in range(GA):
            idxs = rng.choice(len(gpu_eps), size=B, replace=True, p=ep_probs)

            b_body = torch.zeros(B, T, 5, 53, dtype=torch.float32, device=device)
            b_bref = torch.zeros(B, T, 5, 53, dtype=torch.float32, device=device)
            b_ticks = torch.zeros(B, T, dtype=torch.long, device=device)
            b_odom = torch.zeros(B, T, 15, dtype=torch.float32, device=device)
            b_pdu = torch.zeros(B, T, 22, dtype=torch.float32, device=device)
            b_tgt = torch.zeros(B, T, 22, dtype=torch.float32, device=device)
            b_se = torch.zeros(B, T, 68, dtype=torch.float32, device=device)
            b_laux = torch.zeros(B, T, 7, dtype=torch.float32, device=device)
            b_sup = torch.zeros(B, T, 2, dtype=torch.float32, device=device)
            b_mask = torch.zeros(B, T, dtype=torch.float32, device=device)
            b_act_mask = torch.zeros(B, T, dtype=torch.float32, device=device)
            if args.use_camera:
                b_rgb = torch.zeros(B, T, 32, 32, 3, dtype=torch.float32, device=device)
                b_rref = torch.zeros(B, T, 32, 32, 3, dtype=torch.float32, device=device)
                b_rprv = torch.zeros(B, T, 32, 32, 3, dtype=torch.float32, device=device)
                b_rrprv = torch.zeros(B, T, 32, 32, 3, dtype=torch.float32, device=device)
            else:
                b_rgb = b_rref = b_rprv = b_rrprv = None

            for bi, ei in enumerate(idxs):
                ep = gpu_eps[ei]
                L = ep["length"]
                if L <= T:
                    off, seg = 0, L
                else:
                    off = int(rng.integers(0, L - T + 1)) if rng.random() < 0.35 else 0
                    seg = T
                g0 = ep["start"] + off
                tk = torch.arange(g0, g0 + seg, dtype=torch.long, device=device).clamp(0, 724)
                b_body[bi, :seg] = ep["body"][off:off + seg]
                b_bref[bi, :seg] = body_ref_t[tk]
                b_ticks[bi, :seg] = tk
                b_odom[bi, :seg] = ep["odom"][off:off + seg]
                b_pdu[bi, :seg] = ep["prev_du"][off:off + seg]
                b_tgt[bi, :seg] = ep["target"][off:off + seg]
                b_se[bi, :seg] = ep["state_err"][off:off + seg]
                b_laux[bi, :seg] = ep["local_aux"][off:off + seg]
                b_sup[bi, :seg] = ep["support"][off:off + seg]
                b_mask[bi, :seg] = 1.0
                active_flag = (tk > ep["push_tick"]).float()
                b_act_mask[bi, :seg] = active_flag
                if args.use_camera:
                    b_rgb[bi, :seg] = ep["rgb"][off:off + seg].to(device, non_blocking=True).float()
                    b_rref[bi, :seg] = rgb_ref_t[tk].float()
                    b_rprv[bi, :seg] = ep["rgb_prev"][off:off + seg].to(device, non_blocking=True).float()
                    b_rrprv[bi, :seg] = rgb_ref_prev_t[tk].float()

            # Robustness domain randomization (ONLY on active post-push frames, 65% of batches!)
            if args.aug > 0.0 and rng.random() < 0.65:
                am = b_act_mask.unsqueeze(-1)  # (B, T, 1)
                # Mild proprioception & IMU jitter
                b_body = b_body + am.unsqueeze(-1) * (torch.randn_like(b_body) * (0.0035 * args.aug) * body_scale_t)
                # Exposure-bias mitigation on prev_du
                b_pdu = b_pdu + am * (torch.randn_like(b_pdu) * (0.014 * args.aug))
                # Slow random-walk IMU-odom drift augmentation (forces cam arm to anchor on visual landmarks!)
                drift_std = (0.14 if args.use_camera else 0.035) * args.aug
                raw_rw = torch.randn(B, T, 15, device=device) * (drift_std * 0.08)
                rw = torch.cumsum(raw_rw, dim=1).clamp(-drift_std * 2.5, drift_std * 2.5)
                b_odom = b_odom + am * rw
                if args.use_camera:
                    # Mild brightness/contrast + sensor noise (consistent across the 2 ticks of each 25Hz camera slot!)
                    gain_img = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) - 0.5) * (0.10 * args.aug)
                    slots_aug = b_ticks // 2
                    is_new_aug = torch.ones_like(slots_aug, dtype=torch.bool)
                    is_new_aug[:, 1:] = (slots_aug[:, 1:] != slots_aug[:, :-1])
                    uid_aug = torch.cumsum(is_new_aug.reshape(-1).long(), dim=0) - 1
                    n_u_aug = int(is_new_aug.sum().item())
                    pix_n = (torch.randn(n_u_aug, 32, 32, 3, device=device) * (1.8 * args.aug))[uid_aug].reshape(B, T, 32, 32, 3)
                    pix_p = (torch.randn(n_u_aug, 32, 32, 3, device=device) * (1.8 * args.aug))[uid_aug].reshape(B, T, 32, 32, 3)
                    am3 = am.unsqueeze(-1).unsqueeze(-1)
                    b_rgb = (b_rgb * (1.0 - am3 + am3 * gain_img) + am3 * pix_n).clamp(0.0, 255.0)
                    b_rprv = (b_rprv * (1.0 - am3 + am3 * gain_img) + am3 * pix_p).clamp(0.0, 255.0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                cam_nom_tbl = None
                cam_act_pre = None
                if args.use_camera:
                    # 1) Nominal CNN: 363 unique 25Hz even frames instead of 725!
                    even_idx = torch.arange(0, len(rgb_ref_t), 2, device=device)
                    r_ev = rgb_ref_t[even_idx].float()
                    rp_ev = rgb_ref_prev_t[even_idx].float()
                    cam_ev = checkpoint(model.cam_enc, r_ev, r_ev, rp_ev, rp_ev, use_reentrant=False)
                    nom_slot = torch.arange(len(rgb_ref_t), device=device) // 2
                    cam_nom_tbl = cam_ev[nom_slot]
                    # 2) Active CNN: deduplicate CAMERA_INTERVAL=2 odd duplicates & padded tails (~55% fewer CNN frames!)
                    slots = b_ticks // 2
                    is_new = torch.ones_like(slots, dtype=torch.bool)
                    is_new[:, 1:] = (slots[:, 1:] != slots[:, :-1])
                    flat_new = is_new.reshape(-1)
                    uniq_idx = torch.cumsum(flat_new.long(), dim=0) - 1
                    cam_u = checkpoint(
                        model.cam_enc,
                        b_rgb.reshape(-1, 32, 32, 3)[flat_new],
                        b_rref.reshape(-1, 32, 32, 3)[flat_new],
                        b_rprv.reshape(-1, 32, 32, 3)[flat_new],
                        b_rrprv.reshape(-1, 32, 32, 3)[flat_new],
                        use_reentrant=False,
                    )
                    cam_act_pre = cam_u[uniq_idx].reshape(B, T, -1)
                du_out, du_lqg, du_res, lat_pred, cam_aux_pred, sup_logits, _, _ = model.forward_seq(
                    b_body, b_bref, b_ticks, b_odom, b_pdu, b_rgb, b_rref, b_rprv, b_rrprv,
                    cam_nom_table=cam_nom_tbl, cam_act_pre=cam_act_pre,
                )

                # Proximity & critical-corridor weighting: ultra-sharp on 0-60mm AND pre-Pole-3 corridors!
                r_err_m = torch.linalg.norm(b_se[:, :, :2], dim=-1)
                b_err_m = torch.linalg.norm(b_se[:, :, 28:30], dim=-1)
                prox_w = 1.0 + 1.8 / (1.0 + (r_err_m / 0.030) ** 2 + (b_err_m / 0.050) ** 2)
                # Boost early/mid pre-kick corridors (k in 100..505) and mildly downweight post-P3 tail (k > 515)
                phase_w = torch.ones_like(b_mask)
                phase_w = torch.where((b_ticks >= 100) & (b_ticks <= 385), phase_w * 1.30, phase_w)
                phase_w = torch.where((b_ticks > 385) & (b_ticks <= 505), phase_w * 1.20, phase_w)
                w_frame = (b_mask * (0.12 + 0.88 * b_act_mask) * prox_w * phase_w).unsqueeze(-1)
                w_denom = w_frame.sum().clamp_min(1.0)

                diff_u = du_out - b_tgt
                loss_u_l1 = (F.smooth_l1_loss(du_out, b_tgt, beta=0.025, reduction="none") * act_w * w_frame).sum() / (w_denom * 22.0)
                loss_u_l2 = ((diff_u ** 2) * act_w * w_frame).sum() / (w_denom * 22.0)
                loss_u = 1.6 * loss_u_l1 + 12.0 * loss_u_l2

                # Structured LQG guidance + smooth residual regularization
                loss_lqg = (F.smooth_l1_loss(du_lqg, b_tgt, beta=0.04, reduction="none") * act_w * w_frame).sum() / (w_denom * 22.0)
                loss_res_reg = ((du_res ** 2) * w_frame).sum() / (w_denom * 22.0)

                lat_tgt = b_se[:, :, latent_idx_t] / latent_scale_t
                loss_lat_l1 = (F.smooth_l1_loss(lat_pred, lat_tgt, beta=0.12, reduction="none") * lat_w * w_frame).sum() / (w_denom * lat_w.sum())
                loss_lat_l2 = (((lat_pred - lat_tgt) ** 2) * lat_w * w_frame).sum() / (w_denom * lat_w.sum())
                loss_lat = 0.65 * loss_lat_l1 + 0.85 * loss_lat_l2

                loss_sup = (F.binary_cross_entropy_with_logits(sup_logits, b_sup, reduction="none") * b_mask.unsqueeze(-1)).sum() / (b_mask.sum().clamp_min(1.0) * 2.0)

                loss_aux = torch.tensor(0.0, device=device)
                if args.use_camera and cam_aux_pred is not None:
                    aux_tgt = (b_laux / aux_scale_t).clamp(-8.0, 8.0)
                    loss_aux = (F.smooth_l1_loss(cam_aux_pred, aux_tgt, beta=0.15, reduction="none") * w_frame).sum() / (w_denom * 7.0)

                loss = loss_u + 0.18 * loss_lqg + 0.015 * loss_res_reg + 0.95 * loss_lat + 0.55 * loss_aux + 0.05 * loss_sup

            (loss / GA).backward()
            loss_val += float(loss.item()) / GA
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optim.step()
        sched.step()

        # Update EMA weights
        with torch.no_grad():
            d_cur = min(ema_decay, (1.0 + step) / (10.0 + step))
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.data.mul_(d_cur).add_(p_m.data, alpha=1.0 - d_cur)

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                am_bool = (b_act_mask > 0.5) & (b_mask > 0.5)
                if am_bool.any():
                    u_rmse = float(torch.sqrt(((du_out - b_tgt)[am_bool] ** 2).mean()).item())
                    rxy_mm = float(torch.linalg.norm((lat_pred - lat_tgt)[am_bool][:, :2] * latent_scale_t[:2], dim=-1).mean().item() * 1000.0)
                    bxy_mm = float(torch.linalg.norm((lat_pred - lat_tgt)[am_bool][:, 6:8] * latent_scale_t[6:8], dim=-1).mean().item() * 1000.0)
                    aux_b_mm = 0.0
                    if args.use_camera and cam_aux_pred is not None:
                        aux_b_mm = float(torch.linalg.norm((cam_aux_pred * aux_scale_t - b_laux)[am_bool][:, :2], dim=-1).mean().item() * 1000.0)
                else:
                    u_rmse = rxy_mm = bxy_mm = aux_b_mm = 0.0
            print(
                f"step={step:5d}/{args.steps} loss={loss_val:.4f} u_rmse={u_rmse:.4f} "
                f"rxy={rxy_mm:.2f}mm bxy={bxy_mm:.2f}mm auxB={aux_b_mm:.2f}mm "
                f"lr={sched.get_last_lr()[-1]:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            p = save_ckpt(step + args.step_offset)
            print(f"  saved {p}", flush=True)


# Fast parallel dev evaluator for v4 checkpoints (dev_core_128 + dev_lat_72 + nominal + 6 late!)
EV = {}


def init_ev(ckpt_str, gain, use_ema):
    torch.set_num_threads(1)
    reg = read(EXP / "registration.json")
    saved = torch.load(ckpt_str, map_location="cpu", weights_only=True)
    use_cam = bool(saved["use_camera"])
    runner = make_imu_runner(EXP / "eval_plants" / str(os.getpid()))
    sensors = OnboardSensors(runner, use_camera=use_cam)
    pol = NeonStudentV4Policy(ckpt_str, gain=gain, use_ema=use_ema)
    EV.update(runner=runner, sensors=sensors, pol=pol, offset=np.asarray(reg["offset_forward_left_m"]))


def eval_one(spec):
    EV["pol"].reset()
    dist = None if spec is None else pulse(spec)
    tr = episode(EV["runner"], EV["offset"], lambda k, obs: EV["pol"].act(obs.body, obs.rgb),
                 sensors=EV["sensors"], pulse=dist, record=False)
    sc = score_v2_from_trace(tr)
    return dict(
        case="nominal" if spec is None else spec["case"],
        stage="nominal" if spec is None else spec["stage"],
        subset="nominal" if spec is None else spec.get("subset", ""),
        passed_v2=sc["passed_v2"],
        passed_v2_lane=sc["passed_v2_lane"],
        passed_v1=sc["passed_v1"],
        joint_finish_s=sc["joint_finish_s"],
        poles_v2=sc["poles_v2"],
        first_fall_s=sc["first_fall_s"],
        failures_v2=sc["failures_v2"],
    )


def evaluate(args):
    from fast_runtime import FastEvalPool
    t0 = time.time()
    reg = read(EXP / "registration.json")
    if args.split == "dev_core":
        cases = reg["development_core"]
    elif args.split == "dev_lat":
        cases = [c for c in reg["development_expand"] if c["subset"].startswith("lateral_")]
    elif args.split == "dev_all":
        cases = reg["development_all"]
    elif args.split == "reg":
        cases = [None] + reg["late"]
    else:
        raise ValueError(args.split)

    saved_hdr = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    use_cam = bool(saved_hdr["use_camera"])
    cfg = dict(
        members=[(str(args.ckpt), bool(args.ema), 1.0)],
        gain=float(args.gain),
        res_fade_start=505 if args.res_fade else None,
        res_fade_end=518 if args.res_fade else None,
        rxy_tail_floor=float(args.rxy_floor),
        rxy_fade_start=506 if args.rxy_floor < 1.0 else None,
        rxy_fade_end=522 if args.rxy_floor < 1.0 else None,
    )
    with FastEvalPool(workers=args.workers, use_camera=use_cam) as pool:
        rows = pool.eval_cases(cases, cfg)

    pv2 = sum(r["passed_v2"] for r in rows)
    pv2l = sum(r["passed_v2_lane"] for r in rows)
    pv1 = sum(r["passed_v1"] for r in rows)
    nof = sum(r["no_fall"] for r in rows)
    p_e = sum(r["passed_v2"] and r["stage"] == "early" for r in rows)
    n_e = sum(r["stage"] == "early" for r in rows)
    p_m = sum(r["passed_v2"] and r["stage"] == "mid" for r in rows)
    n_m = sum(r["stage"] == "mid" for r in rows)
    print(
        f"EVAL [{args.split}] {Path(args.ckpt).name} (ema={args.ema}, g={args.gain}): "
        f"v2={pv2}/{len(rows)} ({100*pv2/len(rows):.1f}%, E={p_e}/{n_e}, M={p_m}/{n_m}) | "
        f"v2_lane={pv2l}/{len(rows)} | v1={pv1}/{len(rows)} | NoF={nof}/{len(rows)} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    if args.split == "reg":
        for r in rows:
            print(f"  {r['case']:28s}: v2={r['passed_v2']} v2L={r['passed_v2_lane']} v1={r['passed_v1']} t={r['joint_finish_s']}")
    if args.out_json:
        write_json(args.out_json, dict(ckpt=str(args.ckpt), split=args.split, gain=args.gain, ema=args.ema,
                                       passed_v2=pv2, passed_v2_lane=pv2l, passed_v1=pv1, total=len(rows), rows=rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--use-camera", action="store_true")
    tr.add_argument("--dagger-dir", type=Path, action="append", default=[])
    tr.add_argument("--resume", type=Path, default=None)
    tr.add_argument("--resume-ema", action="store_true")
    tr.add_argument("--hidden", type=int, default=512)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--seq-len", type=int, default=480)
    tr.add_argument("--batch-size", type=int, default=12)
    tr.add_argument("--grad-accum", type=int, default=2)
    tr.add_argument("--steps", type=int, default=3000)
    tr.add_argument("--lr", type=float, default=6e-4)
    tr.add_argument("--aug", type=float, default=1.0)
    tr.add_argument("--clean-only", action="store_true")
    tr.add_argument("--drop-r1-fail", action="store_true")
    tr.add_argument("--early-mult", type=float, default=1.35)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--step-offset", type=int, default=0)
    tr.add_argument("--device", type=str, default="cuda")
    tr.add_argument("--log-every", type=int, default=200)
    tr.add_argument("--save-every", type=int, default=1000)

    ev = sub.add_parser("eval")
    ev.add_argument("--ckpt", type=Path, required=True)
    ev.add_argument("--split", type=str, default="dev_core", choices=["dev_core", "dev_lat", "dev_all", "reg"])
    ev.add_argument("--gain", type=float, default=1.0)
    ev.add_argument("--ema", action="store_true")
    ev.add_argument("--workers", type=int, default=24)
    ev.add_argument("--res-fade", action="store_true")
    ev.add_argument("--rxy-floor", type=float, default=1.0)
    ev.add_argument("--out-json", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
