"""Unified Q1 AMP Motion Bank + Reference State Initialization (RSI).

Combines three complementary 50 Hz Q1 motion sources into a single GPU tensor bank:
  1. Nominal physics-verified dribble trajectory (+ L/R mirror) on this exact PD plant
  2. Pole-weaving mocap references: straight, left_turn, right_turn (+ L/R mirrors)
  3. 22 Q1 soccer CSV clips (walks, turns +-45/90/135/180, side-steps, back-walk, kicks)

All quaternions are standardized to MuJoCo WXYZ order and all AMP features are computed
in the robot pelvis local frame (53-dim per frame -> 106-dim transition pairs (s_t, s_{t+1})).
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import torch


# Q1 22-DoF joint order in field-imu.xml:
# 0..5:   L leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
# 6..11:  R leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
# 12..13: waist [waist_roll, waist_yaw]
# 14..17: L arm [sh_pitch, sh_roll, sh_yaw, elbow]
# 18..21: R arm [sh_pitch, sh_roll, sh_yaw, elbow]
MIRROR_PERM = np.array([
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12, 13,
    18, 19, 20, 21,
    14, 15, 16, 17,
], dtype=np.int64)

# Sign flip for left-right mirror across XZ plane (roll and yaw negate; pitch stays same)
MIRROR_SIGN = np.array([
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0,
    1.0, -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0,
], dtype=np.float32)

DEFAULT_DOF_POS = np.array([
    -0.20, 0.0, 0.0, 0.40, -0.20, 0.0,
    -0.20, 0.0, 0.0, 0.40, -0.20, 0.0,
     0.0,  0.0,
     0.0,  0.15, 0.0, 0.80,
     0.0, -0.15, 0.0, 0.80,
], dtype=np.float32)


def quat_rotate_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors v from world frame to local frame defined by unit quat wxyz."""
    w = q_wxyz[..., 0:1]
    xyz = q_wxyz[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)


def quat_conj_np(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def finite_diff_ang_vel_local(q_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Compute local-frame angular velocity from WXYZ quaternion trajectory."""
    n = len(q_wxyz)
    omega = np.zeros((n, 3), dtype=np.float32)
    if n < 2:
        return omega
    dq = quat_mul_np(quat_conj_np(q_wxyz[:-1]), q_wxyz[1:])
    sign = np.where(dq[:, 0:1] < 0.0, -1.0, 1.0)
    dq = dq * sign
    omega[:-1] = (2.0 / dt) * dq[:, 1:4]
    omega[-1] = omega[-2]
    return np.clip(omega, -15.0, 15.0)


def mirror_clip(z, q_wxyz, v_local, w_local, q_dof, dq_dof):
    """Exact XZ-plane mirror of a Q1 clip in local frame."""
    # Mirror quat: roll(x) and yaw(z) negate -> q' = (w, -x, y, -z)
    qm = q_wxyz.copy()
    qm[:, 1] *= -1.0
    qm[:, 3] *= -1.0
    vm = v_local.copy()
    vm[:, 1] *= -1.0
    wm = w_local.copy()
    wm[:, 0] *= -1.0
    wm[:, 2] *= -1.0
    qdof_m = q_dof[:, MIRROR_PERM] * MIRROR_SIGN[None, :]
    dqdof_m = dq_dof[:, MIRROR_PERM] * MIRROR_SIGN[None, :]
    return z.copy(), qm, vm, wm, qdof_m, dqdof_m


def build_amp_features(q_wxyz, v_local, w_local, q_dof, dq_dof) -> np.ndarray:
    """Build 53-dim local-frame AMP state feature."""
    g_world = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (len(q_wxyz), 3))
    proj_g = quat_rotate_inverse_np(q_wxyz, g_world)
    return np.concatenate([
        proj_g,
        np.clip(v_local, -4.0, 4.0),
        np.clip(w_local, -10.0, 10.0) * 0.25,
        q_dof,
        np.clip(dq_dof, -20.0, 20.0) * 0.1,
    ], axis=-1).astype(np.float32)


class Q1AMPBank:
    """GPU-resident AMP transition sampler + balanced RSI pose sampler."""

    AMP_DIM = 53  # per frame; transition pair is 2 * 53 = 106 dims

    def __init__(self, repo_root: Path, device: torch.device):
        self.device = device
        clips = []  # list of (weight, z, q_wxyz, v_local, w_local, q_dof, dq_dof, rsi_eligible)

        # 1. Nominal physics-verified dribble trajectory (exact plant dynamics!)
        nom_path = repo_root / "experiments/dsps_multistep_tvlqr_dagger/results/nominal_reference.npz"
        if nom_path.is_file():
            d = np.load(nom_path, allow_pickle=False)
            qp = d["qpos_ref"][:580].astype(np.float32)
            qv = d["qvel_ref"][:580].astype(np.float32)
            z = qp[:, 2]
            q_wxyz = qp[:, 3:7]
            q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(1e-8)
            v_local = quat_rotate_inverse_np(q_wxyz, qv[:, 0:3])
            w_local = qv[:, 3:6]  # MuJoCo freejoint qvel[3:6] is already in body-local frame!
            q_dof = qp[:, 7:29]
            dq_dof = qv[:, 6:28]
            clips.append((0.20, z, q_wxyz, v_local, w_local, q_dof, dq_dof, True))
            clips.append((0.20, *mirror_clip(z, q_wxyz, v_local, w_local, q_dof, dq_dof), True))

        # 2. Pole-weaving mocap references (straight, left_turn, right_turn)
        ref_dir = repo_root / "experiments/dsps_gpu_rl_amp_slalom/plant/references"
        for name, w_clip in [("straight.npz", 0.05), ("left_turn.npz", 0.05), ("right_turn.npz", 0.05)]:
            p = ref_dir / name
            if p.is_file():
                d = np.load(p, allow_pickle=True)
                qp = d["qpos"].astype(np.float32)
                dt = 1.0 / float(d["fps"])
                z = qp[:, 2]
                q_wxyz = qp[:, 3:7]
                q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(1e-8)
                v_world = np.zeros((len(qp), 3), dtype=np.float32)
                v_world[:-1] = (qp[1:, :3] - qp[:-1, :3]) / dt
                v_world[-1] = v_world[-2]
                v_local = quat_rotate_inverse_np(q_wxyz, v_world)
                w_local = finite_diff_ang_vel_local(q_wxyz, dt)
                q_dof = qp[:, 7:29]
                dq_dof = np.zeros_like(q_dof)
                dq_dof[:-1] = (q_dof[1:] - q_dof[:-1]) / dt
                dq_dof[-1] = dq_dof[-2]
                clips.append((w_clip, z, q_wxyz, v_local, w_local, q_dof, dq_dof, True))
                clips.append((w_clip, *mirror_clip(z, q_wxyz, v_local, w_local, q_dof, dq_dof), True))

        # 3. 22 Q1 soccer CSV clips (turns +-45/90/135/180, sidesteps, walks, kicks)
        csv_dir = repo_root / "experiments/dribble_target_zone_shoot_modular/src/vendor/expert/data/q1"
        csv_files = sorted(p for p in csv_dir.glob("*.csv") if not p.name.startswith("."))
        if len(csv_files) != 22 or not all((ref_dir / f"{k}.npz").is_file() for k in ("straight", "left_turn", "right_turn")):
            raise FileNotFoundError("Expected 3 pole references and 22 Q1 CSV clips in the course snapshot")
        per_csv_w = 0.30 / max(1, len(csv_files))
        for p in csv_files:
            with p.open("r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            arr = np.asarray(rows[1:], dtype=np.float32)
            if len(arr) < 4 or not np.isfinite(arr).all():
                continue
            z = arr[:, 2]
            # CSV quat is qx, qy, qz, qw -> convert to WXYZ
            q_wxyz = arr[:, [6, 3, 4, 5]]
            q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(1e-8)
            # In upstream utils/motion.py, arr[:, 7:10] and arr[:, 10:13] are already local lin/ang vel
            v_local = arr[:, 7:10]
            w_local = arr[:, 10:13]
            q_dof = arr[:, 13:35]
            dq_dof = arr[:, 35:57]
            # Only use walking/turning clips for RSI (avoid extreme kick mid-air states at t=0)
            rsi_ok = "kick" not in p.name
            clips.append((per_csv_w, z, q_wxyz, v_local, w_local, q_dof, dq_dof, rsi_ok))

        if not clips:
            raise RuntimeError("No Q1 motion clips found for AMP bank")

        # Pack into flat GPU arrays with sampling weights per valid transition
        amp_s0, amp_s1, probs = [], [], []
        rsi_z, rsi_rp_quat, rsi_v, rsi_w, rsi_qd, rsi_dqd = [], [], [], [], [], []
        for weight, z, q_wxyz, v_local, w_local, q_dof, dq_dof, rsi_ok in clips:
            feat = build_amp_features(q_wxyz, v_local, w_local, q_dof, dq_dof)
            n_tr = len(feat) - 1
            amp_s0.append(feat[:-1])
            amp_s1.append(feat[1:])
            probs.append(np.full(n_tr, weight / n_tr, dtype=np.float64))
            if rsi_ok:
                # Strip yaw from q_wxyz so RSI can apply arbitrary world yaw cleanly
                w, x, y, qz = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
                yaw = np.arctan2(2.0 * (w * qz + x * y), 1.0 - 2.0 * (y * y + qz * qz))
                half = -0.5 * yaw
                q_inv_yaw = np.stack([np.cos(half), np.zeros_like(half), np.zeros_like(half), np.sin(half)], axis=-1)
                q_rp = quat_mul_np(q_inv_yaw, q_wxyz)
                q_rp /= np.linalg.norm(q_rp, axis=-1, keepdims=True).clip(1e-8)
                rsi_z.append(z)
                rsi_rp_quat.append(q_rp)
                rsi_v.append(v_local)
                rsi_w.append(w_local)
                rsi_qd.append(q_dof)
                rsi_dqd.append(dq_dof)

        s0 = np.concatenate(amp_s0, axis=0)
        s1 = np.concatenate(amp_s1, axis=0)
        p_arr = np.concatenate(probs, axis=0)
        p_arr /= p_arr.sum()

        self.amp_transitions = torch.from_numpy(np.concatenate([s0, s1], axis=-1)).to(device)
        self.amp_probs = torch.from_numpy(p_arr.astype(np.float32)).to(device)
        self.amp_cdf = torch.cumsum(self.amp_probs, dim=0)
        self.amp_cdf[-1] = 1.0

        self.rsi_z = torch.from_numpy(np.concatenate(rsi_z, axis=0).astype(np.float32)).to(device)
        self.rsi_rp_quat = torch.from_numpy(np.concatenate(rsi_rp_quat, axis=0).astype(np.float32)).to(device)
        self.rsi_v_local = torch.from_numpy(np.concatenate(rsi_v, axis=0).astype(np.float32)).to(device)
        self.rsi_w_local = torch.from_numpy(np.concatenate(rsi_w, axis=0).astype(np.float32)).to(device)
        self.rsi_q_dof = torch.from_numpy(np.concatenate(rsi_qd, axis=0).astype(np.float32)).to(device)
        self.rsi_dq_dof = torch.from_numpy(np.concatenate(rsi_dqd, axis=0).astype(np.float32)).to(device)
        self.num_transitions = len(self.amp_transitions)
        self.num_rsi = len(self.rsi_z)
        print(f"[Q1AMPBank] Loaded {len(clips)} clips -> {self.num_transitions} AMP transitions, {self.num_rsi} RSI poses", flush=True)

    @torch.no_grad()
    def sample_amp(self, batch_size: int) -> torch.Tensor:
        u = torch.rand(batch_size, device=self.device)
        idx = torch.searchsorted(self.amp_cdf, u).clamp(0, self.num_transitions - 1)
        return self.amp_transitions[idx]

    @torch.no_grad()
    def sample_rsi(self, n: int):
        idx = torch.randint(0, self.num_rsi, (n,), device=self.device)
        return (
            self.rsi_z[idx],
            self.rsi_rp_quat[idx],
            self.rsi_v_local[idx],
            self.rsi_w_local[idx],
            self.rsi_q_dof[idx],
            self.rsi_dq_dof[idx],
        )
