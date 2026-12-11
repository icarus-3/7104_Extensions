"""GPU-parallel phase-free Q1 3-pole S-weave Dribble-Slalom RL environment (MuJoCo Warp 3.17.0).

Exact physical parity with official Q1Runner + shadow_dynamics_v2.cc:
  - Uses field-imu.xml (36 qpos, 34 qvel, 22 actuators, 3 poles, soccer ball)
  - Fused 10-substep 500 Hz speed-torque PD Warp kernel inside ONE CUDA Graph
  - Exact post-pole3-finish-v2 stage machine (pole clearances [0.23, 0.85] m, drop
    ball possession constraint after ball clears Pole 3, joint finish at x >= 2.9224544 m)
  - Full initial state generalization (random robot XY, random robot yaw +-180 deg,
    random ball XY, multi-stage RSI, and strong 360-deg mid-course pelvis/ball impulses)
  - Stage 2 vision-ready observation split: 272-dim onboard proprio history + 33-dim local task obs
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mujoco
import warp as wp
import mujoco_warp as mjw

from amp_bank import Q1AMPBank, DEFAULT_DOF_POS


# Official Q1 course constants (matching score_course.py & referee_v2.py)
ORIGIN_XY = (-3.1899763, 2.40265009)
GATES_XY = (
    (-2.000, 2.418),  # Pole 1: pass LEFT  (+1)
    ( 0.024, 2.546),  # Pole 2: pass RIGHT (-1)
    ( 1.839, 2.517),  # Pole 3: pass LEFT  (+1)
)
GATE_SIGNS = (1.0, -1.0, 1.0)
END_XY = (2.9224544, 2.48574656)
END_HALF_WIDTH = 0.50
CONTROL_RADIUS = 0.45
BALL_RADIUS = 0.10
POLE_RADIUS = 0.04
PELVIS_MASS = 16.917288
BALL_MASS = 0.43
DT_CTRL = 0.02
DECIMATION = 10
ACTION_SCALE = 0.5
HISTORY_LEN = 5

# Exact shadow_dynamics_v2.cc / field-imu.xml actuator constants
KP_NOMINAL = np.array([
    40., 40., 40., 40., 20., 10.,
    40., 40., 40., 40., 20., 10.,
    80., 80.,
    80., 80., 80., 80., 80., 80., 80., 80.,
], dtype=np.float32)

KD_NOMINAL = np.array([
    1., 1., 1., 1., 1., 1.,
    1., 1., 1., 1., 1., 1.,
    2., 2.,
    2., 2., 2., 2., 2., 2., 2., 2.,
], dtype=np.float32)

TORQUE_PEAK = np.array([
    34., 34., 34., 34., 21., 21.,
    34., 34., 34., 34., 21., 21.,
    34., 34.,
    21., 21., 21., 21., 21., 21., 21., 21.,
], dtype=np.float32)

TORQUE_KNEE = np.array([
    7.5, 7.5, 7.5, 7.5, 8., 8.,
    7.5, 7.5, 7.5, 7.5, 8., 8.,
    7.5, 7.5,
    8., 8., 8., 8., 8., 8., 8., 8.,
], dtype=np.float32)

TORQUE_CUTOFF = np.array([
    17., 17., 17., 17., 16., 16.,
    17., 17., 17., 17., 16., 16.,
    17., 17.,
    16., 16., 16., 16., 16., 16., 16., 16.,
], dtype=np.float32)

CTRL_LIMIT = np.array([
    36., 36., 36., 36., 22., 22.,
    36., 36., 36., 36., 22., 22.,
    36., 36.,
    22., 22., 22., 22., 22., 22., 22., 22.,
], dtype=np.float32)


@wp.kernel
def apply_speed_torque_pd_kernel(
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    target_q: wp.array2d(dtype=wp.float32),
    kp_env: wp.array2d(dtype=wp.float32),
    kd_env: wp.array2d(dtype=wp.float32),
    peak: wp.array(dtype=wp.float32),
    knee: wp.array(dtype=wp.float32),
    cutoff: wp.array(dtype=wp.float32),
    ctrl_lim: wp.array(dtype=wp.float32),
    ctrl_out: wp.array2d(dtype=wp.float32),
):
    w, j = wp.tid()
    q = qpos[w, 7 + j]
    v = qvel[w, 6 + j]
    torque = kp_env[w, j] * (target_q[w, j] - q) - kd_env[w, j] * v
    pk = peak[j]
    kn = knee[j]
    co = cutoff[j]
    slope = pk / (co - kn)
    lo = wp.clamp(-pk - slope * (v + kn), -pk, 0.0)
    hi = wp.clamp(pk - slope * (v - kn), 0.0, pk)
    tau = wp.clamp(torque, lo, hi)
    lim = ctrl_lim[j]
    ctrl_out[w, j] = wp.clamp(tau, -lim, lim)


def quat_rotate_inverse_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector v from world to local frame given WXYZ unit quaternion q."""
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def quat_mul_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], dim=-1)


def yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot2d_inv(v: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor) -> torch.Tensor:
    """Rotate 2D world vector (..., 2) into local heading frame."""
    vx, vy = v[..., 0], v[..., 1]
    return torch.stack([cos_y * vx + sin_y * vy, -sin_y * vx + cos_y * vy], dim=-1)


def rot2d_fwd(v: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor) -> torch.Tensor:
    vx, vy = v[..., 0], v[..., 1]
    return torch.stack([cos_y * vx - sin_y * vy, sin_y * vx + cos_y * vy], dim=-1)


class Q1SlalomWarpEnv:
    """Vectorized 8192-env GPU Q1 3-pole dribble-slalom environment."""

    PROPRIO_DIM = 50
    HISTORY_LEN = HISTORY_LEN
    TASK_OBS_DIM = 33
    ACTION_DIM = 22
    ACTOR_OBS_DIM = PROPRIO_DIM * HISTORY_LEN + ACTION_DIM + TASK_OBS_DIM  # 250 + 22 + 33 = 305
    CRITIC_EXTRA_DIM = 24
    CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM  # 329
    AMP_DIM = Q1AMPBank.AMP_DIM  # 53 (transition = 106)

    def __init__(
        self,
        repo_root: Path,
        num_envs: int = 8192,
        device: str = "cuda:0",
        max_episode_steps: int = 675,
        enable_dr: bool = True,
        seed: int = 42,
    ):
        self.repo_root = Path(repo_root)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.max_episode_steps = int(max_episode_steps)
        self.enable_dr = bool(enable_dr)
        self.difficulty = 0.0  # ramped [0.0 -> 1.0] by trainer curriculum

        torch.manual_seed(seed)
        np.random.seed(seed)

        xml_path = self.repo_root / "experiments/dsps_gpu_rl_amp_slalom/plant/field-imu.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing {xml_path}; generate via make_imu_runner first.")

        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_data0 = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data0)

        # Load exact nominal course_start qpos/qvel
        nref = np.load(self.repo_root / "experiments/dsps_multistep_tvlqr_dagger/results/nominal_reference.npz", allow_pickle=False)
        self.nominal_qpos0 = torch.from_numpy(nref["qpos_ref"][0].astype(np.float32)).to(self.device)
        self.nominal_qvel0 = torch.from_numpy(nref["qvel_ref"][0].astype(np.float32)).to(self.device)

        # Load AMP + RSI bank
        self.amp_bank = Q1AMPBank(self.repo_root, self.device)

        # Initialize MuJoCo Warp on dedicated CUDA stream shared with PyTorch
        wp.init()
        self.torch_stream = torch.cuda.Stream(device=self.device)
        self.torch_stream.wait_stream(torch.cuda.current_stream(self.device))
        torch.cuda.set_stream(self.torch_stream)
        self.wp_stream = wp.stream_from_torch(self.torch_stream)

        dr_fields = ("body_mass", "geom_friction") if self.enable_dr else ()
        with wp.ScopedStream(self.wp_stream):
            if dr_fields:
                self.mw = mjw.put_model(self.mj_model, batch_sizes={k: self.num_envs for k in dr_fields})
            else:
                self.mw = mjw.put_model(self.mj_model)
            self.dw = mjw.make_data(self.mj_model, nworld=self.num_envs, nconmax=48, njmax=192)

        # Direct zero-copy GPU views
        self.qpos = wp.to_torch(self.dw.qpos)            # (N, 36)
        self.qvel = wp.to_torch(self.dw.qvel)            # (N, 34)
        self.ctrl = wp.to_torch(self.dw.ctrl)            # (N, 22)
        self.xpos = wp.to_torch(self.dw.xpos)            # (N, 28, 3)
        self.xmat = wp.to_torch(self.dw.xmat)            # (N, 28, 3, 3)
        self.xfrc = wp.to_torch(self.dw.xfrc_applied)    # (N, 28, 6)
        self.overflow = wp.to_torch(self.dw.overflow) if hasattr(self.dw, "overflow") else None

        if self.enable_dr:
            self.wp_body_mass = wp.to_torch(self.mw.body_mass)          # (N, 28)
            self.wp_geom_friction = wp.to_torch(self.mw.geom_friction)  # (N, 113, 3)
            self.base_body_mass = torch.from_numpy(self.mj_model.body_mass.astype(np.float32)).to(self.device)
            self.base_geom_friction = torch.from_numpy(self.mj_model.geom_friction.astype(np.float32)).to(self.device)

        # Fixed-address GPU buffers for fused 10-substep PD CUDA graph
        self.default_dof_pos = torch.from_numpy(DEFAULT_DOF_POS).to(self.device)
        self.c_default = 2.0 * self.default_dof_pos  # motor_action = c_default + policy_action
        self.kp_nom = torch.from_numpy(KP_NOMINAL).to(self.device)
        self.kd_nom = torch.from_numpy(KD_NOMINAL).to(self.device)

        self.target_q_t = self.default_dof_pos.unsqueeze(0).repeat(self.num_envs, 1).contiguous()
        self.kp_env_t = self.kp_nom.unsqueeze(0).repeat(self.num_envs, 1).contiguous()
        self.kd_env_t = self.kd_nom.unsqueeze(0).repeat(self.num_envs, 1).contiguous()
        self.peak_t = torch.from_numpy(TORQUE_PEAK).to(self.device).contiguous()
        self.knee_t = torch.from_numpy(TORQUE_KNEE).to(self.device).contiguous()
        self.cutoff_t = torch.from_numpy(TORQUE_CUTOFF).to(self.device).contiguous()
        self.ctrl_lim_t = torch.from_numpy(CTRL_LIMIT).to(self.device).contiguous()

        self.target_q_wp = wp.from_torch(self.target_q_t)
        self.kp_env_wp = wp.from_torch(self.kp_env_t)
        self.kd_env_wp = wp.from_torch(self.kd_env_t)
        self.peak_wp = wp.from_torch(self.peak_t)
        self.knee_wp = wp.from_torch(self.knee_t)
        self.cutoff_wp = wp.from_torch(self.cutoff_t)
        self.ctrl_lim_wp = wp.from_torch(self.ctrl_lim_t)

        # Course geometry tensors
        self.gates_xy = torch.tensor(GATES_XY, dtype=torch.float32, device=self.device)      # (3, 2)
        self.gate_signs = torch.tensor(GATE_SIGNS, dtype=torch.float32, device=self.device)  # (3,)
        self.end_xy = torch.tensor(END_XY, dtype=torch.float32, device=self.device)          # (2,)
        # Outer apex waypoints for stages 0, 1, 2, 3 (clearance = 0.48 m right in middle of [0.23, 0.85])
        self.apex_xy = torch.tensor([
            [-2.000, 2.418 + 0.48],  # W_P1
            [ 0.024, 2.546 - 0.48],  # W_P2
            [ 1.839, 2.517 + 0.48],  # W_P3
            [ 3.200, 2.500],         # W_FINISH
        ], dtype=torch.float32, device=self.device)
        # Precomputed polyline remaining distances from each apex to finish
        d23 = torch.linalg.norm(self.apex_xy[3] - self.apex_xy[2])
        d12 = torch.linalg.norm(self.apex_xy[2] - self.apex_xy[1])
        d01 = torch.linalg.norm(self.apex_xy[1] - self.apex_xy[0])
        self.apex_rem_dist = torch.stack([d01 + d12 + d23, d12 + d23, d23, torch.zeros_like(d23)])

        self.g_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device).expand(self.num_envs, 3)

        # Episode state buffers
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.common_step = 0
        self.cohort = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0=rand, 1=official, 2=rsi
        self.ball_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)   # 0,1,2,3
        self.robot_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0,1,2,3
        self.ball_finished = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.robot_finished = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.acquired = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.max_gap_pre_p3 = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self.prev_ball_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.prev_robot_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.prev_ball_dist_to_go = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_robot_to_ideal = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_robot_to_end = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_action = torch.zeros(self.num_envs, self.ACTION_DIM, dtype=torch.float32, device=self.device)
        self.prev_prev_action = torch.zeros(self.num_envs, self.ACTION_DIM, dtype=torch.float32, device=self.device)
        self.proprio_hist = torch.zeros(self.num_envs, HISTORY_LEN, self.PROPRIO_DIM, dtype=torch.float32, device=self.device)
        self.prev_amp_obs = torch.zeros(self.num_envs, self.AMP_DIM, dtype=torch.float32, device=self.device)
        self.prev_feet_pos = torch.zeros(self.num_envs, 2, 3, dtype=torch.float32, device=self.device)

        # Dribble touch-chain tracker
        self.in_foot_touch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ticks_since_touch = torch.full((self.num_envs,), 20, dtype=torch.long, device=self.device)
        self.last_touch_ball_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.prev_bvel = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.ball_free_roll_accum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.has_touched_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.p1_retouch_cnt = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.p2_retouch_cnt = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Active external push force buffer (for critic obs + 1-tick application)
        self.push_force_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.next_push_tick = torch.randint(40, 140, (self.num_envs,), device=self.device)
        self.next_ball_kick_tick = torch.randint(100, 260, (self.num_envs,), device=self.device)

        # Rolling episode telemetry
        self.ep_success_ema = 0.0
        self.ep_p1_ema = 0.0
        self.ep_p2_ema = 0.0
        self.ep_p3_ema = 0.0
        self.ep_fall_ema = 0.0
        self.ep_pole_hit_ema = 0.0
        self.ep_len_ema = 50.0
        self.fc_succ_ema = 0.0
        self.fc_p1_ema = 0.0

        # Build CUDA graphs (forward graph + fused 10-substep PD step graph)
        self._build_cuda_graphs()

        # Initial reset of all environments
        self.reset_all()

    def _build_cuda_graphs(self):
        wp.synchronize()
        with wp.ScopedStream(self.wp_stream):
            # Warmup compilation outside capture
            mjw.forward(self.mw, self.dw)
            wp.launch(
                apply_speed_torque_pd_kernel,
                dim=(self.num_envs, self.ACTION_DIM),
                inputs=[
                    self.dw.qpos, self.dw.qvel, self.target_q_wp,
                    self.kp_env_wp, self.kd_env_wp,
                    self.peak_wp, self.knee_wp, self.cutoff_wp, self.ctrl_lim_wp,
                ],
                outputs=[self.dw.ctrl],
            )
            mjw.step(self.mw, self.dw)
            mjw.forward(self.mw, self.dw)

            # Capture forward graph
            with wp.ScopedCapture(stream=self.wp_stream) as cap_fwd:
                mjw.forward(self.mw, self.dw)
            self.fwd_graph = cap_fwd.graph

            # Capture fused 10-substep exact 500 Hz PD + mjw.step + final forward
            with wp.ScopedCapture(stream=self.wp_stream) as cap_step:
                for _ in range(DECIMATION):
                    wp.launch(
                        apply_speed_torque_pd_kernel,
                        dim=(self.num_envs, self.ACTION_DIM),
                        inputs=[
                            self.dw.qpos, self.dw.qvel, self.target_q_wp,
                            self.kp_env_wp, self.kd_env_wp,
                            self.peak_wp, self.knee_wp, self.cutoff_wp, self.ctrl_lim_wp,
                        ],
                        outputs=[self.dw.ctrl],
                    )
                    mjw.step(self.mw, self.dw)
                mjw.forward(self.mw, self.dw)
            self.step_graph = cap_step.graph

            if self.enable_dr:
                mjw.set_const(self.mw, self.dw)
                with wp.ScopedCapture(stream=self.wp_stream) as cap_const:
                    mjw.set_const(self.mw, self.dw)
                self.const_graph = cap_const.graph

    def _run_forward(self):
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def refresh_physics_dr(self):
        if not self.enable_dr:
            return
        dr_s = max(0.0, (float(self.difficulty) - 0.15) / 0.85)
        if dr_s > 0.0:
            m_s = 1.0 + (2.0 * torch.rand(self.num_envs, 1, device=self.device) - 1.0) * (0.06 * dr_s)
            f_s = 1.0 + (2.0 * torch.rand(self.num_envs, 1, 1, device=self.device) - 1.0) * (0.15 * dr_s)
            self.wp_body_mass.copy_(self.base_body_mass.unsqueeze(0) * m_s)
            self.wp_geom_friction.copy_(self.base_geom_friction.unsqueeze(0) * f_s)
        else:
            self.wp_body_mass.copy_(self.base_body_mass.unsqueeze(0))
            self.wp_geom_friction.copy_(self.base_geom_friction.unsqueeze(0))
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.const_graph)

    def _run_step_10x(self):
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.step_graph)

    def _compute_target_waypoint_and_dist(self, ball_xy: torch.Tensor, stage: torch.Tensor):
        """Smooth, detour-guarded S-weave target waypoint and remaining distance-to-go."""
        s = stage.clamp(0, 3)
        wp_xy = self.apex_xy[s].clone()  # (N, 2)
        rem = self.apex_rem_dist[s].clone()

        # Detour guards prevent driving the ball straight into the back/wrong side of a pole
        # Stage 0 (Pole 1 left +1): if x > -2.35 and y < 2.65 -> route around [-2.45, 2.90]
        m0 = (s == 0) & (ball_xy[:, 0] > -2.35) & (ball_xy[:, 1] < 2.65)
        wp_xy[m0, 0] = -2.45
        wp_xy[m0, 1] = 2.90

        # Stage 1 (Pole 2 right -1): if x > -0.35 and y > 2.30 -> route around [-0.45, 2.05]
        m1 = (s == 1) & (ball_xy[:, 0] > -0.35) & (ball_xy[:, 1] > 2.30)
        wp_xy[m1, 0] = -0.45
        wp_xy[m1, 1] = 2.05

        # Stage 2 (Pole 3 left +1): if x > 1.45 and y < 2.75 -> route around [1.35, 3.00]
        m2 = (s == 2) & (ball_xy[:, 0] > 1.45) & (ball_xy[:, 1] < 2.75)
        wp_xy[m2, 0] = 1.35
        wp_xy[m2, 1] = 3.00

        # Distance-to-go uses exact apex distance + remaining polyline
        apex_cur = self.apex_xy[s]
        detour = m0 | m1 | m2
        d_direct = torch.linalg.norm(apex_cur - ball_xy, dim=-1)
        d_detour = torch.linalg.norm(wp_xy - ball_xy, dim=-1) + torch.linalg.norm(apex_cur - wp_xy, dim=-1)
        dist_to_go = torch.where(detour, d_detour, d_direct) + rem
        return wp_xy, dist_to_go

    @torch.no_grad()
    def reset_all(self):
        ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(ids)
        return self.get_observations()

    @torch.no_grad()
    def reset_idx(self, ids: torch.Tensor):
        n = len(ids)
        if n == 0:
            return
        dev = self.device
        diff = float(self.difficulty)

        # Assign parallel cohorts:
        #   30% Cohort 0: Full-course generalized random start (random robot XY, yaw +-180, ball XY)
        #   20% Cohort 1: Official start (half exact nominal, half jittered around official start)
        #   50% Cohort 2: Multi-stage RSI across all 4 segments (Stage 0/1/2/3)
        u_coh = torch.rand(n, device=dev)
        # Shift from 50% RSI early to 30% RSI at full difficulty -> 70% full end-to-end courses!
        p_c0 = 0.30 + 0.15 * diff
        p_c1 = 0.20 + 0.05 * diff
        coh = torch.where(u_coh < p_c0, 0, torch.where(u_coh < (p_c0 + p_c1), 1, 2))
        self.cohort[ids] = coh

        # Sample dynamically balanced RSI poses from AMP bank
        rsi_z, rsi_rp_q, rsi_v_loc, rsi_w_loc, rsi_qd, rsi_dqd = self.amp_bank.sample_rsi(n)

        # Blend 25% neutral stance / 75% RSI walking/turning poses (always valid at diff=0 too)
        use_stand = torch.rand(n, device=dev) < (0.40 - 0.20 * diff)
        q_dof = torch.where(use_stand[:, None], self.default_dof_pos.unsqueeze(0).expand(n, -1), rsi_qd)
        dq_dof = torch.where(use_stand[:, None], torch.zeros_like(rsi_dqd), rsi_dqd)
        base_z = torch.where(use_stand, torch.full((n,), 0.425, device=dev), rsi_z.clamp(0.39, 0.46))
        rp_q = torch.where(
            use_stand[:, None],
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 4),
            rsi_rp_q,
        )
        v_loc = torch.where(use_stand[:, None], torch.zeros_like(rsi_v_loc), rsi_v_loc)
        w_loc = torch.where(use_stand[:, None], torch.zeros_like(rsi_w_loc), rsi_w_loc)

        # Small joint noise for robustness
        q_dof = q_dof + 0.04 * (0.5 + 0.5 * diff) * torch.randn_like(q_dof)
        dq_dof = dq_dof + 0.10 * (0.5 + 0.5 * diff) * torch.randn_like(dq_dof)

        # Initialize robot XY, yaw, ball XY, and stages by cohort
        rx = torch.empty(n, device=dev)
        ry = torch.empty(n, device=dev)
        ryaw = torch.empty(n, device=dev)
        bx = torch.empty(n, device=dev)
        by = torch.empty(n, device=dev)
        b_stage = torch.zeros(n, dtype=torch.long, device=dev)
        r_stage = torch.zeros(n, dtype=torch.long, device=dev)

        # --- Cohort 0: Generalized Random Start before Pole 1 ---
        m0 = coh == 0
        n0 = int(m0.sum())
        if n0 > 0:
            rx0 = -3.45 + 0.85 * torch.rand(n0, device=dev)   # [-3.45, -2.60]
            ry0 = 1.90 + 1.15 * torch.rand(n0, device=dev)    # [1.90, 3.05]
            # Target yaw toward P1 left apex plus progressive +-180 deg randomization!
            aim = torch.atan2(2.898 - ry0, -2.000 - rx0)
            yaw_span = math.radians(25.0 + 155.0 * diff)      # +-25 deg -> +-180 deg!
            ryaw0 = aim + (2.0 * torch.rand(n0, device=dev) - 1.0) * yaw_span
            # Ball position around robot: progressive radius [0.23, 0.36 -> 0.85] & angle +-180 deg!
            b_rad = 0.23 + (0.14 + 0.50 * diff) * torch.rand(n0, device=dev)
            b_ang_span = math.radians(30.0 + 150.0 * diff)
            b_ang = aim + (2.0 * torch.rand(n0, device=dev) - 1.0) * b_ang_span
            bx0 = (rx0 + b_rad * torch.cos(b_ang)).clamp(-3.75, -2.25)
            by0 = (ry0 + b_rad * torch.sin(b_ang)).clamp(1.65, 3.25)
            # Ensure ball doesn't overlap robot (<0.21m)
            dx0, dy0 = bx0 - rx0, by0 - ry0
            d0 = torch.hypot(dx0, dy0).clamp_min(1e-4)
            too_close = d0 < 0.22
            bx0 = torch.where(too_close, rx0 + 0.24 * dx0 / d0, bx0)
            by0 = torch.where(too_close, ry0 + 0.24 * dy0 / d0, by0)
            rx[m0], ry[m0], ryaw[m0], bx[m0], by[m0] = rx0, ry0, ryaw0, bx0, by0

        # --- Cohort 1: Official Course Start + Perturbed Official Start ---
        m1 = coh == 1
        n1 = int(m1.sum())
        if n1 > 0:
            exact = torch.rand(n1, device=dev) < 0.50
            jxy = 0.32 * (0.25 + 0.75 * diff)
            jyaw = math.radians(15.0 + 60.0 * diff)
            rx1 = torch.where(exact, torch.full((n1,), ORIGIN_XY[0], device=dev),
                              ORIGIN_XY[0] + (2.0 * torch.rand(n1, device=dev) - 1.0) * jxy)
            ry1 = torch.where(exact, torch.full((n1,), ORIGIN_XY[1], device=dev),
                              ORIGIN_XY[1] + (2.0 * torch.rand(n1, device=dev) - 1.0) * jxy)
            nom_yaw = float(yaw_from_quat_wxyz(self.nominal_qpos0[3:7]).item())
            ryaw1 = torch.where(exact, torch.full((n1,), nom_yaw, device=dev),
                                nom_yaw + (2.0 * torch.rand(n1, device=dev) - 1.0) * jyaw)
            bx_nom, by_nom = float(self.nominal_qpos0[29].item()), float(self.nominal_qpos0[30].item())
            bx1 = torch.where(exact, torch.full((n1,), bx_nom, device=dev),
                              rx1 + 0.26 + (2.0 * torch.rand(n1, device=dev) - 1.0) * (0.10 + 0.25 * diff))
            by1 = torch.where(exact, torch.full((n1,), by_nom, device=dev),
                              ry1 + (2.0 * torch.rand(n1, device=dev) - 1.0) * (0.15 + 0.25 * diff))
            # Enforce >=0.22m separation on jittered ones
            d1 = torch.hypot(bx1 - rx1, by1 - ry1).clamp_min(1e-4)
            tc1 = (~exact) & (d1 < 0.22)
            bx1 = torch.where(tc1, rx1 + 0.25 * (bx1 - rx1) / d1, bx1)
            by1 = torch.where(tc1, ry1 + 0.25 * (by1 - ry1) / d1, by1)
            rx[m1], ry[m1], ryaw[m1], bx[m1], by[m1] = rx1, ry1, ryaw1, bx1, by1

            # For exact official starts, overwrite with exact nominal_qpos0 / nominal_qvel0!
            exact_idx = ids[m1][exact]
            # (Applied after writing base tensors below)
        else:
            exact_idx = ids[:0]

        # --- Cohort 2: Multi-Stage RSI across all 4 S-Weave Segments ---
        m2 = coh == 2
        n2 = int(m2.sum())
        if n2 > 0:
            # Sample stage: 30% stage 0, 30% stage 1, 24% stage 2, 16% stage 3
            us = torch.rand(n2, device=dev)
            st = torch.where(us < 0.30, 0, torch.where(us < 0.60, 1, torch.where(us < 0.84, 2, 3)))
            # Anchor segments along the clean S-curve
            p_start = torch.tensor([
                [-3.20, 2.40],
                [-1.75, 2.86],
                [ 0.28, 2.08],
                [ 1.95, 2.92],
            ], device=dev)[st]
            p_end = torch.tensor([
                [-2.20, 2.88],
                [-0.22, 2.10],
                [ 1.62, 2.94],
                [ 2.65, 2.55],
            ], device=dev)[st]
            alpha = torch.rand(n2, device=dev)
            base_xy = p_start + alpha[:, None] * (p_end - p_start)
            base_xy[:, 1] += (2.0 * torch.rand(n2, device=dev) - 1.0) * 0.22
            seg_dir = p_end - p_start
            seg_yaw = torch.atan2(seg_dir[:, 1], seg_dir[:, 0])
            yaw_jit = math.radians(25.0 + 75.0 * diff)
            ryaw2 = seg_yaw + (2.0 * torch.rand(n2, device=dev) - 1.0) * yaw_jit
            rx2, ry2 = base_xy[:, 0], base_xy[:, 1]

            # Place ball ahead of robot along seg_yaw (with jitter)
            b_dist = 0.24 + (0.12 + 0.28 * diff) * torch.rand(n2, device=dev)
            b_ang = seg_yaw + (2.0 * torch.rand(n2, device=dev) - 1.0) * math.radians(35.0 + 55.0 * diff)
            bx2 = rx2 + b_dist * torch.cos(b_ang)
            by2 = ry2 + b_dist * torch.sin(b_ang)
            # For stage 3, ensure ball is already past Pole 3 (x >= 1.88) and let half have robot slightly before P3!
            is_s3 = st == 3
            bx2 = torch.where(is_s3, bx2.clamp(min=1.90, max=2.82), bx2)
            # Push away from all 3 poles by >= 0.28 m
            for px, py in GATES_XY:
                d_r = torch.hypot(rx2 - px, ry2 - py)
                near_r = d_r < 0.28
                if near_r.any():
                    rx2 = torch.where(near_r, px + 0.30 * (rx2 - px) / d_r.clamp_min(1e-3), rx2)
                    ry2 = torch.where(near_r, py + 0.30 * (ry2 - py) / d_r.clamp_min(1e-3), ry2)
                d_b = torch.hypot(bx2 - px, by2 - py)
                near_b = d_b < 0.24
                if near_b.any():
                    bx2 = torch.where(near_b, px + 0.26 * (bx2 - px) / d_b.clamp_min(1e-3), bx2)
                    by2 = torch.where(near_b, py + 0.26 * (by2 - py) / d_b.clamp_min(1e-3), by2)
            # Re-enforce ball not inside robot
            d2 = torch.hypot(bx2 - rx2, by2 - ry2).clamp_min(1e-4)
            tc2 = d2 < 0.22
            bx2 = torch.where(tc2, rx2 + 0.25 * (bx2 - rx2) / d2, bx2)
            by2 = torch.where(tc2, ry2 + 0.25 * (by2 - ry2) / d2, by2)

            rx[m2], ry[m2], ryaw[m2], bx[m2], by[m2] = rx2, ry2, ryaw2, bx2, by2
            b_stage[m2] = st
            r_stage[m2] = st

        # Compose WXYZ pelvis quaternion: q_yaw * q_rp
        half = 0.5 * ryaw
        q_yaw = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=-1)
        q_wxyz = quat_mul_torch(q_yaw, rp_q)
        q_wxyz = q_wxyz / torch.linalg.norm(q_wxyz, dim=-1, keepdim=True).clamp_min(1e-8)

        # Rotate local RSI velocity to world linear velocity
        cy, sy = torch.cos(ryaw), torch.sin(ryaw)
        v_world_xy = rot2d_fwd(v_loc[:, :2], cy, sy)
        v_world = torch.cat([v_world_xy, v_loc[:, 2:3]], dim=-1)

        # Write qpos & qvel into MuJoCo Warp buffers
        self.qpos[ids, 0] = rx
        self.qpos[ids, 1] = ry
        self.qpos[ids, 2] = base_z
        self.qpos[ids, 3:7] = q_wxyz
        self.qpos[ids, 7:29] = q_dof
        self.qpos[ids, 29] = bx
        self.qpos[ids, 30] = by
        self.qpos[ids, 31] = BALL_RADIUS
        self.qpos[ids, 32] = 1.0
        self.qpos[ids, 33:36] = 0.0

        self.qvel[ids, 0:3] = v_world
        self.qvel[ids, 3:6] = w_loc
        self.qvel[ids, 6:28] = dq_dof
        # Small initial ball velocity only for stage 3 or slight rolling RSI
        self.qvel[ids, 28:34] = 0.0
        if n2 > 0:
            s3_mask = ids[m2][b_stage[m2] == 3]
            if len(s3_mask) > 0:
                self.qvel[s3_mask, 28] = 0.3 + 0.7 * torch.rand(len(s3_mask), device=dev)

        # Exact official course_start overrides
        if len(exact_idx) > 0:
            self.qpos[exact_idx] = self.nominal_qpos0.unsqueeze(0)
            self.qvel[exact_idx] = self.nominal_qvel0.unsqueeze(0)

        self.xfrc[ids] = 0.0
        self.push_force_xy[ids] = 0.0
        self.target_q_t[ids] = self.qpos[ids, 7:29]

        # Domain Randomization (mild, ramps smoothly with diff)
        if self.enable_dr:
            dr_s = max(0.0, (diff - 0.15) / 0.85)
            kp_s = 1.0 + (2.0 * torch.rand(n, 22, device=dev) - 1.0) * (0.08 * dr_s)
            kd_s = 1.0 + (2.0 * torch.rand(n, 22, device=dev) - 1.0) * (0.10 * dr_s)
            self.kp_env_t[ids] = self.kp_nom.unsqueeze(0) * kp_s
            self.kd_env_t[ids] = self.kd_nom.unsqueeze(0) * kd_s
            # (mass/friction DR refreshed periodically via refresh_physics_dr() with set_const)

        # Refresh kinematics
        self._run_forward()

        # Reset episode bookkeeping
        self.step_count[ids] = 0
        self.ball_stage[ids] = b_stage
        self.robot_stage[ids] = r_stage
        self.ball_finished[ids] = False
        self.robot_finished[ids] = False

        rxy = self.qpos[ids, 0:2]
        bxy = self.qpos[ids, 29:31]
        gap0 = torch.linalg.norm(rxy - bxy, dim=-1)
        self.acquired[ids] = gap0 <= 0.42
        self.max_gap_pre_p3[ids] = torch.where(self.acquired[ids], gap0, torch.zeros_like(gap0))

        self.prev_robot_xy[ids] = rxy
        self.prev_ball_xy[ids] = bxy
        wp_xy, d_go = self._compute_target_waypoint_and_dist(bxy, b_stage)
        self.prev_ball_dist_to_go[ids] = d_go
        dir_wp = wp_xy - bxy
        dir_wp = dir_wp / torch.linalg.norm(dir_wp, dim=-1, keepdim=True).clamp_min(1e-4)
        ideal_r = bxy - 0.24 * dir_wp
        self.prev_robot_to_ideal[ids] = torch.linalg.norm(ideal_r - rxy, dim=-1)
        self.prev_robot_to_end[ids] = torch.linalg.norm(self.end_xy.unsqueeze(0) - rxy, dim=-1)

        init_act = (self.qpos[ids, 7:29] - self.default_dof_pos.unsqueeze(0)) / ACTION_SCALE
        self.prev_action[ids] = init_act.clamp(-4.0, 4.0)
        self.prev_prev_action[ids] = self.prev_action[ids]

        self.in_foot_touch[ids] = False
        self.ticks_since_touch[ids] = 20
        self.last_touch_ball_xy[ids] = bxy
        self.prev_bvel[ids] = self.qvel[ids, 28:30]
        self.ball_free_roll_accum[ids] = 0.0
        self.has_touched_once[ids] = False
        self.p1_retouch_cnt[ids] = torch.where(b_stage >= 1, 3, 0)
        self.p2_retouch_cnt[ids] = torch.where(b_stage >= 2, 3, 0)

        self.next_push_tick[ids] = torch.randint(35, 160, (n,), device=dev)
        self.next_ball_kick_tick[ids] = torch.randint(90, 260, (n,), device=dev)

        # Fill 5-frame proprio history + prev_amp_obs + prev_feet_pos cleanly
        prop_all = self._compute_proprio_frame()
        self.proprio_hist[ids] = prop_all[ids].unsqueeze(1).expand(-1, HISTORY_LEN, -1)
        amp_all = self._compute_amp_obs()
        self.prev_amp_obs[ids] = amp_all[ids]
        self.prev_feet_pos[ids] = self.xpos[ids][:, [7, 13], :]

    def _compute_proprio_frame(self) -> torch.Tensor:
        """50-dim onboard proprio frame — 100% identical to src/sim.py Sensors.observe!"""
        q_wxyz = self.qpos[:, 3:7]
        proj_g = quat_rotate_inverse_torch(q_wxyz, self.g_world)
        ang_vel = self.qvel[:, 3:6] * 0.25
        dof_pos = self.qpos[:, 7:29] - self.default_dof_pos.unsqueeze(0)
        dof_vel = self.qvel[:, 6:28] * 0.1
        return torch.cat([dof_pos, dof_vel, proj_g, ang_vel], dim=-1)

    def _compute_amp_obs(self) -> torch.Tensor:
        """53-dim local-frame AMP observation matching Q1AMPBank."""
        q_wxyz = self.qpos[:, 3:7]
        proj_g = quat_rotate_inverse_torch(q_wxyz, self.g_world)
        v_local = quat_rotate_inverse_torch(q_wxyz, self.qvel[:, 0:3]).clamp(-4.0, 4.0)
        w_local = self.qvel[:, 3:6].clamp(-10.0, 10.0) * 0.25
        q_dof = self.qpos[:, 7:29]
        dq_dof = self.qvel[:, 6:28].clamp(-20.0, 20.0) * 0.1
        return torch.cat([proj_g, v_local, w_local, q_dof, dq_dof], dim=-1)

    @torch.no_grad()
    def get_observations(self):
        rxy = self.qpos[:, 0:2]
        bxy = self.qpos[:, 29:31]
        bz = self.qpos[:, 31:32]
        bvel = self.qvel[:, 28:30]
        q_wxyz = self.qpos[:, 3:7]
        yaw = yaw_from_quat_wxyz(q_wxyz)
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        # Ball relative in robot local heading frame
        ball_rel_w = bxy - rxy
        ball_rel_loc = rot2d_inv(ball_rel_w, cy, sy)
        ball_dist = torch.linalg.norm(ball_rel_w, dim=-1, keepdim=True)
        ball_dir_loc = ball_rel_loc / ball_dist.clamp_min(1e-4)
        ball_vel_loc = rot2d_inv(bvel, cy, sy)

        # Target waypoint in local frame
        wp_xy, _ = self._compute_target_waypoint_and_dist(bxy, self.ball_stage)
        wp_from_r_loc = rot2d_inv(wp_xy - rxy, cy, sy)
        wp_from_b_w = wp_xy - bxy
        wp_from_b_loc = rot2d_inv(wp_from_b_w, cy, sy)
        wp_dir_from_b_loc = wp_from_b_loc / torch.linalg.norm(wp_from_b_loc, dim=-1, keepdim=True).clamp_min(1e-4)

        # Active & next poles in local frame
        act_idx = self.ball_stage.clamp(0, 2)
        nxt_idx = (self.ball_stage + 1).clamp(0, 2)
        act_pole_loc = rot2d_inv(self.gates_xy[act_idx] - rxy, cy, sy)
        nxt_pole_loc = rot2d_inv(self.gates_xy[nxt_idx] - rxy, cy, sy)
        act_side = torch.where(self.ball_stage < 3, self.gate_signs[act_idx], torch.zeros_like(yaw)).unsqueeze(-1)

        # All 3 poles + finish line in local frame
        poles_rel_w = self.gates_xy.unsqueeze(0) - rxy.unsqueeze(1)  # (N, 3, 2)
        poles_rel_loc = rot2d_inv(poles_rel_w, cy.unsqueeze(1), sy.unsqueeze(1)).reshape(self.num_envs, 6)
        finish_rel_loc = rot2d_inv(self.end_xy.unsqueeze(0) - rxy, cy, sy)

        stage_oh = torch.nn.functional.one_hot(self.ball_stage.clamp(0, 3), num_classes=4).float()
        r_p3 = (self.robot_stage >= 3).float().unsqueeze(-1)
        acq = self.acquired.float().unsqueeze(-1)

        task_obs = torch.cat([
            (ball_rel_loc / 2.0).clamp(-3.0, 3.0),        # 2
            ball_dir_loc,                                  # 2
            ball_dist.clamp(0.0, 5.0),                     # 1
            (bz - BALL_RADIUS).clamp(-0.2, 1.0),           # 1
            ball_vel_loc.clamp(-4.0, 4.0),                 # 2
            (wp_from_r_loc / 2.0).clamp(-3.0, 3.0),        # 2
            (wp_from_b_loc / 2.0).clamp(-3.0, 3.0),        # 2
            wp_dir_from_b_loc,                             # 2
            (act_pole_loc / 2.0).clamp(-3.0, 3.0),         # 2
            act_side,                                      # 1
            (nxt_pole_loc / 2.0).clamp(-3.0, 3.0),         # 2
            (poles_rel_loc / 3.0).clamp(-3.0, 3.0),        # 6
            (finish_rel_loc / 3.0).clamp(-3.0, 3.0),       # 2
            stage_oh,                                      # 4
            r_p3,                                          # 1
            acq,                                           # 1
        ], dim=-1)  # total = 33

        actor_obs = torch.cat([
            self.proprio_hist.reshape(self.num_envs, -1),  # 250
            self.prev_action,                              # 22
            task_obs,                                      # 33
        ], dim=-1)  # 305

        # Asymmetric critic extra privileged observations (24 dims)
        v_local = quat_rotate_inverse_torch(q_wxyz, self.qvel[:, 0:3]).clamp(-4.0, 4.0)
        base_z = (self.qpos[:, 2:3] - 0.42).clamp(-0.5, 0.5)
        feet_pos = self.xpos[:, [7, 13], :]  # (N, 2, 3)
        feet_rel_w = feet_pos - self.qpos[:, 0:3].unsqueeze(1)
        feet_rel_loc_xy = rot2d_inv(feet_rel_w[:, :, :2], cy.unsqueeze(1), sy.unsqueeze(1))
        feet_rel_loc = torch.cat([feet_rel_loc_xy, feet_rel_w[:, :, 2:3]], dim=-1).reshape(self.num_envs, 6)
        feet_vel_w = (feet_pos - self.prev_feet_pos) / DT_CTRL
        feet_vel_loc_xy = rot2d_inv(feet_vel_w[:, :, :2], cy.unsqueeze(1), sy.unsqueeze(1))
        feet_vel_loc = torch.cat([feet_vel_loc_xy, feet_vel_w[:, :, 2:3]], dim=-1).reshape(self.num_envs, 6).clamp(-5.0, 5.0)
        feet_ground = (feet_pos[:, :, 2] < 0.065).float()  # (N, 2)

        d_rp = torch.linalg.norm(rxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1, keepdim=True)
        d_bp = torch.linalg.norm(bxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1, keepdim=True)
        push_loc = rot2d_inv(self.push_force_xy, cy, sy) / 200.0
        b_spd = torch.linalg.norm(bvel, dim=-1, keepdim=True).clamp(0.0, 5.0)
        t_frac = (self.step_count.float() / self.max_episode_steps).unsqueeze(-1)

        critic_extra = torch.cat([
            v_local, base_z, feet_rel_loc, feet_vel_loc, feet_ground,
            d_rp.clamp(0.0, 3.0), d_bp.clamp(0.0, 3.0), push_loc.clamp(-3.0, 3.0), b_spd, t_frac,
        ], dim=-1)  # 3+1+6+6+2+1+1+2+1+1 = 24
        critic_obs = torch.cat([actor_obs, critic_extra], dim=-1)  # 329
        return actor_obs, critic_obs

    def _apply_midcourse_perturbations(self):
        """Apply realistic 360-deg 1-tick pelvis & ball impulses (matching src/sim.py Pulse)."""
        diff = float(self.difficulty)
        self.xfrc[:, 1, :] = 0.0
        self.push_force_xy.zero_()
        if diff < 0.05:
            return
        dev = self.device

        # 1. Pelvis 1-tick force impulse (matching data.xfrc_applied[pelvis, :2] = M * dv / DT)
        do_push = (self.step_count == self.next_push_tick) & (self.step_count > 10)
        if do_push.any():
            p_ids = do_push.nonzero(as_tuple=False).flatten()
            np_n = len(p_ids)
            ang = 2.0 * math.pi * torch.rand(np_n, device=dev)
            # Mix of moderate-strong pushes (0.04..0.42 m/s * diff) + 15% official micro-pushes
            u_mag = torch.rand(np_n, device=dev)
            dv = torch.where(
                u_mag < 0.15,
                0.002 + 0.03 * torch.rand(np_n, device=dev),
                (0.05 + 0.37 * torch.rand(np_n, device=dev)) * diff,
            )
            fx = PELVIS_MASS * dv * torch.cos(ang) / DT_CTRL
            fy = PELVIS_MASS * dv * torch.sin(ang) / DT_CTRL
            self.xfrc[p_ids, 1, 0] = fx
            self.xfrc[p_ids, 1, 1] = fy
            self.push_force_xy[p_ids, 0] = fx
            self.push_force_xy[p_ids, 1] = fy
            # Schedule next push 1.8 - 4.5 s later
            self.next_push_tick[p_ids] = self.step_count[p_ids] + torch.randint(90, 225, (np_n,), device=dev)

        # 2. Occasional random ball velocity kick (trains ball-recovery after knock-away!)
        do_bk = (self.step_count == self.next_ball_kick_tick) & (self.step_count > 20) & (self.ball_stage < 3)
        if do_bk.any():
            b_ids = do_bk.nonzero(as_tuple=False).flatten()
            nb = len(b_ids)
            ang = 2.0 * math.pi * torch.rand(nb, device=dev)
            dv = (0.12 + 0.45 * torch.rand(nb, device=dev)) * diff
            self.qvel[b_ids, 28] += dv * torch.cos(ang)
            self.qvel[b_ids, 29] += dv * torch.sin(ang)
            self.next_ball_kick_tick[b_ids] = self.step_count[b_ids] + torch.randint(150, 320, (nb,), device=dev)

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        """Advance all N envs by 1 control tick (0.02 s = 10 physics substeps)."""
        act = action.clamp(-4.0, 4.0)
        self.prev_feet_pos.copy_(self.xpos[:, [7, 13], :])

        # Write target_q = default_dof_pos + 0.5 * act into fixed-address GPU buffer
        self.target_q_t.copy_(self.default_dof_pos.unsqueeze(0) + ACTION_SCALE * act)

        # Apply mid-course physical impulses for this tick
        self._apply_midcourse_perturbations()

        # Execute fused 10-substep 500 Hz speed-torque PD + MuJoCo Warp step + forward
        self._run_step_10x()
        # Clear 1-tick external force immediately after tick
        self.xfrc[:, 1, :] = 0.0

        self.step_count += 1
        self.common_step += 1

        # Guard against rare numerical explosion
        bad_num = (~torch.isfinite(self.qpos).all(dim=-1)) | (~torch.isfinite(self.qvel).all(dim=-1))
        if bad_num.any():
            self.qpos[bad_num] = self.nominal_qpos0.unsqueeze(0)
            self.qvel[bad_num] = 0.0
            self._run_forward()

        # Extract updated states
        rxy = self.qpos[:, 0:2]
        rz = self.qpos[:, 2]
        q_wxyz = self.qpos[:, 3:7]
        bxy = self.qpos[:, 29:31]
        bvel = self.qvel[:, 28:30]
        yaw = yaw_from_quat_wxyz(q_wxyz)
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        gap = torch.linalg.norm(rxy - bxy, dim=-1)
        b_speed = torch.linalg.norm(bvel, dim=-1)

        # Update possession acquisition flag
        newly_acq = (~self.acquired) & (gap <= 0.42)
        self.acquired |= newly_acq
        pre_p3 = self.ball_stage < 3
        self.max_gap_pre_p3 = torch.where(self.acquired & pre_p3, torch.maximum(self.max_gap_pre_p3, gap), self.max_gap_pre_p3)

        # --- Exact pole crossing detection (linear interpolation matching score_course.py) ---
        rew_stage = torch.zeros(self.num_envs, device=self.device)
        wrong_side_fail = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(3):
            px, py = GATES_XY[i]
            sign = GATE_SIGNS[i]

            # Ball crossing gate i
            b_cross = (self.ball_stage == i) & (self.prev_ball_xy[:, 0] < px) & (bxy[:, 0] >= px)
            if b_cross.any():
                denom = (bxy[b_cross, 0] - self.prev_ball_xy[b_cross, 0]).clamp_min(1e-6)
                ratio = (px - self.prev_ball_xy[b_cross, 0]) / denom
                y_c = self.prev_ball_xy[b_cross, 1] + ratio * (bxy[b_cross, 1] - self.prev_ball_xy[b_cross, 1])
                clr = sign * (y_c - py)
                valid_b = (clr >= 0.23) & (clr <= 0.85)
                bad_b = ~valid_b
                idx_c = b_cross.nonzero(as_tuple=False).flatten()
                good_ids = idx_c[valid_b]
                bad_ids = idx_c[bad_b]
                if len(good_ids) > 0:
                    self.ball_stage[good_ids] = i + 1
                    # Extra clearance centering bonus (sweet spot around 0.48 m)
                    center_bonus = 2.0 * torch.exp(-((clr[valid_b] - 0.48) / 0.22) ** 2)
                    rew_stage[good_ids] += (8.0 + 2.0 * i) + center_bonus
                if len(bad_ids) > 0:
                    rew_stage[bad_ids] -= 10.0
                    wrong_side_fail[bad_ids] = True

            # Robot crossing gate i
            r_cross = (self.robot_stage == i) & (self.prev_robot_xy[:, 0] < px) & (rxy[:, 0] >= px)
            if r_cross.any():
                denom = (rxy[r_cross, 0] - self.prev_robot_xy[r_cross, 0]).clamp_min(1e-6)
                ratio = (px - self.prev_robot_xy[r_cross, 0]) / denom
                y_c = self.prev_robot_xy[r_cross, 1] + ratio * (rxy[r_cross, 1] - self.prev_robot_xy[r_cross, 1])
                clr = sign * (y_c - py)
                valid_r = (clr >= 0.23) & (clr <= 0.85)
                idx_c = r_cross.nonzero(as_tuple=False).flatten()
                good_ids = idx_c[valid_r]
                bad_ids = idx_c[~valid_r]
                if len(good_ids) > 0:
                    self.robot_stage[good_ids] = i + 1
                    rew_stage[good_ids] += 5.0 + 1.5 * i
                if len(bad_ids) > 0:
                    rew_stage[bad_ids] -= 10.0
                    wrong_side_fail[bad_ids] = True

        # --- Finish line crossing detection (post-pole3-finish-v2!) ---
        end_x, end_y = END_XY
        b_cross_end = (~self.ball_finished) & (self.ball_stage >= 3) & (bxy[:, 0] >= end_x)
        r_cross_end = (~self.robot_finished) & (self.robot_stage >= 3) & (rxy[:, 0] >= end_x)
        if b_cross_end.any():
            self.ball_finished[b_cross_end] = True
            lane_b = (bxy[b_cross_end, 1] - end_y).abs() <= END_HALF_WIDTH
            rew_stage[b_cross_end] += 10.0 + 6.0 * lane_b.float()
        if r_cross_end.any():
            self.robot_finished[r_cross_end] = True
            lane_r = (rxy[r_cross_end, 1] - end_y).abs() <= END_HALF_WIDTH
            rew_stage[r_cross_end] += 10.0 + 6.0 * lane_r.float()

        joint_success = self.ball_finished & self.robot_finished & (self.ball_stage >= 3) & (self.robot_stage >= 3)

        # --- Collision & Fall Detection (matching shadow_dynamics_v2.cc!) ---
        pelvis_rzz = self.xmat[:, 1, 2, 2]
        v_base_sq = (self.qvel[:, 0:6] ** 2).sum(dim=-1)
        fell = (rz < 0.255) | (pelvis_rzz < 0.56) | (v_base_sq > 95.0) | bad_num

        # Pole collisions: ball (< 0.145 m) or any robot body link (< 0.095 m; pelvis/torso < 0.14 m)
        d_ball_poles = torch.linalg.norm(bxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1)  # (N, 3)
        min_d_ball_pole = d_ball_poles.amin(dim=-1)
        # Check key body links against all 3 poles: pelvis(1), torso(15), knees(5,11), feet(7,13), elbows(19,24), hands(20,25)
        body_xy = self.xpos[:, [1, 5, 7, 11, 13, 15, 19, 20, 24, 25], :2]  # (N, 10, 2)
        d_body_poles = torch.linalg.norm(body_xy.unsqueeze(2) - self.gates_xy.view(1, 1, 3, 2), dim=-1)  # (N, 10, 3)
        min_d_body_pole = d_body_poles.amin(dim=(1, 2))
        d_pelvis_pole = torch.linalg.norm(rxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1)

        pole_hit = (min_d_ball_pole < 0.148) | (min_d_body_pole < 0.088) | (d_pelvis_pole < 0.155)

        # Out-of-bounds or ball lost irreparably far (only terminate if super far > 2.2 m while stage < 3)
        out_of_bounds = (rxy[:, 0] < -4.5) | (rxy[:, 0] > 4.2) | (rxy[:, 1] < 0.8) | (rxy[:, 1] > 4.2) | \
                        (bxy[:, 0] < -4.5) | (bxy[:, 1] < 0.6) | (bxy[:, 1] > 4.4)
        ball_lost_far = (self.ball_stage < 3) & (gap > 2.2)
        timeout = self.step_count >= self.max_episode_steps

        # --- Exact Physical Foot-Ball Touch-Chain Detector (matches score_course.py 0.15-0.25m free roll!) ---
        feet_pos = self.xpos[:, [7, 13], :]
        d_feet_ball = torch.linalg.norm(feet_pos - self.qpos[:, 29:32].unsqueeze(1), dim=-1).amin(dim=-1)
        dv_ball = torch.linalg.norm(bvel - self.prev_bvel, dim=-1)
        prev_b_spd = torch.linalg.norm(self.prev_bvel, dim=-1)
        step_ball_dist = torch.linalg.norm(bxy - self.prev_ball_xy, dim=-1)

        # True physical foot contact: foot close to ball AND ball received velocity impulse (or very close < 0.145)
        touch_now = (d_feet_ball < 0.21) & ((dv_ball > 0.055) | (d_feet_ball < 0.142))
        # Accumulate exact free-roll path length while not touching
        self.ball_free_roll_accum = torch.where(touch_now, self.ball_free_roll_accum, self.ball_free_roll_accum + step_ball_dist)

        # New distinct touch group requires > 50 physics substeps = >= 6 control ticks separation
        new_tap = touch_now & (self.ticks_since_touch >= 6) & (self.ball_stage < 3)
        rew_tap = torch.zeros(self.num_envs, device=self.device)
        if new_tap.any():
            fr = self.ball_free_roll_accum[new_tap]
            # Dead-centered margin [0.175, 0.235] m inside [0.15, 0.25] -> immune to Stage 2 vision noise!
            in_band = self.has_touched_once[new_tap] & (fr >= 0.172) & (fr <= 0.235) & (prev_b_spd[new_tap] >= 0.06)
            center_q = torch.exp(-((fr - 0.205) / 0.030) ** 2)
            bx_t, by_t = bxy[new_tap, 0], bxy[new_tap, 1]
            in_p1_arc = (bx_t >= -2.35) & (bx_t <= -1.62) & ((by_t - 2.418) >= 0.18) & ((by_t - 2.418) <= 0.88)
            in_p2_arc = (bx_t >= -0.33) & (bx_t <= 0.40) & ((2.546 - by_t) >= 0.18) & ((2.546 - by_t) <= 0.88)

            nt_ids = new_tap.nonzero(as_tuple=False).flatten()
            rew_tap[nt_ids] += 1.0 * in_band.float() * center_q
            # Reward up to 3 dead-centered retouches inside EACH of Pole 1 & Pole 2 arcs!
            cert_p1 = in_band & in_p1_arc & (self.p1_retouch_cnt[nt_ids] < 3)
            cert_p2 = in_band & in_p2_arc & (self.p2_retouch_cnt[nt_ids] < 3)
            rew_tap[nt_ids[cert_p1]] += 8.0 * center_q[cert_p1]
            rew_tap[nt_ids[cert_p2]] += 8.0 * center_q[cert_p2]
            self.p1_retouch_cnt[nt_ids[cert_p1]] += 1
            self.p2_retouch_cnt[nt_ids[cert_p2]] += 1
            self.last_touch_ball_xy[nt_ids] = bxy[nt_ids]
            self.has_touched_once[nt_ids] = True

        # Gentle anti-coast penalty before Pole 2 completes: keep tapping every ~0.20 m instead of letting ball free-roll 2.0m!
        need_rhythm = (self.ball_stage < 2) & self.acquired & self.has_touched_once & (bxy[:, 0] > -2.60) & (bxy[:, 0] < 0.45)
        rew_tap -= 0.08 * need_rhythm.float() * (self.ball_free_roll_accum - 0.25).clamp_min(0.0).clamp_max(1.5)

        self.ball_free_roll_accum = torch.where(touch_now, torch.zeros_like(self.ball_free_roll_accum), self.ball_free_roll_accum)
        self.ticks_since_touch = torch.where(touch_now, torch.zeros_like(self.ticks_since_touch), self.ticks_since_touch + 1)
        self.in_foot_touch = touch_now
        self.prev_bvel.copy_(bvel)

        # --- Dense Potential-Based Shaping & Phase-Specific Rewards ---
        wp_xy, curr_d_go = self._compute_target_waypoint_and_dist(bxy, self.ball_stage)
        # Guard progress spike on stage transition
        d_progress = (self.prev_ball_dist_to_go - curr_d_go).clamp(-0.15, 0.15)

        dir_wp = wp_xy - bxy
        dir_wp_n = dir_wp / torch.linalg.norm(dir_wp, dim=-1, keepdim=True).clamp_min(1e-4)
        ideal_r = bxy - 0.24 * dir_wp_n
        curr_r_to_ideal = torch.linalg.norm(ideal_r - rxy, dim=-1)
        d_approach = (self.prev_robot_to_ideal - curr_r_to_ideal).clamp(-0.15, 0.15)
        curr_r_to_end = torch.linalg.norm(self.end_xy.unsqueeze(0) - rxy, dim=-1)
        d_r_sprint = (self.prev_robot_to_end - curr_r_to_end).clamp(-0.15, 0.15)

        pre_p3_f = (self.ball_stage < 3).float()
        post_p3_f = 1.0 - pre_p3_f

        # 1. Ball progress along S-weave (strongest primary signal!)
        rew_ball_prog = (14.0 * pre_p3_f + 10.0 * post_p3_f) * d_progress

        # 2. Pre-Pole-3: approach ball, position behind ball, tight possession (<= 0.42 m), face ball/wp
        rew_approach = pre_p3_f * (4.0 * d_approach + 0.10 * torch.exp(-((gap - 0.25) / 0.22) ** 2))
        # Strict possession guard once acquired (keeps max_gap_pre_p3 < 0.45 m!)
        gap_excess = (gap - 0.40).clamp_min(0.0)
        rew_gap_guard = -pre_p3_f * self.acquired.float() * (1.8 * gap_excess + 3.0 * (gap - 0.45).clamp_min(0.0))
        # Regulate dribble speed inside P1/P2 arcs (~0.75 m/s => 0.20 m/step dead-centered in [0.15, 0.25]!)
        in_arc_p1 = (bxy[:, 0] >= -2.55) & (bxy[:, 0] <= -1.55) & (self.ball_stage <= 1)
        in_arc_p2 = (bxy[:, 0] >= -0.50) & (bxy[:, 0] <=  0.48) & (self.ball_stage <= 2)
        in_p12 = (in_arc_p1 | in_arc_p2).float()
        rew_ball_spd_cap = (
            -pre_p3_f * 0.40 * (b_speed - 1.25).clamp_min(0.0)
            -in_p12 * 1.40 * (b_speed - 0.78).clamp_min(0.0)
        )

        # Facing alignment (crucial for Stage 2 onboard camera visibility!)
        fwd_vec = torch.stack([cy, sy], dim=-1)
        to_ball_n = (bxy - rxy) / gap.clamp_min(1e-4).unsqueeze(-1)
        cos_face_ball = (fwd_vec * to_ball_n).sum(dim=-1)
        cos_face_wp = (fwd_vec * dir_wp_n).sum(dim=-1)
        to_end_n = (self.end_xy.unsqueeze(0) - rxy) / curr_r_to_end.clamp_min(1e-4).unsqueeze(-1)
        cos_face_end = (fwd_vec * to_end_n).sum(dim=-1)
        # Exact camera FOV (+-52 deg => cos < 0.58) unimodal CCW scan! Zero multi-modal ambiguity for Stage 2 Vision Student!
        ball_out_fov = (cos_face_ball < 0.58).float() * pre_p3_f
        rew_scan = 0.14 * ball_out_fov * self.qvel[:, 5].clamp(-2.5, 2.5)
        rew_face = pre_p3_f * (0.06 * cos_face_ball + 0.04 * cos_face_wp) + post_p3_f * 0.08 * cos_face_end + rew_scan

        # 3. Post-Pole-3 (`post-pole3-finish-v2`): NO possession requirement! Sprint robot & push ball across finish!
        rew_post_p3_robot = post_p3_f * (12.0 * d_r_sprint + 0.08 * (rxy[:, 0] > 2.0).float())
        # Keep ball & robot near finish lane y ~ 2.486
        rew_finish_lane = -post_p3_f * 0.15 * ((rxy[:, 1] - end_y).abs() - 0.35).clamp_min(0.0)

        # 4. Pole clearance repulsive barrier (keeps robot & ball safely > 0.26 m from poles!)
        rew_pole_barrier = (
            -1.2 * (0.26 - min_d_ball_pole).clamp_min(0.0)
            -1.5 * (0.26 - d_pelvis_pole).clamp_min(0.0)
            -0.8 * (0.18 - min_d_body_pole).clamp_min(0.0)
        )

        # 5. Locomotion quality, posture, smoothness, energy
        proj_g = quat_rotate_inverse_torch(q_wxyz, self.g_world)
        rew_upright = 0.06 * torch.exp(-6.0 * (proj_g[:, 0]**2 + proj_g[:, 1]**2)) + \
                      0.03 * torch.exp(-15.0 * (rz - 0.42)**2)
        rew_alive = 0.03 * (~fell).float()
        rew_act_rate = -0.012 * ((act - self.prev_action) ** 2).mean(dim=-1)
        rew_act_acc = -0.005 * ((act - 2.0 * self.prev_action + self.prev_prev_action) ** 2).mean(dim=-1)
        rew_torque = -1.5e-5 * (self.ctrl ** 2).sum(dim=-1)
        rew_acq_bonus = 1.5 * newly_acq.float()

        # 6. Terminal bonuses & penalties
        time_bonus = (1.0 - self.step_count.float() / self.max_episode_steps).clamp(0.0, 1.0)
        rew_terminal = (
            (25.0 + 10.0 * time_bonus) * joint_success.float()
            - 12.0 * fell.float()
            - 15.0 * pole_hit.float()
            - 8.0 * ball_lost_far.float()
            - 5.0 * out_of_bounds.float()
        )

        task_reward = (
            rew_ball_prog + rew_approach + rew_gap_guard + rew_ball_spd_cap
            + rew_face + rew_post_p3_robot + rew_finish_lane + rew_pole_barrier
            + rew_stage + rew_tap + rew_acq_bonus
            + rew_upright + rew_alive + rew_act_rate + rew_act_acc + rew_torque
            + rew_terminal
        )

        # Compute AMP transition pair (prev_amp_obs, curr_amp_obs) BEFORE resets!
        curr_amp_obs = self._compute_amp_obs()
        amp_transition = torch.cat([self.prev_amp_obs, curr_amp_obs], dim=-1)

        # Done flags (separate true termination vs timeout for PPO bootstrapping!)
        terminated = fell | pole_hit | wrong_side_fail | out_of_bounds | ball_lost_far | joint_success
        done = terminated | timeout

        # Update rolling telemetry on completed episodes
        if done.any():
            d_ids = done.nonzero(as_tuple=False).flatten()
            nd = len(d_ids)
            alpha_ema = min(0.25, nd / 2048.0)
            self.ep_success_ema = (1 - alpha_ema) * self.ep_success_ema + alpha_ema * joint_success[d_ids].float().mean().item()
            self.ep_p1_ema = (1 - alpha_ema) * self.ep_p1_ema + alpha_ema * (self.ball_stage[d_ids] >= 1).float().mean().item()
            self.ep_p2_ema = (1 - alpha_ema) * self.ep_p2_ema + alpha_ema * (self.ball_stage[d_ids] >= 2).float().mean().item()
            self.ep_p3_ema = (1 - alpha_ema) * self.ep_p3_ema + alpha_ema * (self.ball_stage[d_ids] >= 3).float().mean().item()
            self.ep_fall_ema = (1 - alpha_ema) * self.ep_fall_ema + alpha_ema * fell[d_ids].float().mean().item()
            self.ep_pole_hit_ema = (1 - alpha_ema) * self.ep_pole_hit_ema + alpha_ema * pole_hit[d_ids].float().mean().item()
            self.ep_len_ema = (1 - alpha_ema) * self.ep_len_ema + alpha_ema * self.step_count[d_ids].float().mean().item()
            fc_mask = self.cohort[d_ids] < 2
            if fc_mask.any():
                fc_ids = d_ids[fc_mask]
                a_fc = min(0.25, len(fc_ids) / 1024.0)
                self.fc_succ_ema = (1 - a_fc) * self.fc_succ_ema + a_fc * joint_success[fc_ids].float().mean().item()
                self.fc_p1_ema = (1 - a_fc) * self.fc_p1_ema + a_fc * (self.ball_stage[fc_ids] >= 1).float().mean().item()

        # Update history & trackers for non-reset envs
        self.prev_ball_xy.copy_(bxy)
        self.prev_robot_xy.copy_(rxy)
        self.prev_ball_dist_to_go.copy_(curr_d_go)
        self.prev_robot_to_ideal.copy_(curr_r_to_ideal)
        self.prev_robot_to_end.copy_(curr_r_to_end)
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(act)
        self.prev_amp_obs.copy_(curr_amp_obs)

        # Shift 5-frame proprio history
        prop_now = self._compute_proprio_frame()
        self.proprio_hist[:, :-1, :] = self.proprio_hist[:, 1:, :].clone()
        self.proprio_hist[:, -1, :] = prop_now

        # Reset finished environments
        if done.any():
            self.reset_idx(done.nonzero(as_tuple=False).flatten())

        actor_obs, critic_obs = self.get_observations()
        infos = {
            "time_outs": timeout & (~terminated),
            "amp_transition": amp_transition,
            "joint_success": joint_success,
            "fell": fell,
            "pole_hit": pole_hit,
        }
        return actor_obs, critic_obs, task_reward, done, infos


def _self_test_parity_and_speed():
    """Verify exact open-loop physics parity vs CPU Q1Runner AND measure 8192-env throughput."""
    repo_root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [
        str(repo_root / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
        str(repo_root / "experiments/dsps_multistep_tvlqr_dagger/src"),
        str(repo_root / "src"),
    ]
    from recovery_io import make_imu_runner, protocol
    from sim import episode

    # 1. CPU reference open-loop replay of nominal motor_ref
    runner = make_imu_runner(repo_root / "experiments/dsps_gpu_rl_amp_slalom/plant")
    offset = tuple(protocol()["offset_forward_left_m"])
    nref = np.load(repo_root / "experiments/dsps_multistep_tvlqr_dagger/results/nominal_reference.npz", allow_pickle=False)
    nom_u = nref["motor_ref"]
    trace = episode(runner, offset, lambda k, obs: nom_u[min(k, len(nom_u) - 1)], steps=100)

    # 2. GPU Q1SlalomWarpEnv exact same initial state & actions (in world 0)
    env = Q1SlalomWarpEnv(repo_root, num_envs=8192, enable_dr=False)
    env.difficulty = 0.0
    env.qpos[0] = torch.from_numpy(trace["qpos"][0].astype(np.float32)).to(env.device)
    env.qvel[0] = torch.from_numpy(trace["qvel"][0].astype(np.float32)).to(env.device)
    env.xfrc[:] = 0.0
    env._run_forward()

    # Run 100 ticks (2.0 s) passing policy_action = motor_ref - 2*default_dof_pos
    c_def = 2.0 * DEFAULT_DOF_POS
    max_r_err, max_b_err = 0.0, 0.0
    for k in range(100):
        act_k = torch.from_numpy((nom_u[k] - c_def).astype(np.float32)).to(env.device)
        env.target_q_t[0] = env.default_dof_pos + ACTION_SCALE * act_k
        env._run_step_10x()
        wp.synchronize()
        r_gpu = env.qpos[0, :3].cpu().numpy()
        b_gpu = env.qpos[0, 29:32].cpu().numpy()
        r_cpu = trace["qpos"][k + 1, :3]
        b_cpu = trace["qpos"][k + 1, 29:32]
        re = float(np.linalg.norm(r_gpu - r_cpu))
        be = float(np.linalg.norm(b_gpu - b_cpu))
        max_r_err = max(max_r_err, re)
        max_b_err = max(max_b_err, be)
        if k in (24, 49, 99):
            print(f"  Parity tick {k+1:3d} ({(k+1)*0.02:.2f}s): robot_err={re*1000:.2f} mm | ball_err={be*1000:.2f} mm", flush=True)
    print(f"PARITY SUMMARY (2.0s open-loop): max_robot_err={max_r_err*1000:.2f} mm | max_ball_err={max_b_err*1000:.2f} mm", flush=True)

    # 3. Full env.step() benchmark (obs + rewards + resets + pushes + AMP) at 8,192 envs!
    env.reset_all()
    env.difficulty = 1.0
    act = torch.zeros(env.num_envs, env.ACTION_DIM, device=env.device)
    for _ in range(5):
        env.step(act)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    N = 40
    for _ in range(N):
        a_obs, c_obs, rew, done, info = env.step(act)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(
        f"FULL ENV BENCHMARK (nworld=8192, diff=1.0): {N*env.num_envs/dt:,.0f} ctrl_steps/s "
        f"({dt/N*1000:.2f} ms/step) | actor_obs={tuple(a_obs.shape)} critic_obs={tuple(c_obs.shape)} "
        f"amp={tuple(info['amp_transition'].shape)} finite={torch.isfinite(a_obs).all().item()}",
        flush=True,
    )


if __name__ == "__main__":
    _self_test_parity_and_speed()
