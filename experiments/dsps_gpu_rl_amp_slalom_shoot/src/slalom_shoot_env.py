"""GPU-parallel 5-Stage Q1 Dribble-Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold Env.

Exact physical parity with field-imu.xml (MuJoCo 3.17.0 + shadow_dynamics_v2.cc):
  Stage 0: Acquire ball (from any robot XY / +-180 deg yaw / random ball XY) & pass Pole 1 LEFT
  Stage 1: Dribble & pass Pole 2 RIGHT (with dead-centered retouch rhythm)
  Stage 2: Dribble & pass Pole 3 LEFT (strict pre-P3 possession <= 0.45 m)
  Stage 3: Keep carrying ball past x=2.922, cut diagonally inward into penalty box,
           line up on goal mouth (x=7.05, y in [-1.30, +1.30]), and shoot into the net!
  Stage 4: Post-goal follow-through recovery & balanced upright stand hold for 2.5 s (125 ticks)
           with ZERO falls and ZERO goal-post collisions!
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

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"))

from amp_bank import Q1AMPBank, DEFAULT_DOF_POS
from slalom_env import (
    ORIGIN_XY, GATES_XY, GATE_SIGNS, END_XY, BALL_RADIUS, PELVIS_MASS,
    DT_CTRL, DECIMATION, ACTION_SCALE, HISTORY_LEN,
    KP_NOMINAL, KD_NOMINAL, TORQUE_PEAK, TORQUE_KNEE, TORQUE_CUTOFF, CTRL_LIMIT,
    apply_speed_torque_pd_kernel, quat_rotate_inverse_torch, quat_mul_torch,
    yaw_from_quat_wxyz, rot2d_inv, rot2d_fwd,
)

# Exact goal geometry from field-imu.xml
GOAL_X = 7.05
GOAL_HALF_WIDTH = 1.28       # physical posts inner edges at +-1.30 m
GOAL_POST_LEFT = (7.05, 1.35)
GOAL_POST_RIGHT = (7.05, -1.35)
GOAL_CENTER_XY = (7.05, 0.0)
GOAL_TARGET_XY = (7.32, 0.0) # slightly inside net
GOAL_MAX_Z = 1.00            # crossbar at 1.05 m
POST_GOAL_HOLD_TICKS = 125   # 2.50 seconds calm upright balance after goal!


class Q1SlalomShootWarpEnv:
    """8192-env GPU environment for full Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold."""

    PROPRIO_DIM = 50
    HISTORY_LEN = HISTORY_LEN
    TASK_OBS_DIM = 38        # 33 original slalom dims + 5 shoot/goal/hold dims!
    ACTION_DIM = 22
    ACTOR_OBS_DIM = PROPRIO_DIM * HISTORY_LEN + ACTION_DIM + TASK_OBS_DIM  # 250 + 22 + 38 = 310
    CRITIC_EXTRA_DIM = 24
    CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM                      # 334
    AMP_DIM = Q1AMPBank.AMP_DIM                                            # 53 (transition = 106)

    def __init__(
        self,
        repo_root: Path = REPO,
        num_envs: int = 8192,
        device: str = "cuda:0",
        max_episode_steps: int = 1100,
        enable_dr: bool = True,
        seed: int = 42,
    ):
        self.repo_root = Path(repo_root)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.max_episode_steps = int(max_episode_steps)
        self.enable_dr = bool(enable_dr)
        self.difficulty = 0.5  # warm-started from Stage 1 Gold v2 -> start at 0.5 and ramp to 1.0!

        torch.manual_seed(seed)
        np.random.seed(seed)

        xml_path = self.repo_root / "experiments/dsps_gpu_rl_amp_slalom/plant/field-imu.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing {xml_path}")

        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_data0 = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data0)

        nref = np.load(self.repo_root / "experiments/dsps_multistep_tvlqr_dagger/results/nominal_reference.npz", allow_pickle=False)
        self.nominal_qpos0 = torch.from_numpy(nref["qpos_ref"][0].astype(np.float32)).to(self.device)
        self.nominal_qvel0 = torch.from_numpy(nref["qvel_ref"][0].astype(np.float32)).to(self.device)

        self.amp_bank = Q1AMPBank(self.repo_root, self.device)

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

        self.qpos = wp.to_torch(self.dw.qpos)
        self.qvel = wp.to_torch(self.dw.qvel)
        self.ctrl = wp.to_torch(self.dw.ctrl)
        self.xpos = wp.to_torch(self.dw.xpos)
        self.xmat = wp.to_torch(self.dw.xmat)
        self.xfrc = wp.to_torch(self.dw.xfrc_applied)

        if self.enable_dr:
            self.wp_body_mass = wp.to_torch(self.mw.body_mass)
            self.wp_geom_friction = wp.to_torch(self.mw.geom_friction)
            self.base_body_mass = torch.from_numpy(self.mj_model.body_mass.astype(np.float32)).to(self.device)
            self.base_geom_friction = torch.from_numpy(self.mj_model.geom_friction.astype(np.float32)).to(self.device)

        self.default_dof_pos = torch.from_numpy(DEFAULT_DOF_POS).to(self.device)
        self.c_default = 2.0 * self.default_dof_pos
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

        # Course & Goal geometry tensors
        self.gates_xy = torch.tensor(GATES_XY, dtype=torch.float32, device=self.device)
        self.gate_signs = torch.tensor(GATE_SIGNS, dtype=torch.float32, device=self.device)
        self.end_xy = torch.tensor(END_XY, dtype=torch.float32, device=self.device)
        self.goal_center_xy = torch.tensor(GOAL_CENTER_XY, dtype=torch.float32, device=self.device)
        self.goal_target_xy = torch.tensor(GOAL_TARGET_XY, dtype=torch.float32, device=self.device)
        self.goal_posts_xy = torch.tensor([GOAL_POST_LEFT, GOAL_POST_RIGHT], dtype=torch.float32, device=self.device)

        # Waypoints: P1 left -> P2 right -> P3 left -> Cut-in Box [4.95, 0.55] -> Goal Net [7.32, 0.00]
        self.cutin_xy = torch.tensor([4.95, 0.55], dtype=torch.float32, device=self.device)
        self.apex_xy = torch.tensor([
            [-2.000, 2.418 + 0.48],  # stage 0: P1 left
            [ 0.024, 2.546 - 0.48],  # stage 1: P2 right
            [ 1.839, 2.517 + 0.48],  # stage 2: P3 left
            [ 7.320, 0.000],         # stage 3: Goal net!
            [ 7.320, 0.000],         # stage 4: Hold stand!
        ], dtype=torch.float32, device=self.device)
        d3g = torch.linalg.norm(self.goal_target_xy - self.cutin_xy)
        d23 = torch.linalg.norm(self.cutin_xy - self.apex_xy[2])
        d12 = torch.linalg.norm(self.apex_xy[2] - self.apex_xy[1])
        d01 = torch.linalg.norm(self.apex_xy[1] - self.apex_xy[0])
        self.apex_rem_dist = torch.stack([
            d01 + d12 + d23 + d3g,
            d12 + d23 + d3g,
            d23 + d3g,
            torch.zeros_like(d3g),
            torch.zeros_like(d3g),
        ])
        self.g_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device).expand(self.num_envs, 3)

        # Episode state buffers
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.common_step = 0
        self.cohort = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0=full_rand, 1=official, 2=rsi_shoot
        self.ball_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)   # 0,1,2,3,4
        self.robot_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0,1,2,3
        self.slalom_exit_passed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_scored = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.strike_bonus_given = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.hold_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.acquired = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.prev_ball_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.prev_robot_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.prev_ball_dist_to_go = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_robot_to_ideal = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_action = torch.zeros(self.num_envs, self.ACTION_DIM, dtype=torch.float32, device=self.device)
        self.prev_prev_action = torch.zeros(self.num_envs, self.ACTION_DIM, dtype=torch.float32, device=self.device)
        self.proprio_hist = torch.zeros(self.num_envs, HISTORY_LEN, self.PROPRIO_DIM, dtype=torch.float32, device=self.device)
        self.prev_amp_obs = torch.zeros(self.num_envs, self.AMP_DIM, dtype=torch.float32, device=self.device)
        self.prev_feet_pos = torch.zeros(self.num_envs, 2, 3, dtype=torch.float32, device=self.device)

        # Touch-chain tracker for Pole 1 & Pole 2
        self.in_foot_touch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ticks_since_touch = torch.full((self.num_envs,), 20, dtype=torch.long, device=self.device)
        self.prev_bvel = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.ball_free_roll_accum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.has_touched_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.p1_retouch_cnt = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.p2_retouch_cnt = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.push_force_xy = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.next_push_tick = torch.randint(45, 160, (self.num_envs,), device=self.device)
        self.next_ball_kick_tick = torch.randint(120, 300, (self.num_envs,), device=self.device)

        # Rolling EMAs
        self.ep_goal_ema = 0.0
        self.ep_stand_succ_ema = 0.0
        self.fc_goal_ema = 0.0
        self.fc_stand_ema = 0.0
        self.ep_fall_ema = 0.0
        self.ep_pole_ema = 0.0
        self.ep_len_ema = 100.0

        self._build_cuda_graphs()
        self.reset_all()

    def _build_cuda_graphs(self):
        wp.synchronize()
        with wp.ScopedStream(self.wp_stream):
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

            with wp.ScopedCapture(stream=self.wp_stream) as cap_fwd:
                mjw.forward(self.mw, self.dw)
            self.fwd_graph = cap_fwd.graph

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

    def _run_forward(self):
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.fwd_graph)

    def _run_step_10x(self):
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.step_graph)

    def _compute_target_waypoint_and_dist(self, ball_xy: torch.Tensor, stage: torch.Tensor):
        """Smooth 5-stage waypoint curve: P1 left -> P2 right -> P3 left -> Cut-In Box -> Goal Center."""
        s = stage.clamp(0, 4)
        wp_xy = self.apex_xy[s].clone()
        rem = self.apex_rem_dist[s].clone()

        # Pole detour guards (same as Phase 3)
        m0 = (s == 0) & (ball_xy[:, 0] > -2.35) & (ball_xy[:, 1] < 2.65)
        wp_xy[m0, 0], wp_xy[m0, 1] = -2.45, 2.90
        m1 = (s == 1) & (ball_xy[:, 0] > -0.35) & (ball_xy[:, 1] > 2.30)
        wp_xy[m1, 0], wp_xy[m1, 1] = -0.45, 2.05
        m2 = (s == 2) & (ball_xy[:, 0] > 1.45) & (ball_xy[:, 1] < 2.75)
        wp_xy[m2, 0], wp_xy[m2, 1] = 1.35, 3.00

        # Stage 3a (post-P3 cut-in): before entering penalty attack corridor, route through cutin_xy=[4.95, 0.55]
        # so the robot carries the ball cleanly diagonally across [3.0, 2.5] -> [4.95, 0.55] -> shoots straight into [7.32, 0.0]!
        m3_cut = (s == 3) & ((ball_xy[:, 0] < 3.55) | (ball_xy[:, 1] > 1.85))
        wp_xy[m3_cut] = self.cutin_xy

        apex_cur = self.apex_xy[s]
        detour = m0 | m1 | m2 | m3_cut
        d_direct = torch.linalg.norm(apex_cur - ball_xy, dim=-1)
        d_detour = torch.linalg.norm(wp_xy - ball_xy, dim=-1) + torch.linalg.norm(apex_cur - wp_xy, dim=-1)
        dist_to_go = torch.where(detour, d_detour, d_direct) + rem
        dist_to_go = torch.where(s == 4, torch.zeros_like(dist_to_go), dist_to_go)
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

        # Cohorts:
        #   35% Cohort 0: Full end-to-end generalized random start (random XY, +-180 deg yaw, random ball) -> 3 poles -> shoot -> stand
        #   25% Cohort 1: Official course start (+ perturbed) -> 3 poles -> shoot -> stand
        #   40% Cohort 2: Post-Pole-3 Cut-In, Shooting, and Post-Shot Balance Hold RSI!
        #       (rapidly trains Stage 3 cut-in + shot + Stage 4 post-goal 2.5s standing!)
        u_coh = torch.rand(n, device=dev)
        p_c0 = 0.30 + 0.12 * diff
        p_c1 = 0.20 + 0.06 * diff
        coh = torch.where(u_coh < p_c0, 0, torch.where(u_coh < (p_c0 + p_c1), 1, 2))
        self.cohort[ids] = coh

        rsi_z, rsi_rp_q, rsi_v_loc, rsi_w_loc, rsi_qd, rsi_dqd = self.amp_bank.sample_rsi(n)
        use_stand = torch.rand(n, device=dev) < 0.35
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
        q_dof = q_dof + 0.03 * torch.randn_like(q_dof)
        dq_dof = dq_dof + 0.08 * torch.randn_like(dq_dof)

        rx = torch.empty(n, device=dev)
        ry = torch.empty(n, device=dev)
        ryaw = torch.empty(n, device=dev)
        bx = torch.empty(n, device=dev)
        by = torch.empty(n, device=dev)
        b_stage = torch.zeros(n, dtype=torch.long, device=dev)
        r_stage = torch.zeros(n, dtype=torch.long, device=dev)
        goal_init = torch.zeros(n, dtype=torch.bool, device=dev)
        exact_idx = ids[:0]

        # Cohort 0: Full Generalized Random Start before Pole 1
        m0 = coh == 0
        n0 = int(m0.sum())
        if n0 > 0:
            rx0 = -3.45 + 0.85 * torch.rand(n0, device=dev)
            ry0 = 1.90 + 1.15 * torch.rand(n0, device=dev)
            aim = torch.atan2(2.898 - ry0, -2.000 - rx0)
            ryaw0 = aim + (2.0 * torch.rand(n0, device=dev) - 1.0) * math.radians(60.0 + 120.0 * diff)
            b_rad = 0.23 + (0.25 + 0.35 * diff) * torch.rand(n0, device=dev)
            b_ang = aim + (2.0 * torch.rand(n0, device=dev) - 1.0) * math.radians(60.0 + 120.0 * diff)
            bx0 = (rx0 + b_rad * torch.cos(b_ang)).clamp(-3.75, -2.25)
            by0 = (ry0 + b_rad * torch.sin(b_ang)).clamp(1.65, 3.25)
            d0 = torch.hypot(bx0 - rx0, by0 - ry0).clamp_min(1e-4)
            bx0 = torch.where(d0 < 0.22, rx0 + 0.25 * (bx0 - rx0) / d0, bx0)
            by0 = torch.where(d0 < 0.22, ry0 + 0.25 * (by0 - ry0) / d0, by0)
            rx[m0], ry[m0], ryaw[m0], bx[m0], by[m0] = rx0, ry0, ryaw0, bx0, by0

        # Cohort 1: Official Course Start (+ Perturbed)
        m1 = coh == 1
        n1 = int(m1.sum())
        if n1 > 0:
            exact = torch.rand(n1, device=dev) < 0.55
            jxy = 0.30 * diff
            nom_yaw = float(yaw_from_quat_wxyz(self.nominal_qpos0[3:7]).item())
            rx1 = torch.where(exact, torch.full((n1,), ORIGIN_XY[0], device=dev), ORIGIN_XY[0] + (2.0*torch.rand(n1, device=dev)-1.0)*jxy)
            ry1 = torch.where(exact, torch.full((n1,), ORIGIN_XY[1], device=dev), ORIGIN_XY[1] + (2.0*torch.rand(n1, device=dev)-1.0)*jxy)
            ryaw1 = torch.where(exact, torch.full((n1,), nom_yaw, device=dev), nom_yaw + (2.0*torch.rand(n1, device=dev)-1.0)*math.radians(50.0))
            bx_n, by_n = float(self.nominal_qpos0[29].item()), float(self.nominal_qpos0[30].item())
            bx1 = torch.where(exact, torch.full((n1,), bx_n, device=dev), rx1 + 0.26 + (2.0*torch.rand(n1, device=dev)-1.0)*0.22)
            by1 = torch.where(exact, torch.full((n1,), by_n, device=dev), ry1 + (2.0*torch.rand(n1, device=dev)-1.0)*0.24)
            d1 = torch.hypot(bx1 - rx1, by1 - ry1).clamp_min(1e-4)
            tc1 = (~exact) & (d1 < 0.22)
            bx1 = torch.where(tc1, rx1 + 0.25 * (bx1 - rx1) / d1, bx1)
            by1 = torch.where(tc1, ry1 + 0.25 * (by1 - ry1) / d1, by1)
            rx[m1], ry[m1], ryaw[m1], bx[m1], by[m1] = rx1, ry1, ryaw1, bx1, by1
            exact_idx = ids[m1][exact]

        # Cohort 2: Post-Pole-3 Cut-In, Penalty-Box Shooting, & Post-Goal Braking RSI!
        m2 = coh == 2
        n2 = int(m2.sum())
        if n2 > 0:
            us = torch.rand(n2, device=dev)
            # 45% Cut-In from Pole 3 exit [2.1..4.2, 1.2..3.1]
            # 40% Penalty Box Shooting Zone [4.0..5.9, -1.2..+1.5]
            # 15% Post-Goal Stage 4 Braking-to-Stand Hold (robot moving fast at 0.8-1.5 m/s -> must brake & hold!)
            sub_cut = us < 0.45
            sub_box = (us >= 0.45) & (us < 0.85)
            sub_hold = us >= 0.85

            rx2 = torch.where(
                sub_cut, 2.05 + 2.20 * torch.rand(n2, device=dev),
                torch.where(sub_box, 3.80 + 2.00 * torch.rand(n2, device=dev), 4.20 + 1.80 * torch.rand(n2, device=dev)),
            )
            ry2 = torch.where(
                sub_cut, 1.00 + 2.10 * torch.rand(n2, device=dev),
                torch.where(sub_box, -1.20 + 2.70 * torch.rand(n2, device=dev), -1.00 + 2.20 * torch.rand(n2, device=dev)),
            )
            # Aim toward cutin_xy (if cut) or goal_center_xy (if box/hold) + yaw jitter
            tgt_x = torch.where(sub_cut, torch.full((n2,), 5.2, device=dev), torch.full((n2,), GOAL_X, device=dev))
            tgt_y = torch.where(sub_cut, torch.full((n2,), 0.4, device=dev), torch.zeros(n2, device=dev))
            aim2 = torch.atan2(tgt_y - ry2, tgt_x - rx2)
            ryaw2 = aim2 + (2.0 * torch.rand(n2, device=dev) - 1.0) * math.radians(45.0 + 45.0 * diff)

            b_dist = 0.24 + 0.35 * torch.rand(n2, device=dev)
            b_ang = aim2 + (2.0 * torch.rand(n2, device=dev) - 1.0) * math.radians(45.0)
            bx2 = torch.where(sub_hold, 7.15 + 0.35 * torch.rand(n2, device=dev), (rx2 + b_dist * torch.cos(b_ang)).clamp(2.0, 6.5))
            by2 = torch.where(sub_hold, -0.90 + 1.80 * torch.rand(n2, device=dev), (ry2 + b_dist * torch.sin(b_ang)).clamp(-1.8, 3.3))

            d2 = torch.hypot(bx2 - rx2, by2 - ry2).clamp_min(1e-4)
            tc2 = (~sub_hold) & (d2 < 0.22)
            bx2 = torch.where(tc2, rx2 + 0.25 * (bx2 - rx2) / d2, bx2)
            by2 = torch.where(tc2, ry2 + 0.25 * (by2 - ry2) / d2, by2)

            rx[m2], ry[m2], ryaw[m2], bx[m2], by[m2] = rx2, ry2, ryaw2, bx2, by2
            b_stage[m2] = torch.where(sub_hold, torch.full((n2,), 4, dtype=torch.long, device=dev), torch.full((n2,), 3, dtype=torch.long, device=dev))
            r_stage[m2] = 3
            goal_init[m2] = sub_hold

        half = 0.5 * ryaw
        q_yaw = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=-1)
        q_wxyz = quat_mul_torch(q_yaw, rp_q)
        q_wxyz = q_wxyz / torch.linalg.norm(q_wxyz, dim=-1, keepdim=True).clamp_min(1e-8)

        cy, sy = torch.cos(ryaw), torch.sin(ryaw)
        v_world_xy = rot2d_fwd(v_loc[:, :2], cy, sy)
        v_world = torch.cat([v_world_xy, v_loc[:, 2:3]], dim=-1)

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
        self.qvel[ids, 28:34] = 0.0

        if len(exact_idx) > 0:
            self.qpos[exact_idx] = self.nominal_qpos0.unsqueeze(0)
            self.qvel[exact_idx] = self.nominal_qvel0.unsqueeze(0)

        self.xfrc[ids] = 0.0
        self.push_force_xy[ids] = 0.0
        self.target_q_t[ids] = self.qpos[ids, 7:29]

        if self.enable_dr:
            dr_s = max(0.0, (diff - 0.15) / 0.85)
            kp_s = 1.0 + (2.0 * torch.rand(n, 22, device=dev) - 1.0) * (0.08 * dr_s)
            kd_s = 1.0 + (2.0 * torch.rand(n, 22, device=dev) - 1.0) * (0.10 * dr_s)
            self.kp_env_t[ids] = self.kp_nom.unsqueeze(0) * kp_s
            self.kd_env_t[ids] = self.kd_nom.unsqueeze(0) * kd_s

        self._run_forward()

        self.step_count[ids] = 0
        self.ball_stage[ids] = b_stage
        self.robot_stage[ids] = r_stage
        self.slalom_exit_passed[ids] = (b_stage >= 3) & (self.qpos[ids, 29] >= END_XY[0])
        self.goal_scored[ids] = goal_init
        self.strike_bonus_given[ids] = goal_init
        self.hold_ticks[ids] = 0

        rxy = self.qpos[ids, 0:2]
        bxy = self.qpos[ids, 29:31]
        gap0 = torch.linalg.norm(rxy - bxy, dim=-1)
        self.acquired[ids] = (gap0 <= 0.42) | goal_init

        self.prev_robot_xy[ids] = rxy
        self.prev_ball_xy[ids] = bxy
        wp_xy, d_go = self._compute_target_waypoint_and_dist(bxy, b_stage)
        self.prev_ball_dist_to_go[ids] = d_go
        dir_wp = wp_xy - bxy
        dir_wp = dir_wp / torch.linalg.norm(dir_wp, dim=-1, keepdim=True).clamp_min(1e-4)
        self.prev_robot_to_ideal[ids] = torch.linalg.norm((bxy - 0.24 * dir_wp) - rxy, dim=-1)

        init_act = (self.qpos[ids, 7:29] - self.default_dof_pos.unsqueeze(0)) / ACTION_SCALE
        self.prev_action[ids] = init_act.clamp(-4.0, 4.0)
        self.prev_prev_action[ids] = self.prev_action[ids]

        self.in_foot_touch[ids] = False
        self.ticks_since_touch[ids] = 20
        self.prev_bvel[ids] = 0.0
        self.ball_free_roll_accum[ids] = 0.0
        self.has_touched_once[ids] = False
        self.p1_retouch_cnt[ids] = torch.where(b_stage >= 1, 3, 0)
        self.p2_retouch_cnt[ids] = torch.where(b_stage >= 2, 3, 0)

        self.next_push_tick[ids] = torch.randint(40, 180, (n,), device=dev)
        self.next_ball_kick_tick[ids] = torch.randint(120, 320, (n,), device=dev)

        prop_all = self._compute_proprio_frame()
        self.proprio_hist[ids] = prop_all[ids].unsqueeze(1).expand(-1, HISTORY_LEN, -1)
        amp_all = self._compute_amp_obs()
        self.prev_amp_obs[ids] = amp_all[ids]
        self.prev_feet_pos[ids] = self.xpos[ids][:, [7, 13], :]

    def _compute_proprio_frame(self) -> torch.Tensor:
        q_wxyz = self.qpos[:, 3:7]
        proj_g = quat_rotate_inverse_torch(q_wxyz, self.g_world)
        ang_vel = self.qvel[:, 3:6] * 0.25
        dof_pos = self.qpos[:, 7:29] - self.default_dof_pos.unsqueeze(0)
        dof_vel = self.qvel[:, 6:28] * 0.1
        return torch.cat([dof_pos, dof_vel, proj_g, ang_vel], dim=-1)

    def _compute_amp_obs(self) -> torch.Tensor:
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

        ball_rel_w = bxy - rxy
        ball_rel_loc = rot2d_inv(ball_rel_w, cy, sy)
        ball_dist = torch.linalg.norm(ball_rel_w, dim=-1, keepdim=True)
        ball_dir_loc = ball_rel_loc / ball_dist.clamp_min(1e-4)
        ball_vel_loc = rot2d_inv(bvel, cy, sy)

        wp_xy, _ = self._compute_target_waypoint_and_dist(bxy, self.ball_stage)
        wp_from_r_loc = rot2d_inv(wp_xy - rxy, cy, sy)
        wp_from_b_loc = rot2d_inv(wp_xy - bxy, cy, sy)
        wp_dir_from_b_loc = wp_from_b_loc / torch.linalg.norm(wp_from_b_loc, dim=-1, keepdim=True).clamp_min(1e-4)

        ai = self.ball_stage.clamp(0, 2)
        ni = (self.ball_stage + 1).clamp(0, 2)
        act_pole_loc = rot2d_inv(self.gates_xy[ai] - rxy, cy, sy)
        nxt_pole_loc = rot2d_inv(self.gates_xy[ni] - rxy, cy, sy)
        act_side = torch.where(self.ball_stage < 3, self.gate_signs[ai], torch.zeros_like(yaw)).unsqueeze(-1)

        poles_rel_w = self.gates_xy.unsqueeze(0) - rxy.unsqueeze(1)
        poles_rel_loc = rot2d_inv(poles_rel_w, cy.unsqueeze(1), sy.unsqueeze(1)).reshape(self.num_envs, 6)
        finish_rel_loc = rot2d_inv(self.end_xy.unsqueeze(0) - rxy, cy, sy)

        # Keep first 33 task_obs slots 100% aligned with Stage 1 Gold v2 for zero-shock warm-start!
        stage4_oh = torch.nn.functional.one_hot(self.ball_stage.clamp(0, 3), num_classes=4).float()
        r_p3 = (self.robot_stage >= 3).float().unsqueeze(-1)
        acq = self.acquired.float().unsqueeze(-1)

        # 5 new goal/shoot/hold local features appended at slots [33:38]
        goal_rel_loc = rot2d_inv(self.goal_center_xy.unsqueeze(0) - rxy, cy, sy)      # (N, 2)
        goal_ball_loc = rot2d_inv(self.goal_center_xy.unsqueeze(0) - bxy, cy, sy)     # (N, 2)
        goal_scored_f = self.goal_scored.float().unsqueeze(-1)                         # (N, 1) -> stage 4!

        task_obs = torch.cat([
            # --- Slots 0..32: identical layout to Phase 3 (33 dims) ---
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
            stage4_oh,                                     # 4
            r_p3,                                          # 1
            acq,                                           # 1
            # --- Slots 33..37: new goal & post-goal hold features (5 dims) ---
            (goal_rel_loc / 4.0).clamp(-3.0, 3.0),         # 2
            (goal_ball_loc / 4.0).clamp(-3.0, 3.0),        # 2
            goal_scored_f,                                 # 1
        ], dim=-1)  # total = 38

        actor_obs = torch.cat([
            self.proprio_hist.reshape(self.num_envs, -1),  # 250
            self.prev_action,                              # 22
            task_obs,                                      # 38
        ], dim=-1)  # 310

        # Critic extra (24 dims)
        v_local = quat_rotate_inverse_torch(q_wxyz, self.qvel[:, 0:3]).clamp(-4.0, 4.0)
        base_z = (self.qpos[:, 2:3] - 0.42).clamp(-0.5, 0.5)
        feet_pos = self.xpos[:, [7, 13], :]
        feet_rel_w = feet_pos - self.qpos[:, 0:3].unsqueeze(1)
        feet_rel_loc = torch.cat([rot2d_inv(feet_rel_w[:, :, :2], cy.unsqueeze(1), sy.unsqueeze(1)), feet_rel_w[:, :, 2:3]], dim=-1).reshape(self.num_envs, 6)
        feet_vel_w = (feet_pos - self.prev_feet_pos) / DT_CTRL
        feet_vel_loc = torch.cat([rot2d_inv(feet_vel_w[:, :, :2], cy.unsqueeze(1), sy.unsqueeze(1)), feet_vel_w[:, :, 2:3]], dim=-1).reshape(self.num_envs, 6).clamp(-5.0, 5.0)
        feet_ground = (feet_pos[:, :, 2] < 0.065).float()

        d_rp = torch.linalg.norm(rxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1, keepdim=True)
        d_bp = torch.linalg.norm(bxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1, keepdim=True)
        push_loc = rot2d_inv(self.push_force_xy, cy, sy) / 200.0
        b_spd = torch.linalg.norm(bvel, dim=-1, keepdim=True).clamp(0.0, 6.0)
        hold_frac = (self.hold_ticks.float() / POST_GOAL_HOLD_TICKS).unsqueeze(-1)

        critic_extra = torch.cat([
            v_local, base_z, feet_rel_loc, feet_vel_loc, feet_ground,
            d_rp.clamp(0.0, 3.0), d_bp.clamp(0.0, 3.0), push_loc.clamp(-3.0, 3.0), b_spd, hold_frac,
        ], dim=-1)  # 24
        return actor_obs, torch.cat([actor_obs, critic_extra], dim=-1)

    def _apply_midcourse_perturbations(self):
        diff = float(self.difficulty)
        self.xfrc[:, 1, :] = 0.0
        self.push_force_xy.zero_()
        if diff < 0.05:
            return
        dev = self.device

        # Pelvis pushes across slalom, cut-in, AND even during post-goal stand (tests balance robustness!)
        do_push = (self.step_count == self.next_push_tick) & (self.step_count > 12)
        if do_push.any():
            p_ids = do_push.nonzero(as_tuple=False).flatten()
            np_n = len(p_ids)
            ang = 2.0 * math.pi * torch.rand(np_n, device=dev)
            u_mag = torch.rand(np_n, device=dev)
            dv = torch.where(
                u_mag < 0.15,
                0.002 + 0.03 * torch.rand(np_n, device=dev),
                (0.05 + 0.35 * torch.rand(np_n, device=dev)) * diff,
            )
            # Slightly gentler during stage 4 braking so it trains calm recovery
            dv = torch.where(self.goal_scored[p_ids], dv * 0.5, dv)
            fx = PELVIS_MASS * dv * torch.cos(ang) / DT_CTRL
            fy = PELVIS_MASS * dv * torch.sin(ang) / DT_CTRL
            self.xfrc[p_ids, 1, 0] = fx
            self.xfrc[p_ids, 1, 1] = fy
            self.push_force_xy[p_ids, 0] = fx
            self.push_force_xy[p_ids, 1] = fy
            self.next_push_tick[p_ids] = self.step_count[p_ids] + torch.randint(110, 260, (np_n,), device=dev)

        do_bk = (self.step_count == self.next_ball_kick_tick) & (self.step_count > 20) & (self.ball_stage < 3)
        if do_bk.any():
            b_ids = do_bk.nonzero(as_tuple=False).flatten()
            nb = len(b_ids)
            ang = 2.0 * math.pi * torch.rand(nb, device=dev)
            dv = (0.10 + 0.38 * torch.rand(nb, device=dev)) * diff
            self.qvel[b_ids, 28] += dv * torch.cos(ang)
            self.qvel[b_ids, 29] += dv * torch.sin(ang)
            self.next_ball_kick_tick[b_ids] = self.step_count[b_ids] + torch.randint(180, 360, (nb,), device=dev)

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        act = action.clamp(-4.0, 4.0)
        self.prev_feet_pos.copy_(self.xpos[:, [7, 13], :])
        self.target_q_t.copy_(self.default_dof_pos.unsqueeze(0) + ACTION_SCALE * act)
        self._apply_midcourse_perturbations()
        self._run_step_10x()
        self.xfrc[:, 1, :] = 0.0

        self.step_count += 1
        self.common_step += 1

        bad_num = (~torch.isfinite(self.qpos).all(dim=-1)) | (~torch.isfinite(self.qvel).all(dim=-1))
        if bad_num.any():
            self.qpos[bad_num] = self.nominal_qpos0.unsqueeze(0)
            self.qvel[bad_num] = 0.0
            self._run_forward()

        rxy = self.qpos[:, 0:2]
        rz = self.qpos[:, 2]
        q_wxyz = self.qpos[:, 3:7]
        bxy = self.qpos[:, 29:31]
        bz = self.qpos[:, 31]
        bvel = self.qvel[:, 28:30]
        yaw = yaw_from_quat_wxyz(q_wxyz)
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        gap = torch.linalg.norm(rxy - bxy, dim=-1)
        b_speed = torch.linalg.norm(bvel, dim=-1)
        v_r_xy = torch.linalg.norm(self.qvel[:, 0:2], dim=-1)
        w_r_sq = (self.qvel[:, 3:6] ** 2).sum(dim=-1)

        newly_acq = (~self.acquired) & (gap <= 0.42)
        self.acquired |= newly_acq

        # --- Pole crossings (Stages 0, 1, 2) ---
        rew_stage = torch.zeros(self.num_envs, device=self.device)
        wrong_side_fail = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for i in range(3):
            px, py = GATES_XY[i]
            sign = GATE_SIGNS[i]
            b_cross = (self.ball_stage == i) & (self.prev_ball_xy[:, 0] < px) & (bxy[:, 0] >= px)
            if b_cross.any():
                denom = (bxy[b_cross, 0] - self.prev_ball_xy[b_cross, 0]).clamp_min(1e-6)
                ratio = (px - self.prev_ball_xy[b_cross, 0]) / denom
                y_c = self.prev_ball_xy[b_cross, 1] + ratio * (bxy[b_cross, 1] - self.prev_ball_xy[b_cross, 1])
                clr = sign * (y_c - py)
                valid_b = (clr >= 0.23) & (clr <= 0.85)
                idx_c = b_cross.nonzero(as_tuple=False).flatten()
                good_ids, bad_ids = idx_c[valid_b], idx_c[~valid_b]
                if len(good_ids) > 0:
                    self.ball_stage[good_ids] = i + 1
                    rew_stage[good_ids] += (8.0 + 2.0 * i) + 2.0 * torch.exp(-((clr[valid_b] - 0.48) / 0.22) ** 2)
                if len(bad_ids) > 0:
                    rew_stage[bad_ids] -= 10.0
                    wrong_side_fail[bad_ids] = True

            r_cross = (self.robot_stage == i) & (self.prev_robot_xy[:, 0] < px) & (rxy[:, 0] >= px)
            if r_cross.any():
                denom = (rxy[r_cross, 0] - self.prev_robot_xy[r_cross, 0]).clamp_min(1e-6)
                ratio = (px - self.prev_robot_xy[r_cross, 0]) / denom
                y_c = self.prev_robot_xy[r_cross, 1] + ratio * (rxy[r_cross, 1] - self.prev_robot_xy[r_cross, 1])
                clr = sign * (y_c - py)
                valid_r = (clr >= 0.23) & (clr <= 0.85)
                idx_c = r_cross.nonzero(as_tuple=False).flatten()
                good_ids, bad_ids = idx_c[valid_r], idx_c[~valid_r]
                if len(good_ids) > 0:
                    self.robot_stage[good_ids] = i + 1
                    rew_stage[good_ids] += 5.0 + 1.5 * i
                if len(bad_ids) > 0:
                    rew_stage[bad_ids] -= 10.0
                    wrong_side_fail[bad_ids] = True

        # Slalom exit bonus at x >= 2.9225 (reward clean exit on way to cut-in!)
        exit_now = (~self.slalom_exit_passed) & (self.ball_stage == 3) & (bxy[:, 0] >= END_XY[0]) & (rxy[:, 0] >= END_XY[0] - 0.5)
        if exit_now.any():
            self.slalom_exit_passed[exit_now] = True
            rew_stage[exit_now] += 6.0

        # --- Goal Line Crossing Detection (Stage 3 -> Stage 4!) ---
        b_cross_goal = (~self.goal_scored) & (self.ball_stage == 3) & (self.prev_ball_xy[:, 0] < GOAL_X) & (bxy[:, 0] >= GOAL_X)
        missed_shot = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if b_cross_goal.any():
            denom = (bxy[b_cross_goal, 0] - self.prev_ball_xy[b_cross_goal, 0]).clamp_min(1e-6)
            ratio = (GOAL_X - self.prev_ball_xy[b_cross_goal, 0]) / denom
            y_g = self.prev_ball_xy[b_cross_goal, 1] + ratio * (bxy[b_cross_goal, 1] - self.prev_ball_xy[b_cross_goal, 1])
            in_mouth = (y_g.abs() <= GOAL_HALF_WIDTH) & (bz[b_cross_goal] <= GOAL_MAX_Z) & (self.robot_stage[b_cross_goal] >= 3)
            idx_g = b_cross_goal.nonzero(as_tuple=False).flatten()
            scored_ids = idx_g[in_mouth]
            wide_ids = idx_g[~in_mouth]
            if len(scored_ids) > 0:
                self.goal_scored[scored_ids] = True
                self.ball_stage[scored_ids] = 4
                self.hold_ticks[scored_ids] = 0
                # Extra accuracy bonus for dead-center shot inside +-0.85 m + speed bonus!
                center_b = 5.0 * torch.exp(-((y_g[in_mouth]) / 0.70) ** 2)
                spd_b = 4.0 * b_speed[scored_ids].clamp(0.0, 3.0) / 3.0
                rew_stage[scored_ids] += 28.0 + center_b + spd_b
            if len(wide_ids) > 0:
                rew_stage[wide_ids] -= 15.0
                missed_shot[wide_ids] = True

        # Advance Stage 4 post-goal stand hold timer!
        in_hold = self.goal_scored
        self.hold_ticks = torch.where(in_hold, self.hold_ticks + 1, self.hold_ticks)

        # --- Fall & Pole / Goal-Post Collisions ---
        pelvis_rzz = self.xmat[:, 1, 2, 2]
        v_base_sq = (self.qvel[:, 0:6] ** 2).sum(dim=-1)
        fell = (rz < 0.255) | (pelvis_rzz < 0.56) | (v_base_sq > 95.0) | bad_num

        d_ball_poles = torch.linalg.norm(bxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1)
        min_d_ball_pole = d_ball_poles.amin(dim=-1)
        body_xy = self.xpos[:, [1, 5, 7, 11, 13, 15, 19, 20, 24, 25], :2]
        min_d_body_pole = torch.linalg.norm(body_xy.unsqueeze(2) - self.gates_xy.view(1, 1, 3, 2), dim=-1).amin(dim=(1, 2))
        d_pelvis_pole = torch.linalg.norm(rxy.unsqueeze(1) - self.gates_xy.unsqueeze(0), dim=-1).amin(dim=-1)
        pole_hit = (min_d_ball_pole < 0.148) | (min_d_body_pole < 0.088) | (d_pelvis_pole < 0.155)

        # Keep robot out of goal posts / net!
        robot_in_goal = (rxy[:, 0] > 6.75) & (rxy[:, 1].abs() < 1.55)
        out_of_bounds = (
            (rxy[:, 0] < -4.5) | (rxy[:, 0] > 7.3) | (rxy[:, 1] < -2.6) | (rxy[:, 1] > 4.2) |
            ((~in_hold) & ((bxy[:, 0] < -4.5) | (bxy[:, 1] < -2.5) | (bxy[:, 1] > 4.4)))
        )

        # Ball lost far check (disabled once shooting from penalty box or goal scored!)
        in_shoot_zone = (self.ball_stage == 3) & (bxy[:, 0] >= 3.45) & (bxy[:, 1] <= 1.95) & (bxy[:, 1] >= -1.95)
        ball_lost_far = (~in_hold) & (~in_shoot_zone) & (gap > 2.2)

        # Full grand victory: all 3 poles + goal scored + 2.5 s stable standing without falling!
        stand_complete = self.goal_scored & (self.hold_ticks >= POST_GOAL_HOLD_TICKS) & (~fell) & (~robot_in_goal)
        timeout = self.step_count >= self.max_episode_steps

        # --- Pole 1 & Pole 2 Dead-Centered Touch-Chain Rhythm (preserves 100% official slalom!) ---
        feet_pos = self.xpos[:, [7, 13], :]
        d_feet_ball = torch.linalg.norm(feet_pos - self.qpos[:, 29:32].unsqueeze(1), dim=-1).amin(dim=-1)
        dv_ball = torch.linalg.norm(bvel - self.prev_bvel, dim=-1)
        prev_b_spd = torch.linalg.norm(self.prev_bvel, dim=-1)
        step_ball_dist = torch.linalg.norm(bxy - self.prev_ball_xy, dim=-1)

        touch_now = (d_feet_ball < 0.21) & ((dv_ball > 0.055) | (d_feet_ball < 0.142))
        self.ball_free_roll_accum = torch.where(touch_now, self.ball_free_roll_accum, self.ball_free_roll_accum + step_ball_dist)
        new_tap = touch_now & (self.ticks_since_touch >= 6) & (self.ball_stage < 3)
        rew_tap = torch.zeros(self.num_envs, device=self.device)
        if new_tap.any():
            fr = self.ball_free_roll_accum[new_tap]
            in_band = self.has_touched_once[new_tap] & (fr >= 0.172) & (fr <= 0.235) & (prev_b_spd[new_tap] >= 0.06)
            center_q = torch.exp(-((fr - 0.205) / 0.030) ** 2)
            bx_t, by_t = bxy[new_tap, 0], bxy[new_tap, 1]
            in_p1_arc = (bx_t >= -2.35) & (bx_t <= -1.62) & ((by_t - 2.418) >= 0.18) & ((by_t - 2.418) <= 0.88)
            in_p2_arc = (bx_t >= -0.33) & (bx_t <= 0.40) & ((2.546 - by_t) >= 0.18) & ((2.546 - by_t) <= 0.88)
            nt_ids = new_tap.nonzero(as_tuple=False).flatten()
            rew_tap[nt_ids] += 1.0 * in_band.float() * center_q
            cert_p1 = in_band & in_p1_arc & (self.p1_retouch_cnt[nt_ids] < 3)
            cert_p2 = in_band & in_p2_arc & (self.p2_retouch_cnt[nt_ids] < 3)
            rew_tap[nt_ids[cert_p1]] += 8.0 * center_q[cert_p1]
            rew_tap[nt_ids[cert_p2]] += 8.0 * center_q[cert_p2]
            self.p1_retouch_cnt[nt_ids[cert_p1]] += 1
            self.p2_retouch_cnt[nt_ids[cert_p2]] += 1
            self.has_touched_once[nt_ids] = True

        need_rhythm = (self.ball_stage < 2) & self.acquired & self.has_touched_once & (bxy[:, 0] > -2.60) & (bxy[:, 0] < 0.45)
        rew_tap -= 0.08 * need_rhythm.float() * (self.ball_free_roll_accum - 0.25).clamp_min(0.0).clamp_max(1.5)
        self.ball_free_roll_accum = torch.where(touch_now, torch.zeros_like(self.ball_free_roll_accum), self.ball_free_roll_accum)
        self.ticks_since_touch = torch.where(touch_now, torch.zeros_like(self.ticks_since_touch), self.ticks_since_touch + 1)
        self.in_foot_touch = touch_now
        self.prev_bvel.copy_(bvel)

        # --- Dense Potential Shaping + Stage 3 Shot Reward + Stage 4 Post-Goal Stand Hold ---
        wp_xy, curr_d_go = self._compute_target_waypoint_and_dist(bxy, self.ball_stage)
        d_progress = (self.prev_ball_dist_to_go - curr_d_go).clamp(-0.18, 0.22)

        dir_wp = wp_xy - bxy
        dir_wp_n = dir_wp / torch.linalg.norm(dir_wp, dim=-1, keepdim=True).clamp_min(1e-4)
        ideal_r = bxy - 0.24 * dir_wp_n
        curr_r_to_ideal = torch.linalg.norm(ideal_r - rxy, dim=-1)
        d_approach = (self.prev_robot_to_ideal - curr_r_to_ideal).clamp(-0.15, 0.15)

        active_f = (~in_hold).float()
        pre_p3_f = (self.ball_stage < 3).float()
        cut_f = ((self.ball_stage == 3) & (~in_shoot_zone)).float()
        shoot_f = in_shoot_zone.float()
        hold_f = in_hold.float()

        # 1. Ball progress along full S-weave -> Cut-In -> Goal Net!
        rew_ball_prog = active_f * (14.0 * pre_p3_f + 13.0 * cut_f + 16.0 * shoot_f) * d_progress

        # 2. Approach & tight possession (pre-P3 strict <= 0.42 m; cut-in gentle carry; shoot zone FREE to strike!)
        carry_f = pre_p3_f + cut_f
        rew_approach = (carry_f + 0.6 * shoot_f) * (4.0 * d_approach) + carry_f * 0.10 * torch.exp(-((gap - 0.25) / 0.22) ** 2)
        gap_excess = (gap - 0.40).clamp_min(0.0)
        rew_gap_guard = (
            -pre_p3_f * self.acquired.float() * (1.8 * gap_excess + 3.0 * (gap - 0.45).clamp_min(0.0))
            -cut_f * 0.65 * (gap - 0.55).clamp_min(0.0)
        )

        # Speed regulation inside P1 & P2 arcs (preserves 45mm/49mm retouch margin!)
        in_arc_p1 = (bxy[:, 0] >= -2.55) & (bxy[:, 0] <= -1.55) & (self.ball_stage <= 1)
        in_arc_p2 = (bxy[:, 0] >= -0.50) & (bxy[:, 0] <=  0.48) & (self.ball_stage <= 2)
        rew_ball_spd_cap = (
            -pre_p3_f * 0.40 * (b_speed - 1.25).clamp_min(0.0)
            -(in_arc_p1 | in_arc_p2).float() * 1.40 * (b_speed - 0.78).clamp_min(0.0)
        )

        # 3. CRISP ON-TARGET GOAL SHOT REWARD (Stage 3b inside shooting zone!)
        to_goal = self.goal_center_xy.unsqueeze(0) - bxy
        to_goal_n = to_goal / torch.linalg.norm(to_goal, dim=-1, keepdim=True).clamp_min(1e-4)
        v_to_goal = (bvel * to_goal_n).sum(dim=-1)
        # Predict where ball crosses x = GOAL_X along current velocity vector
        dt_to_goal = ((GOAL_X - bxy[:, 0]) / bvel[:, 0].clamp_min(0.25)).clamp(0.0, 5.0)
        y_proj = bxy[:, 1] + bvel[:, 1] * dt_to_goal
        on_target = (bvel[:, 0] > 0.5) & (y_proj.abs() <= 1.10)
        rew_shot_vel = shoot_f * on_target.float() * 0.45 * v_to_goal.clamp(0.0, 4.5)
        # One-time crisp strike bonus (encourages athletic kicking rather than timid pushing!)
        crisp_strike = in_shoot_zone & (~self.strike_bonus_given) & on_target & (v_to_goal >= 1.75) & (bxy[:, 0] < 6.45)
        rew_strike = torch.zeros(self.num_envs, device=self.device)
        if crisp_strike.any():
            self.strike_bonus_given[crisp_strike] = True
            rew_strike[crisp_strike] = 10.0

        # Keep robot cleanly outside the goal net (stay <= 6.2 m when shooting/holding!)
        rew_goal_keepout = -1.8 * (rxy[:, 0] - 6.20).clamp_min(0.0) * (rxy[:, 1].abs() < 1.8).float()

        # 4. Facing alignment & FOV-exact unimodal CCW scan!
        fwd_vec = torch.stack([cy, sy], dim=-1)
        to_ball_n = (bxy - rxy) / gap.clamp_min(1e-4).unsqueeze(-1)
        cos_face_ball = (fwd_vec * to_ball_n).sum(dim=-1)
        cos_face_wp = (fwd_vec * dir_wp_n).sum(dim=-1)
        ball_out_fov = (cos_face_ball < 0.58).float() * active_f
        rew_scan = 0.14 * ball_out_fov * self.qvel[:, 5].clamp(-2.5, 2.5)
        rew_face = active_f * (0.06 * cos_face_ball + 0.05 * cos_face_wp) + rew_scan

        # 5. STAGE 4: POST-GOAL ROCK-SOLID STANDING BALANCE HOLD (2.5 s = 125 ticks!)
        proj_g = quat_rotate_inverse_torch(q_wxyz, self.g_world)
        tilt_sq = proj_g[:, 0]**2 + proj_g[:, 1]**2
        dof_err_sq = ((self.qpos[:, 7:29] - self.default_dof_pos.unsqueeze(0)) ** 2).mean(dim=-1)
        rew_hold = hold_f * (
            0.30 * torch.exp(-8.0 * tilt_sq)
            + 0.35 * torch.exp(-3.5 * (v_r_xy ** 2))
            + 0.18 * torch.exp(-18.0 * ((rz - 0.425) ** 2))
            + 0.15 * torch.exp(-3.0 * dof_err_sq)
            - 0.08 * w_r_sq.clamp_max(10.0)
        )

        # 6. Pole barrier, uprightness, smoothness, energy
        rew_pole_barrier = (
            -1.2 * (0.26 - min_d_ball_pole).clamp_min(0.0)
            -1.5 * (0.26 - d_pelvis_pole).clamp_min(0.0)
            -0.8 * (0.18 - min_d_body_pole).clamp_min(0.0)
        )
        rew_upright = active_f * (0.06 * torch.exp(-6.0 * tilt_sq) + 0.03 * torch.exp(-15.0 * (rz - 0.42)**2))
        rew_alive = 0.03 * (~fell).float()
        rew_act_rate = -(0.012 * active_f + 0.04 * hold_f) * ((act - self.prev_action) ** 2).mean(dim=-1)
        rew_act_acc = -0.005 * ((act - 2.0 * self.prev_action + self.prev_prev_action) ** 2).mean(dim=-1)
        rew_torque = -1.5e-5 * (self.ctrl ** 2).sum(dim=-1)
        rew_acq_bonus = 1.5 * newly_acq.float()

        # 7. Terminal bonuses & penalties
        time_bonus = (1.0 - self.step_count.float() / self.max_episode_steps).clamp(0.0, 1.0)
        fall_pen = torch.where(in_hold, 28.0, 14.0) * fell.float()
        rew_terminal = (
            (40.0 + 10.0 * time_bonus) * stand_complete.float()
            - fall_pen
            - 15.0 * pole_hit.float()
            - 10.0 * robot_in_goal.float()
            - 8.0 * ball_lost_far.float()
            - 5.0 * out_of_bounds.float()
        )

        task_reward = (
            rew_ball_prog + rew_approach + rew_gap_guard + rew_ball_spd_cap
            + rew_shot_vel + rew_strike + rew_goal_keepout + rew_face + rew_hold
            + rew_pole_barrier + rew_stage + rew_tap + rew_acq_bonus
            + rew_upright + rew_alive + rew_act_rate + rew_act_acc + rew_torque
            + rew_terminal
        )

        curr_amp_obs = self._compute_amp_obs()
        amp_transition = torch.cat([self.prev_amp_obs, curr_amp_obs], dim=-1)

        terminated = fell | pole_hit | wrong_side_fail | missed_shot | robot_in_goal | out_of_bounds | ball_lost_far | stand_complete
        done = terminated | timeout

        if done.any():
            d_ids = done.nonzero(as_tuple=False).flatten()
            a = min(0.25, len(d_ids) / 2048.0)
            self.ep_goal_ema = (1 - a) * self.ep_goal_ema + a * self.goal_scored[d_ids].float().mean().item()
            self.ep_stand_succ_ema = (1 - a) * self.ep_stand_succ_ema + a * stand_complete[d_ids].float().mean().item()
            self.ep_fall_ema = (1 - a) * self.ep_fall_ema + a * fell[d_ids].float().mean().item()
            self.ep_pole_ema = (1 - a) * self.ep_pole_ema + a * pole_hit[d_ids].float().mean().item()
            self.ep_len_ema = (1 - a) * self.ep_len_ema + a * self.step_count[d_ids].float().mean().item()
            fc_mask = self.cohort[d_ids] < 2
            if fc_mask.any():
                fc_ids = d_ids[fc_mask]
                af = min(0.25, len(fc_ids) / 1024.0)
                self.fc_goal_ema = (1 - af) * self.fc_goal_ema + af * self.goal_scored[fc_ids].float().mean().item()
                self.fc_stand_ema = (1 - af) * self.fc_stand_ema + af * stand_complete[fc_ids].float().mean().item()

        self.prev_ball_xy.copy_(bxy)
        self.prev_robot_xy.copy_(rxy)
        self.prev_ball_dist_to_go.copy_(curr_d_go)
        self.prev_robot_to_ideal.copy_(curr_r_to_ideal)
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(act)
        self.prev_amp_obs.copy_(curr_amp_obs)

        prop_now = self._compute_proprio_frame()
        self.proprio_hist[:, :-1, :] = self.proprio_hist[:, 1:, :].clone()
        self.proprio_hist[:, -1, :] = prop_now

        if done.any():
            self.reset_idx(done.nonzero(as_tuple=False).flatten())

        actor_obs, critic_obs = self.get_observations()
        return actor_obs, critic_obs, task_reward, done, {
            "time_outs": timeout & (~terminated),
            "amp_transition": amp_transition,
            "stand_complete": stand_complete,
            "goal_scored": self.goal_scored,
            "fell": fell,
        }


if __name__ == "__main__":
    env = Q1SlalomShootWarpEnv(num_envs=8192)
    a, c = env.get_observations()
    act = torch.zeros(8192, 22, device=env.device)
    for _ in range(5):
        env.step(act)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        a, c, r, d, inf = env.step(act)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"Q1SlalomShootWarpEnv OK: {30*8192/dt:,.0f} ctrl_steps/s | actor={tuple(a.shape)} critic={tuple(c.shape)} finite={torch.isfinite(a).all().item()}", flush=True)
