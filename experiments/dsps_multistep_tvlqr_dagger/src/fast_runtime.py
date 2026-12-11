"""High-throughput, bit-exact simulation & inference runtime for Q1 DSP on multi-core WSL.

Key optimizations (all bit-exact / float32-exact, zero approximation):
1. Pre-fork Copy-on-Write sharing of Q1Runner / MjModel / SuperMimic (~1.4 GB shared once across all workers!).
2. FastOnboardSensors: bit-exact nominal pre-push render skip (if qpos == nom_qpos[k], reuse nom_rgb[k]).
3. FastNeonV4Policy:
   - Precomputes static nominal branch tables (cam_nom, x_nom, cmd_nom, phase) once at model load.
   - Exploits CAMERA_INTERVAL=2 to cache active CoordFlowCameraEncoder features on even ticks & reuse on odd ticks (4x fewer CNN calls total!).
   - Uses direct matvec instead of einsum for 1-step CPU inference.
4. FastEvalPool: persistent reusable worker pool across arbitrarily many configs/checkpoints with in-worker model cache.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
for p in (str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from neon_io import FROZEN_RESIDUAL_GAIN, OnboardSensors
from neon_student_v2 import OnboardImuIntegrator
from push_imu import ImuSensors, make_imu_runner
from push_student import PushStudent
from recovery_io import NOMINAL, WEIGHTS, pulse, read
from recovery_student import LEG_BOUND
from referee_v2 import score_v2_from_trace
from sim import CAMERA_INTERVAL, IMAGE_SIDE, Observation, episode
from student_v4 import ACTION_CLIP_V4, NeonV4Net, prev_fresh_index


class FastOnboardSensors(OnboardSensors):
    """Bit-exact OnboardSensors that skips MuJoCo rendering whenever full qpos matches nominal bit-for-bit."""

    def __init__(self, runner, *, use_camera=False, nom_qpos=None, nom_rgb=None):
        super().__init__(runner, use_camera=use_camera)
        self.nom_qpos = nom_qpos
        self.nom_rgb = nom_rgb
        self.render_calls = 0
        self.skip_calls = 0

    def observe(self, runner, tick, *, blocked_from=None):
        obs = ImuSensors.observe(self, runner, tick, blocked_from=blocked_from)
        if not self.use_camera:
            return obs
        if blocked_from is not None and tick >= blocked_from:
            self.rgb_buf[:] = 0
        elif tick % CAMERA_INTERVAL == 0:
            if (
                self.nom_qpos is not None
                and self.nom_rgb is not None
                and tick < len(self.nom_qpos)
                and np.array_equal(runner.env.d.qpos, self.nom_qpos[tick])
            ):
                self.rgb_buf = self.nom_rgb[tick]
                self.skip_calls += 1
            else:
                self.rgb_buf = self._render_cam(runner.env.d)
                self.render_calls += 1
        return Observation(obs.seconds, obs.body, self.rgb_buf.copy())


class CachedV4Model:
    """Loaded NeonV4Net with precomputed static nominal branch tables (cam_nom, x_nom, cmd_nom, phase)."""

    def __init__(self, ckpt_path, use_ema=True):
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert saved["format"] == "neon-multistep-student-v4", f"Bad format: {saved.get('format')}"
        self.use_camera = bool(saved["use_camera"])
        self.model = NeonV4Net(
            use_camera=self.use_camera,
            hidden_dim=int(saved["hidden_dim"]),
            n_layers=int(saved["n_layers"]),
            n_laws=int(saved["n_laws"]),
        ).eval()
        w_key = "ema_weights" if (use_ema and "ema_weights" in saved) else "weights"
        self.model.load_state_dict(saved[w_key], strict=True)

        self.body_ref_np = saved["body_ref"].numpy()
        self.motor_ref_np = saved["motor_ref"].numpy()
        self.rgb_ref_np = saved["rgb_ref"].numpy() if self.use_camera else None
        self.nom_R_imu = saved["nom_R_imu"].numpy()
        self.nom_aw_imu = saved["nom_aw_imu"].numpy()
        self.init_R_imu = saved["init_R_imu"].numpy()

        # Precompute static nominal tables for all 725 ticks ONCE!
        with torch.inference_mode():
            m = self.model
            T = len(self.body_ref_np)
            bref = torch.from_numpy(self.body_ref_np.astype(np.float32))[None]  # (1, T, 5, 53)
            ticks = torch.arange(T, dtype=torch.long)[None]                      # (1, T)
            leg_f, sup_l, cmd_n = m._legacy_pass(bref, bref)
            theta = ticks.float().unsqueeze(-1) * m.phase_freqs
            phase_emb = torch.cat((theta.sin(), theta.cos()), dim=-1)            # (1, T, 40)

            zeros53 = torch.zeros(1, T, 53, dtype=torch.float32)
            zeros_od = torch.zeros(1, T, 15, dtype=torch.float32)
            zeros_du = torch.zeros(1, T, 22, dtype=torch.float32)
            feats = [zeros53, zeros53, zeros53, zeros_od, zeros_du, phase_emb, leg_f, sup_l.sigmoid()]

            if self.use_camera:
                # Only compute unique even-tick nominal frames (363 frames) and expand to 725!
                even_idx = list(range(0, T, CAMERA_INTERVAL))
                r_even = torch.from_numpy(self.rgb_ref_np[even_idx].astype(np.float32))
                rp_even = torch.from_numpy(
                    np.stack([self.rgb_ref_np[prev_fresh_index(k)] for k in even_idx], axis=0).astype(np.float32)
                )
                cam_even = m.cam_enc(r_even, r_even, rp_even, rp_even)           # (363, 132)
                slot_map = torch.tensor([k // CAMERA_INTERVAL for k in range(T)], dtype=torch.long)
                cam_n = cam_even[slot_map][None]                                 # (1, T, 132)
                feats.append(cam_n)
                self.cam_nom_tbl = cam_n[0].contiguous()                         # (T, 132)
                self.rgb_ref_f32 = torch.from_numpy(self.rgb_ref_np.astype(np.float32))
            else:
                self.cam_nom_tbl = None
                self.rgb_ref_f32 = None

            self.x_nom_tbl = m.in_proj(torch.cat(feats, dim=-1))[0].contiguous()  # (T, hidden)
            self.cmd_nom_tbl = cmd_n[0].contiguous()                               # (T, 13)
            self.phase_tbl = phase_emb[0].contiguous()                             # (T, 40)
            self.body_ref_t = torch.from_numpy(self.body_ref_np.astype(np.float32))
            self.zeros53 = torch.zeros(1, 1, 53, dtype=torch.float32)
            self.zeros15 = torch.zeros(1, 1, 15, dtype=torch.float32)
            self.zeros3 = torch.zeros(3, dtype=torch.float32)
            self.zeros18 = torch.zeros(1, 1, 18, dtype=torch.float32)


class FastNeonV4Policy:
    """Bit-exact fast inference wrapper for NeonV4Net (single or ensemble) with CAMERA_INTERVAL=2 CNN cache."""

    def __init__(
        self, cached_members, *, gain=1.0,
        res_fade_start=505, res_fade_end=518,
        rxy_tail_floor=0.3, rxy_fade_start=506, rxy_fade_end=522,
        old=None,
    ):
        """cached_members: list of (CachedV4Model, weight)."""
        self.cmodels = [cm for cm, _ in cached_members]
        ws = [float(w) for _, w in cached_members]
        wsum = sum(ws)
        self.weights = [w / wsum for w in ws]
        ref = self.cmodels[0]
        self.use_camera = ref.use_camera
        self.body_ref = ref.body_ref_np
        self.motor_ref = ref.motor_ref_np
        self.rgb_ref = ref.rgb_ref_np
        self.old = PushStudent(WEIGHTS) if old is None else old
        self.imu = OnboardImuIntegrator(ref.nom_R_imu, ref.nom_aw_imu, ref.init_R_imu)
        self.gain = float(gain)
        self.res_fade_start = res_fade_start
        self.res_fade_end = res_fade_end
        self.rxy_tail_floor = float(rxy_tail_floor)
        self.rxy_fade_start = rxy_fade_start
        self.rxy_fade_end = rxy_fade_end
        self.cnn_calls = 0
        self.cnn_cache_hits = 0
        self.reset()

    def reset(self):
        self.old.reset()
        self.imu.reset()
        n = len(self.cmodels)
        self.h_acts = [None] * n
        self.h_noms = [None] * n
        self.prev_du = np.zeros(22, dtype=np.float32)
        self.active = False
        self.cur_fresh_rgb = None
        self.prev_fresh_rgb = None
        # Per-member CAMERA_INTERVAL=2 active CNN cache
        self._cam_slot = -1
        self._last_cam_rgb = None
        self._cam_feats = [None] * n

    @staticmethod
    def _cos_down(k, s0, s1):
        if s0 is None or k <= s0:
            return 1.0
        if k >= s1:
            return 0.0
        return 0.5 * (1.0 + np.cos(np.pi * (k - s0) / float(s1 - s0)))

    @torch.inference_mode()
    def _step_one(self, cm, i, k, b_t, od_t, pdu_t, cam_a, rf, rxy_m):
        m = cm.model
        br_t = cm.body_ref_t[k:k + 1][None]  # (1, 1, 5, 53)

        # Active branch
        leg_feat, sup_logits, cmd_a = m._legacy_pass(b_t, br_t)
        dy_cur = ((b_t[:, :, -1] - br_t[:, :, -1]) / m.body_scale).clamp(-12.0, 12.0)
        dy_lag = ((b_t[:, :, 0] - br_t[:, :, 0]) / m.body_scale).clamp(-12.0, 12.0)
        dy_diff = (((b_t[:, :, -1] - b_t[:, :, -2]) - (br_t[:, :, -1] - br_t[:, :, -2])) / m.body_scale).clamp(-12.0, 12.0)
        phase_emb = cm.phase_tbl[k:k + 1][None]  # (1, 1, 40)

        feats = [dy_cur, dy_lag, dy_diff, od_t.clamp(-8.0, 8.0), (pdu_t / 0.25).clamp(-4.0, 4.0), phase_emb, leg_feat, sup_logits.sigmoid()]
        if self.use_camera:
            feats.append(cam_a)
        x_a = m.in_proj(torch.cat(feats, dim=-1))
        x_n = cm.x_nom_tbl[k:k + 1][None]
        # Fuse active + nominal into a single B=2 GRU + LayerNorm + state_head call!
        x_an = torch.cat((x_a, x_n), dim=0)  # (2, 1, hidden)
        h_in = None if self.h_acts[i] is None else torch.cat((self.h_acts[i], self.h_noms[i]), dim=1)
        h_gru_an, h_out_an = m.gru(x_an, h_in)
        h_an = m.gru_norm(h_gru_an + 0.35 * x_an)
        h_a, h_n = h_an[0:1], h_an[1:2]
        self.h_acts[i], self.h_noms[i] = h_out_an[:, 0:1].contiguous(), h_out_an[:, 1:2].contiguous()

        if self.use_camera:
            st_an = torch.cat((
                h_an,
                torch.cat((cam_a, cm.cam_nom_tbl[k:k + 1][None]), dim=0),
                torch.cat((dy_cur, cm.zeros53), dim=0),
            ), dim=-1)
        else:
            st_an = torch.cat((h_an, torch.cat((dy_cur, cm.zeros53), dim=0)), dim=-1)
        lat_an = m.state_head(st_an)
        lat_a, lat_n = lat_an[0:1], lat_an[1:2]
        cmd_n = cm.cmd_nom_tbl[k:k + 1][None]

        latent_norm = lat_a - lat_n
        latent_phys = latent_norm * m.latent_scale
        leg_res = (cmd_a - cmd_n).tanh()[:, :, 1:] * (LEG_BOUND * FROZEN_RESIDUAL_GAIN)

        ctrl_ctx = torch.cat((h_a, phase_emb, latent_norm), dim=-1)
        law_w = F.softmax(m.law_head(ctrl_ctx), dim=-1)[0, 0]  # (4,)
        bg = (1.0 + 0.60 * torch.tanh(m.block_gate_head(ctrl_ctx)))[0, 0]  # (5,)
        g_rpos, g_rrot, g_joint, g_bpos, g_bvel = bg[0], bg[1], bg[2], bg[3], bg[4]

        dq_j = (b_t[0, 0, -1, 0:22] - br_t[0, 0, -1, 0:22]) * g_joint
        dv_j = (b_t[0, 0, -1, 22:44] - br_t[0, 0, -1, 22:44]) * g_joint
        lp = latent_phys[0, 0]
        e_vec = torch.cat((
            lp[0:2] * (g_rpos * rxy_m),
            lp[2:3] * g_rpos,
            lp[3:6] * g_rrot,
            dq_j,
            lp[6:9] * g_bpos,
            cm.zeros3,
            lp[9:12] * g_rpos,
            lp[12:15] * g_rrot,
            dv_j,
            lp[15:18] * g_bvel,
            cm.zeros3,
        ), dim=0)  # (68,)

        # Direct BLAS matvec across the 4 basis laws!
        K_k = m.K_bank[:, k]  # (4, 22, 68)
        du_all = -torch.matmul(K_k, e_vec)  # (4, 22)
        du_lqg = m.lqg_scale * torch.matmul(law_w, du_all)  # (22,)

        if rf > 1e-6:
            res_in_an = torch.cat((
                h_an,
                torch.cat((dy_cur, cm.zeros53), dim=0),
                torch.cat((od_t.clamp(-8.0, 8.0), cm.zeros15), dim=0),
                phase_emb.expand(2, -1, -1),
                torch.cat((latent_norm, cm.zeros18), dim=0),
            ), dim=-1)
            res_out = m.res_head(res_in_an)
            du_res = (res_out[0, 0] - res_out[1, 0]) * rf
        else:
            du_res = torch.zeros(22, dtype=torch.float32)

        du_raw = du_lqg + du_res
        if rf > 1e-6:
            du_raw = torch.cat((du_raw[:12] + leg_res[0, 0] * rf, du_raw[12:]), dim=0)
        du_out = ACTION_CLIP_V4 * torch.tanh(du_raw / ACTION_CLIP_V4)
        return du_out.numpy().astype(np.float64)

    @torch.inference_mode()
    def act(self, body, rgb=None):
        k = min(self.old.phase, len(self.motor_ref) - 1)
        old_u = self.old.act(body)
        odom_feat = self.imu.step(k, body[-1])

        if self.use_camera:
            if k == 0 or self.cur_fresh_rgb is None:
                self.cur_fresh_rgb = np.asarray(rgb, dtype=np.uint8).copy()
                self.prev_fresh_rgb = self.cur_fresh_rgb.copy()
            elif k % CAMERA_INTERVAL == 0:
                self.prev_fresh_rgb = self.cur_fresh_rgb
                self.cur_fresh_rgb = np.asarray(rgb, dtype=np.uint8).copy()

        if not self.active:
            same_b = np.array_equal(body, self.body_ref[k])
            same_r = (not self.use_camera) or np.array_equal(rgb, self.rgb_ref[k]) or (k >= 440)
            if same_b and same_r:
                return old_u.copy()
            self.active = True

        # Active CAMERA_INTERVAL=2 CNN feature caching (guaranteed bit-exact via slot + pixel memcmp!)
        if self.use_camera:
            slot = k // CAMERA_INTERVAL
            if slot != self._cam_slot or self._last_cam_rgb is None or not np.array_equal(rgb, self._last_cam_rgb):
                kp = prev_fresh_index(k)
                r_t = torch.from_numpy(np.asarray(rgb, dtype=np.float32))[None, None]
                rp_t = torch.from_numpy(self.prev_fresh_rgb.astype(np.float32))[None, None]
                ref0 = self.cmodels[0]
                rr_t = ref0.rgb_ref_f32[k:k + 1][None]
                rrp_t = ref0.rgb_ref_f32[kp:kp + 1][None]
                for i, cm in enumerate(self.cmodels):
                    self._cam_feats[i] = cm.model.cam_enc(r_t, rr_t, rp_t, rrp_t)
                    self.cnn_calls += 1
                self._cam_slot = slot
                self._last_cam_rgb = np.asarray(rgb, dtype=np.uint8).copy()
            else:
                self.cnn_cache_hits += len(self.cmodels)

        b_t = torch.from_numpy(np.asarray(body, dtype=np.float32))[None, None]
        od_t = torch.from_numpy(odom_feat)[None, None]
        pdu_t = torch.from_numpy(self.prev_du)[None, None]

        rf = self._cos_down(k, self.res_fade_start, self.res_fade_end)
        rxy_c = self._cos_down(k, self.rxy_fade_start, self.rxy_fade_end)
        rxy_m = self.rxy_tail_floor + (1.0 - self.rxy_tail_floor) * rxy_c

        du_acc = np.zeros(22, dtype=np.float64)
        for i, (cm, w) in enumerate(zip(self.cmodels, self.weights)):
            cam_a = self._cam_feats[i] if self.use_camera else None
            du_acc += w * self._step_one(cm, i, k, b_t, od_t, pdu_t, cam_a, rf, rxy_m)

        du = du_acc * self.gain
        self.prev_du = du.astype(np.float32)
        return self.motor_ref[k] + du


# --- Persistent Pre-Fork Copy-on-Write Worker Pool (Reusable Across Multi-Config Evaluations!) ---
_SHARED_PARENT = {}
_CHILD_STATE = {}


def _init_cow_child(use_camera):
    torch.set_num_threads(1)
    # Reuse shared read-only MjModel & SuperMimic from parent, allocate fresh per-child MjData + OpenGL renderer!
    runner = _SHARED_PARENT["runner"]
    runner.env.d = mujoco.MjData(runner.env.m)
    sensors = FastOnboardSensors(
        runner,
        use_camera=use_camera,
        nom_qpos=_SHARED_PARENT["nom_qpos"],
        nom_rgb=_SHARED_PARENT["nom_rgb"],
    )
    _CHILD_STATE.clear()
    _CHILD_STATE.update(
        runner=runner,
        sensors=sensors,
        offset=_SHARED_PARENT["offset"],
        use_camera=use_camera,
        model_cache={},    # (ckpt_str, use_ema) -> CachedV4Model
        policy_cache={},   # cfg_key -> FastNeonV4Policy
        old_pol=PushStudent(WEIGHTS),
    )


def _get_policy(cfg):
    key = repr(sorted(cfg.items()))
    pol = _CHILD_STATE["policy_cache"].get(key)
    if pol is not None:
        return pol
    cached_members = []
    for ckpt_str, use_ema, w in cfg["members"]:
        mkey = (ckpt_str, bool(use_ema))
        cm = _CHILD_STATE["model_cache"].get(mkey)
        if cm is None:
            cm = CachedV4Model(ckpt_str, use_ema=bool(use_ema))
            _CHILD_STATE["model_cache"][mkey] = cm
        cached_members.append((cm, float(w)))
    pol = FastNeonV4Policy(
        cached_members,
        gain=cfg.get("gain", 1.0),
        res_fade_start=cfg.get("res_fade_start", 505),
        res_fade_end=cfg.get("res_fade_end", 518),
        rxy_tail_floor=cfg.get("rxy_tail_floor", 0.3),
        rxy_fade_start=cfg.get("rxy_fade_start", 506),
        rxy_fade_end=cfg.get("rxy_fade_end", 522),
        old=_CHILD_STATE["old_pol"],
    )
    _CHILD_STATE["policy_cache"][key] = pol
    return pol


def _eval_task(args):
    spec, cfg = args
    pol = _get_policy(cfg)
    pol.reset()
    dist = None if spec is None else pulse(spec)
    tr = episode(
        _CHILD_STATE["runner"],
        _CHILD_STATE["offset"],
        lambda k, obs: pol.act(obs.body, obs.rgb if pol.use_camera else None),
        sensors=_CHILD_STATE["sensors"],
        pulse=dist,
        record=False,
    )
    sc = score_v2_from_trace(tr)
    return dict(
        case="nominal" if spec is None else spec["case"],
        stage="nominal" if spec is None else spec["stage"],
        passed_v2=sc["passed_v2"],
        passed_v2_lane=sc["passed_v2_lane"],
        passed_v1=sc["passed_v1"],
        no_fall=sc["first_fall_s"] is None,
        poles_v2=sc["poles_v2"],
        joint_finish_s=sc["joint_finish_s"],
        max_gap_pre_p3_m=sc["max_gap_pre_p3_m"],
        failures_v2=sc["failures_v2"],
    )


class FastEvalPool:
    """Persistent fork-CoW worker pool reusable across arbitrary configs without respawning."""

    def __init__(self, *, workers=16, use_camera=True, plant_dir=None):
        os.environ["LP_NUM_THREADS"] = "1"
        reg = read(EXP / "registration.json")
        if "runner" not in _SHARED_PARENT:
            pdir = Path(plant_dir) if plant_dir else (EXP / "eval_plants_shared")
            pdir.mkdir(parents=True, exist_ok=True)
            _SHARED_PARENT["runner"] = make_imu_runner(pdir)
            with np.load(NOMINAL, allow_pickle=False) as z:
                _SHARED_PARENT["nom_qpos"] = z["qpos"].copy()
            with np.load(EXP / "teacher" / "nominal-onboard-ref.npz", allow_pickle=False) as z:
                _SHARED_PARENT["nom_rgb"] = z["rgb_ref"].copy()
            _SHARED_PARENT["offset"] = np.asarray(reg["offset_forward_left_m"])

        ctx = mp.get_context("fork")
        self.workers = int(workers)
        self.ex = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=ctx,
            initializer=_init_cow_child,
            initargs=(bool(use_camera),),
        )

    def eval_cases(self, cases, cfg):
        return list(self.ex.map(_eval_task, [(c, cfg) for c in cases], chunksize=1))

    def close(self):
        self.ex.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
