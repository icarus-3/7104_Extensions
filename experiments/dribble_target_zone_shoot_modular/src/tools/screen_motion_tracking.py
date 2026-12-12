"""Bounded PD replay diagnostic of Q1 CSV references, not learned imitation.

No root forcing, pose teleporting after reset, or stabilizing external forces.
A failure here is a review flag: a learned feedback policy may do better than PD.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'shared/supermimic'))
import mujoco
import numpy as np
import torch
from expert.runtime import SoccerPlayer, quat_rotate


class ZeroPolicy(torch.nn.Module):
    def forward(self, obs, history):
        return torch.zeros((len(obs), 22), dtype=obs.dtype, device=obs.device)


def screen(path, initial_lift):
    sim = SoccerPlayer(seed=42, reset_mode='default', training_spawns=False, policy=ZeroPolicy())
    model, data, cfg = sim.model, sim.data, sim.cfg
    header = path.open().readline().strip().split(',')
    names = cfg['asset']['dof_names']
    expected = ['x','y','z','qx','qy','qz','qw','v_x','v_y','v_z','w_x','w_y','w_z']
    expected += ['q_' + n for n in names] + ['dq_' + n for n in names]
    if header != expected:
        raise ValueError('Reference joint/header order mismatch: ' + str(path))
    values = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Invalid reference values: ' + str(path))
    quats = values[:, 3:7]
    if np.max(np.abs(np.linalg.norm(quats, axis=1) - 1)) > 1e-3:
        raise ValueError('Nonunit reference quaternion: ' + str(path))
    dt = model.opt.timestep * sim.decimation
    if not np.isclose(dt, .02):
        raise ValueError('Expected archived reference rate of 50 Hz')
    refs = values[:, 13:35]
    limits = model.jnt_range[model.actuator_trnid[:, 0]]
    desired = (refs - sim.default_pos) / sim.action_scale
    clipped = np.clip(desired, -cfg['normalization']['clip_actions'], cfg['normalization']['clip_actions'])
    targets = np.clip(sim.default_pos + sim.action_scale * clipped, limits[:, 0], limits[:, 1])
    result = dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), frames=len(values),
                  duration_s=(len(values)-1)*dt, reference_min_height_m=float(values[:, 2].min()),
                  reference_joint_limit_fraction=float(((refs < limits[:,0]) | (refs > limits[:,1])).mean()),
                  action_clipped_fraction=float((np.abs(desired) > cfg['normalization']['clip_actions']).mean()))
    mujoco.mj_resetData(model, data)
    a = sim.root_addr
    first = values[0]
    # Recenter XY; optional initial lift matches the runtime reference reset.
    data.qpos[a:a+7] = [0,0,first[2]+initial_lift,*first[[6,3,4,5]]]
    data.qpos[sim.pos_addrs] = refs[0]
    v = int(model.jnt_dofadr[sim.root_joint])
    data.qvel[v:v+3] = quat_rotate(first[3:7], first[7:10])
    data.qvel[v+3:v+6] = first[10:13]
    data.qvel[sim.vel_addrs] = first[35:57]
    data.qpos[sim.ball_addr:sim.ball_addr+7] = [30,30,.11,1,0,0,0]
    mujoco.mj_forward(model,data)
    min_height = float(data.qpos[a+2])
    joint_errors, xy_errors, orientation_errors = [], [], []
    cause = 'completed'
    saturated, torque_count, controls = 0, 0, 0
    for i in range(len(values)-1):
        for _ in range(sim.decimation):
            torque = sim.kp * (targets[i] - data.qpos[sim.pos_addrs]) - sim.kd * data.qvel[sim.vel_addrs]
            saturated += int((np.abs(torque) > sim.effort_limits).sum())
            torque_count += len(torque)
            data.ctrl[:] = np.clip(torque, -sim.effort_limits, sim.effort_limits)
            mujoco.mj_step(model,data)
            min_height = min(min_height, float(data.qpos[a+2]))
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                cause = 'nonfinite'; break
            if data.qpos[a+2] < cfg['rewards']['terminate_height']:
                cause = 'fall_height'; break
            if np.square(data.qvel[v:v+6]).sum() > cfg['rewards']['terminate_vel']:
                cause = 'fall_velocity'; break
        controls += 1
        joint_errors.append(np.square(data.qpos[sim.pos_addrs]-refs[i+1]).mean())
        reference_xy = values[i+1,:2]-first[:2]
        xy_errors.append(np.square(data.qpos[a:a+2]-reference_xy).sum())
        actual = data.qpos[a+3:a+7]
        reference = values[i+1,[6,3,4,5]]
        angle = 2*np.arccos(np.clip(abs(np.dot(actual,reference)/(np.linalg.norm(actual)*np.linalg.norm(reference))),0,1))
        orientation_errors.append(angle**2)
        if cause != 'completed':break
    result.update(result=cause, completed_control_frames=controls, simulated_seconds=float(data.time),
                  minimum_height_m=min_height, joint_rmse_rad=float(np.sqrt(np.mean(joint_errors))),
                  root_xy_rmse_m=float(np.sqrt(np.mean(xy_errors))), orientation_rmse_rad=float(np.sqrt(np.mean(orientation_errors))),
                  torque_saturation_fraction=saturated/max(1,torque_count),
                  metric_scope='Only simulated prefix through stop; early failure errors are not full-clip errors')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion-dir',type=Path,default=ROOT/'shared/supermimic/expert/resources/motions/q1')
    p.add_argument('--output',type=Path)
    p.add_argument('--initial-lift', type=float, default=.01, help='Default matches runtime reference reset height offset')
    args = p.parse_args()
    if not 0 <= args.initial_lift <= .05:
        p.error("Initial lift must be between 0 and 0.05 m")
    output = args.output or ROOT/'logs'/('motion-pd-screen-'+datetime.now(ZoneInfo('Asia/Macau')).strftime('%Y%m%d-%H%M%S'))/'screen.json'
    if output.exists():raise FileExistsError(output)
    files = sorted(args.motion_dir.glob('*.csv'))
    if not files:raise FileNotFoundError(args.motion_dir)
    torch.set_num_threads(2)
    report = dict(method='bounded PD reference diagnostic, native MuJoCo CPU', fps=50,
                  source_root=str(ROOT), mujoco=mujoco.__version__, initial_lift_m=args.initial_lift,
                  control_contract='joint_target_and_torque_limits_v1',
                  runtime_sha256=hashlib.sha256((ROOT/'shared/supermimic/expert/runtime.py').read_bytes()).hexdigest(), motions=[],
                  limitations=['Not policy training or soccer evaluation', 'No root forcing after initialization',
                               'Assumes archive 50 Hz and runtime body-linear/angular velocity conventions',
                               'PD failures require review, not proof a reference cannot be learned'])
    output.parent.mkdir(parents=True,exist_ok=True)
    for path in files:
        row = screen(path, args.initial_lift);report['motions'].append(row)
        print(json.dumps(row),flush=True)
        output.write_text(json.dumps(report,indent=2)+'\n')
    print('Report:',output,flush=True)


if __name__ == '__main__':main()
