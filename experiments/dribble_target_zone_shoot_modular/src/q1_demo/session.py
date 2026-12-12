"""Native MuJoCo rollouts with the original causal expert policy and success rules."""

from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import uuid

import mujoco
import numpy as np
import torch

from .config import COMMIT, SCENARIOS, VENDOR
from .monitor import TaskMonitor, summarize
from .engine import advance_episode

sys.path.insert(0, str(VENDOR))
from expert.control import BoundedSoccerPlayer
from expert.collect import EpisodeBuilder
from expert.runtime import draw_camera_frustum


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def apply_scenario(player, name):
    if name == "seeded":
        return
    scenario = SCENARIOS[name]
    # Only reset state is changed. Subsequent motion comes entirely from the policy
    # and physical contacts; no ball velocity or position is written during play.
    mujoco.mj_resetData(player.model, player.data)
    player.data.qpos[player.root_addr:player.root_addr + 7] = [
        *scenario.robot_xy, player.cfg["init_state"]["pos"][2],
        math.cos(scenario.yaw / 2), 0.0, 0.0, math.sin(scenario.yaw / 2),
    ]
    player.data.qpos[player.pos_addrs] = player.default_pos
    player.data.qpos[player.ball_addr:player.ball_addr + 7] = [*scenario.ball_xy, 0.11, 1.0, 0.0, 0.0, 0.0]
    player.data.qvel[:] = 0.0
    player.data.ctrl[:] = 0.0
    player.actions[:] = 0.0
    player.targets[:] = player.default_pos
    player.history[:] = 0.0
    player.ball_history[:] = 0.0
    player.physics_steps = player.control_steps = player.total_steps = player.goal_hold_steps = 0
    player.spawn_kind = -1
    mujoco.mj_forward(player.model, player.data)


def run(args):
    torch.set_num_threads(args.threads)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint_training = torch.load(checkpoint, map_location='cpu', weights_only=True).get('training')
    if checkpoint_training and checkpoint_training.get('policy_input_mode')=='local_waypoint_dribbler':
        raise ValueError('This is a command-conditioned dribbling skill; evaluate via python -m q1_task.run --controller hybrid --checkpoint PATH')
    if checkpoint_training and checkpoint_training.get('policy_input_mode')=='rolling_ball_shooter':
        raise ValueError('This is a rolling-ball shooting skill; evaluate via q1_task.rolling_shot or q1_task.run --controller hybrid --shooting-checkpoint PATH')
    if checkpoint_training and checkpoint_training.get('policy_input_mode')=='visual_search_skill':
        raise ValueError('This is a search skill; evaluate via q1_task.visual_search or q1_task.run --searching-checkpoint PATH --navigation-mode recover')
    root = Path(args.output).expanduser().resolve()
    folder = root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    jobs = ([(args.scenario, args.seed + n) for n in range(args.episodes)]
            if args.command == "demo" else
            [(name, args.seed + n) for name in args.scenarios for n in range(args.trials)])
    gui = args.command == "demo" and not args.headless
    stopped = [False]
    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: stopped.__setitem__(0, True))
    results = []
    manifest = {
        "policy": "PPO fine-tuned expert" if checkpoint_training else "upstream pretrained expert; no fine-tuning performed",
        "checkpoint_training": checkpoint_training,
        "startup_control": dict(hold_seconds=getattr(args,'startup_hold',0.),ramp_seconds=getattr(args,'startup_ramp',0.),scope=getattr(args,'startup_scope','all')),
        "local_implementation_sha256": {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                         for name in ('session.py','engine.py','startup.py')},
        "upstream_commit": COMMIT, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
        "python": sys.version, "torch": torch.__version__, "mujoco": mujoco.__version__,
        "numpy": np.__version__, "inference_device": "cpu", "config": vars(args),
        "planned_episodes": len(jobs), "status": "running",
        "success_rule": "goal + real foot contact + >=0.1m goalward movement after contact + >=1s survival",
    }
    write_json(folder / "run.json", manifest)
    print("Run output:", folder, flush=True)
    if gui:
        print("Close viewer or press Ctrl+C to stop; stage labels appear in this console.")
    try:
        for number, (scenario, seed) in enumerate(jobs, 1):
            if stopped[0]:
                break
            torch.manual_seed(seed)
            player = BoundedSoccerPlayer(str(checkpoint), seed=seed,
                                         reset_mode="reference" if scenario == "seeded" else "default",
                                         training_spawns=scenario == "seeded")
            apply_scenario(player, scenario)
            hold,ramp=getattr(args,'startup_hold',0.),getattr(args,'startup_ramp',0.)
            startup_enabled=(hold or ramp) and (getattr(args,'startup_scope','all')=='all' or scenario!='seeded')
            if startup_enabled:
                from .startup import StartupBlend
                player.policy=StartupBlend(player.policy,hold,ramp,player.model.opt.timestep*player.decimation)
            builder = EpisodeBuilder(player)
            monitor = TaskMonitor()
            cap = max(1, math.ceil(args.seconds / (player.model.opt.timestep * player.decimation)))
            print(f"Episode {number}/{len(jobs)} | {scenario} | seed={seed}", flush=True)
            if gui:
                from expert.play import managed_viewer
                context = managed_viewer(player.model, player.data)
            else:
                context = nullcontext(None)
            with context as viewer:
                if viewer is not None:
                    with viewer.lock():
                        viewer.cam.lookat[:] = [1.0, 0.0, 0.6]
                        viewer.cam.distance = 13.0
                        viewer.cam.azimuth = 90.0
                        viewer.cam.elevation = -32.0
                arrays, meta = advance_episode(player, builder, monitor, cap, viewer=viewer,
                                               stop_requested=lambda: stopped[0], draw_frustum=draw_camera_frustum)
                if viewer is not None and not viewer.is_running():
                    stopped[0] = True
            meta.update(episode=number, scenario=scenario, seed=seed)
            identifier = f"episode-{number:03d}-{scenario}-{seed}"
            write_json(folder / f"{identifier}.json", meta)
            if args.save_trajectories:
                np.savez_compressed(folder / f"{identifier}.npz", **arrays)
            # Plot-ready physical trajectories; used for reporting, never policy input.
            trajectory = np.column_stack((arrays["time"], arrays["qpos"][:, player.root_addr:player.root_addr + 3],
                                          arrays["qpos"][:, player.ball_addr:player.ball_addr + 3]))
            np.savetxt(folder / f"{identifier}.csv", trajectory, delimiter=",", comments="",
                       header="time_s,robot_x,robot_y,robot_z,ball_x,ball_y,ball_z")
            results.append(meta)
            summary = summarize(results)
            summary.update(planned_episodes=len(jobs), completed_all=len(results) == len(jobs))
            write_json(folder / "summary.json", summary)
            print(f"  RESULT: {meta['termination']} | foot_contact={meta['contact']} | "
                  f"verified_goal={meta['verified_success']}", flush=True)
        manifest["status"] = "interrupted" if stopped[0] else "completed"
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        summary = summarize(results)
        summary.update(planned_episodes=len(jobs), completed_all=len(results) == len(jobs))
        write_json(folder / "summary.json", summary)
        write_json(folder / "run.json", manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved:", folder)
    if stopped[0]:
        return 130
    if getattr(args, "require_success", False) and (
        not summary["completed_all"] or summary["verified_success_rate"] < 1.0
    ):
        return 2
    return 0
