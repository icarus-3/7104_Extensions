"""Control-boundary orchestration, independent of the physics backend for testing."""
import time


def advance_episode(player, builder, monitor, cap, *, viewer=None,
                    stop_requested=lambda: False, draw_frustum=None):
    """Call the task terminal check once per boundary, including manual cutoff."""
    last_stage = None
    last_render = -float("inf")
    wall_start = time.perf_counter()
    sim_start = float(player.data.time)
    cause = None
    error = None

    def on_control(obs, history, raw):
        builder.on_control(obs, history, raw)
        monitor.observe(obs, float(player.data.time))

    def on_physics():
        builder.on_physics()
        if builder.first_touch_time is not None:
            monitor.touch(builder.first_touch_time)

    try:
        while True:
            cause = player.step(auto_reset=False, on_control=on_control, on_physics=on_physics)
            if cause:
                break
            if monitor.stage != last_stage:
                print(f"  {player.data.time:6.2f}s  {monitor.stage}", flush=True)
                last_stage = monitor.stage
            closed = viewer is not None and not viewer.is_running()
            if builder.pending is None and (stop_requested() or closed or builder.steps >= cap):
                cause = player._q1_episode_end() or ("interrupted" if stop_requested() or closed else "collector_limit")
                break
            if viewer is not None and not closed and float(player.data.time) - last_render >= 1 / 60:
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if draw_frustum is not None:
                        draw_frustum(viewer.user_scn, player.model, player.data, player.cfg, 2.5)
                viewer.sync()
                last_render = float(player.data.time)
                delay = (float(player.data.time) - sim_start) - (time.perf_counter() - wall_start)
                if delay > 0:
                    time.sleep(min(delay, 0.05))
    except FloatingPointError as exc:
        cause, error = "invalid", str(exc)
    arrays, meta = builder.finish(cause)
    if error:
        meta["error"] = error
    monitor.finish(meta, meta["duration_s"])
    meta.update(detected_ball=monitor.detected, first_detection_s=monitor.first_detection_s,
                stages=monitor.transitions, phase_labels_are_passive=True)
    return arrays, meta
