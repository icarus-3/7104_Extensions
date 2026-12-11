"""Whole-ball, first-event football termination around the unchanged course player.

A legal goal is latched at crossing, including when it subsequently rebounds.
One additional second checks robot stability; ball residence is not required.
This is an explicit single-attacker rules variant, separate from course scoring.
"""
from .approach_recovery import RecoveryStudentPlayer
from .rules import Field, Referee


class FootballTermination:
    goal_stability_seconds = 1.

    def reset_robot(self):
        super().reset_robot()
        field = Field(ball_radius=float(self.model.geom('soccer_ball').size[0]))
        self.football_referee = Referee(self.model, self.data, field)
        self.football_referee.reset(self.data.qpos[self.ball_addr:self.ball_addr+3])

    def step(self, auto_reset=True, on_episode_end=None, on_control=None, on_physics=None):
        def observe():
            if on_physics is not None:
                on_physics()
            self.football_referee.update(self.data, self.data.qpos[self.ball_addr:self.ball_addr+3])
        return super().step(auto_reset=auto_reset, on_episode_end=on_episode_end,
                            on_control=on_control, on_physics=observe)

    def _q1_episode_end(self):
        native = super()._q1_episode_end()
        if native == 'fall':
            return 'fall'
        referee = self.football_referee
        limit = self.cfg['rewards']['episode_length_s']
        if referee.event == 'goal' and referee.event_time <= limit+1e-9:
            # The football result is already fixed. Subsequent ball motion,
            # including rebound or another boundary, cannot revoke this goal.
            if self.data.time-referee.event_time >= self.goal_stability_seconds-1e-9:
                return 'goal'
            return None
        if referee.event is not None and referee.event != 'goal':
            return 'out'
        if self.data.time > limit:
            return 'timeout'
        # Native centre-only goal/out tests are intentionally ignored here.
        return None


class FootballStudentPlayer(FootballTermination, RecoveryStudentPlayer):
    def __init__(self, checkpoint, seed=42, reset_mode='reference', recovery=True):
        super().__init__(checkpoint, seed, reset_mode)
        if not recovery:
            self.policy = self.policy.student


def main():
    import argparse
    from pathlib import Path
    import torch
    from expert.play import run
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--seed', type=int, default=100345)
    cli.add_argument('--steps', type=int)
    cli.add_argument('--headless', action='store_true')
    cli.add_argument('--out-video', type=Path)
    cli.add_argument('--native-course-rules', action='store_true', help='Reproduce the v5 native-course scoring instead')
    args = cli.parse_args()
    if args.steps is not None and args.steps <= 0:
        cli.error('--steps must be positive')
    torch.set_num_threads(1)
    player = (RecoveryStudentPlayer(args.checkpoint, args.seed) if args.native_course_rules
              else FootballStudentPlayer(args.checkpoint, args.seed))
    print('Scoring: '+('native course' if args.native_course_rules else 'whole-ball first event; goal latch plus1s stability check'), flush=True)
    run(sim=player, headless=args.headless, steps=args.steps, out_video=args.out_video)


if __name__ == '__main__':
    main()
