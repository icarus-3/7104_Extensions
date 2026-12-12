"""Run from any directory; all project paths are resolved relative to this file."""

import argparse
import sys

from q1_demo.config import CHECKPOINT, ROOT, SCENARIO_NAMES


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def positive_seconds(value):
    import math
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return value


def nonnegative_seconds(value):
    import math
    value=float(value)
    if not math.isfinite(value) or value<0:
        raise argparse.ArgumentTypeError('must be finite and nonnegative')
    return value


def parser():
    cli = argparse.ArgumentParser(description="Q1 find-ball and shoot: pretrained expert baseline")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check dependencies, assets and checkpoint; no training")
    for name in ("demo", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--checkpoint", type=str, default=str(CHECKPOINT))
        command.add_argument("--seed", type=int, default=100021)
        command.add_argument("--seconds", type=positive_seconds, default=30.0)
        command.add_argument("--threads", type=positive_int, default=2)
        command.add_argument("--output", type=str, default=str(ROOT / "runs"))
        command.add_argument("--save-trajectories", action="store_true")
        command.add_argument('--startup-hold',type=nonnegative_seconds,default=0.,help='Neutral joint targets at episode start, seconds')
        command.add_argument('--startup-ramp',type=nonnegative_seconds,default=0.,help='Linear transition to policy joint actions, seconds')
        command.add_argument('--startup-scope',choices=['static','all'],default='static',help='Apply startup blend to static resets only, or every scenario')
        if name == "demo":
            command.add_argument("--scenario", choices=SCENARIO_NAMES, default="front")
            command.add_argument("--episodes", type=positive_int, default=1)
            command.add_argument("--headless", action="store_true")
        else:
            command.add_argument("--scenarios", nargs="+", choices=SCENARIO_NAMES, default=list(SCENARIO_NAMES))
            command.add_argument("--trials", type=positive_int, default=2)
            command.add_argument("--require-success", action="store_true",
                                 help="Exit 2 unless every requested episode is a verified success")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "doctor":
        from q1_demo.preflight import doctor
        return doctor()
    from q1_demo.preflight import problems
    errors = problems(args.checkpoint)
    if errors:
        for error in errors:
            print("NOT READY:", error, file=sys.stderr)
        print("Run 01_setup.cmd (or python tools/prepare_assets.py --help).", file=sys.stderr)
        return 1
    from q1_demo.session import run
    try:
        return run(args)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"RUN FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
