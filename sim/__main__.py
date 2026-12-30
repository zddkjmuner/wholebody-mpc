"""Run from the project root with python -m sim --task all."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .model import build, robot_model
from .mpc import TrackingMPC
from .run import save, simulate, summarize
from .tasks import TASKS, Task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument(
        "--video",
        action="store_true",
        help="Render an MP4 with FFmpeg after simulation",
    )
    parser.add_argument(
        "--viewer", action="store_true", help="Show the live MuJoCo viewer"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Only render existing trajectory.npz files",
    )
    args = parser.parse_args()
    if args.replay and (not args.video or args.viewer):
        parser.error("--replay requires --video and does not use --viewer")
    if args.viewer and not os.environ.get("DISPLAY"):
        parser.error(
            "The viewer requires a desktop. Use MUJOCO_GL=egl and --video for headless rendering."
        )
    r = robot_model()
    mpc = None if args.replay else TrackingMPC(r)
    success = True
    for name in TASKS if args.task == "all" else (args.task,):
        print(f"\n{name}  |  B2 + Z1", flush=True)
        task = Task(r, name)
        out = args.out / name
        m, d = build(r, task, args.video or args.viewer)
        if args.replay:
            with np.load(out / "trajectory.npz") as f:
                log = dict(f)
        else:
            if args.viewer:
                import mujoco.viewer

                from .render import camera

                with mujoco.viewer.launch_passive(m, d) as viewer:
                    with viewer.lock():
                        camera(viewer.cam, task)
                    log = simulate(r, task, m, d, mpc, viewer)
            else:
                log = simulate(r, task, m, d, mpc)
        metrics = summarize(task, log)
        if not args.replay:
            save(out, log, metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        success &= metrics["passed"]
        if args.video:
            from .render import video

            video(m, d, task, log, out)
    if args.video and args.task == "all":
        from .render import combine

        combine(args.out)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
