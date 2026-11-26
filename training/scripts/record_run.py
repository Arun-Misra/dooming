"""Record a short gameplay clip with ffmpeg (training/inspection only)."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from training.scripts.expert_bc import _load_layout, expert_action
from training.doomrl.models import macro_to_buttons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--mode", choices=("expert", "policy"), default="expert")
    parser.add_argument("--out", default="training/reports/clip.gif")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    from doom_env import make_env

    env = make_env(args.map, "MAP01", episode_ticks=args.ticks, render_buffers=True)
    obs, _ = env.reset(seed=0)
    layout = _load_layout(args.map) if args.mode == "expert" else None
    agent = None
    if args.mode == "policy":
        import os

        if args.weights:
            os.environ["DOOM_AGENT_WEIGHTS"] = args.weights
        from submission.agent import DoomAgent

        agent = DoomAgent(env.observation_space, env.action_space, "cuda")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x120", "-r", str(args.fps),
        "-i", "-", "-vf", "scale=480:360:flags=neighbor",
    ]
    if out.suffix.lower() == ".gif":
        ffmpeg += ["-loop", "0", str(out)]
    else:
        ffmpeg += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)]
    proc = subprocess.Popen(ffmpeg, stdin=subprocess.PIPE)

    steps = 0
    outcome = "tick"
    try:
        while True:
            frame = np.asarray(obs["rgb"], dtype=np.uint8)
            if frame.shape != (120, 160, 3):
                raise RuntimeError(f"unexpected rgb shape {frame.shape}")
            proc.stdin.write(frame.tobytes())
            if args.mode == "expert":
                action = expert_action(layout, env.privileged_state(), obs)
                buttons = macro_to_buttons(action)
            else:
                buttons = agent.act(obs, stochastic=True, temperature=args.temperature)
            obs, _, term, trunc, _ = env.step(buttons)
            steps += 1
            if term or trunc:
                break
        final = env.privileged_state()
        outcome = "exit" if final.get("exit_reached") else (
            "died" if final.get("dead") else "tick"
        )
    finally:
        env.close()
        proc.stdin.close()
        proc.wait()
    print(f"{out} steps={steps} outcome={outcome} bytes={out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
