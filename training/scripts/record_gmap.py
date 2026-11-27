"""Record gameplay with the agent's persistent map beside it (inspection only).

Left panel: the real 120x160 render. Right panel: the occupancy map the policy is
actually holding in its recurrent state, rebuilt each step from its own rays and
odometry.

Map colours: blue = where it has been, grey = walls, yellow = door,
red = locked door, magenta = enemy, green = item/key, white = agent.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


TRAIL = (40, 140, 255)
WALL = (230, 230, 230)
DOOR = (235, 195, 0)
LOCKED = (235, 45, 45)
ENEMY = (235, 0, 235)
ITEM = (0, 215, 0)
SELF = (255, 255, 255)


def map_panel(gmap: np.ndarray, pose: np.ndarray, size: int = 360) -> np.ndarray:
    g = gmap  # (6, 96, 96)
    img = np.zeros((g.shape[1], g.shape[2], 3), np.uint8) + 8
    for ch, colour in ((0, TRAIL), (1, WALL), (2, DOOR), (3, LOCKED), (4, ENEMY), (5, ITEM)):
        img[g[ch] > 0.5] = colour
    # faint grid every 8 cells (768 map units) to show scale
    img[::8, :, :] = (img[::8, :, :] // 2 + 4)
    img[:, ::8, :] = (img[:, ::8, :] // 2 + 4)
    n = g.shape[1]
    x, y = float(pose[0]), float(pose[1])
    cx = int(round(n / 2.0 + x / 96.0))
    cy = int(round(n / 2.0 + y / 96.0))
    if 0 <= cx < n and 0 <= cy < n:
        img[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = SELF
    # zoom to a 48-cell window around the agent: the map is mostly empty, so a
    # full-map view renders as a few pixels
    view = 48
    half_v = view // 2
    x0 = min(max(0, cx - half_v), n - view)
    y0 = min(max(0, cy - half_v), n - view)
    img = img[y0:y0 + view, x0:x0 + view]
    t = torch.as_tensor(img).permute(2, 0, 1).unsqueeze(0).float()
    t = F.max_pool2d(t, 3, stride=1, padding=1)
    t = F.interpolate(t, size=(size, size), mode="nearest")
    return t[0].permute(1, 2, 0).byte().numpy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default="training/reports/gmap_preview.mp4")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    from doom_env import make_env

    env = make_env(args.map, "MAP01", episode_ticks=args.ticks, render_buffers=True)
    obs, _ = env.reset(seed=0)

    import os

    os.environ["DOOM_AGENT_WEIGHTS"] = args.weights
    from submission.agent import DoomAgent

    agent = DoomAgent(env.observation_space, env.action_space, "cuda")

    w, h = 480 + 360, 360
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(args.fps), "-i", "-"]
    if out.suffix.lower() == ".gif":
        cmd += ["-loop", "0", str(out)]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "ultrafast", "-threads", "1", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    steps = 0
    outcome = "tick"
    try:
        while True:
            frame = np.asarray(obs["rgb"], dtype=np.uint8)
            game = torch.as_tensor(frame).permute(2, 0, 1).unsqueeze(0).float()
            game = F.interpolate(game, size=(h, 480), mode="nearest")
            game = game[0].permute(1, 2, 0).byte().numpy()

            state = agent._state
            if state is not None and state.gmap is not None:
                gm = state.gmap[0].cpu().numpy()
                pose = state.pose[0].cpu().numpy()
                panel = map_panel(gm, pose)
            else:
                panel = np.zeros((h, 360, 3), np.uint8)
            proc.stdin.write(np.concatenate([game, panel], axis=1).tobytes())

            buttons = agent.act(obs, stochastic=True, temperature=args.temperature)
            obs, _, term, trunc, _ = env.step(buttons)
            steps += 1
            if term or trunc:
                break
        final = env.privileged_state()
        outcome = "exit" if final.get("exit_reached") else ("died" if final.get("dead") else "tick")
        print(f"cells_visited={len(np.unique(np.argwhere(agent._state.gmap[0][0].cpu().numpy()), axis=0))}")
    finally:
        env.close()
        proc.stdin.close()
        proc.wait()
    print(f"{out} steps={steps} outcome={outcome} bytes={out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
