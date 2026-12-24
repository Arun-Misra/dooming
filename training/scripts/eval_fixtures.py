"""Run a policy over every .wad in a directory (read-only fixture sweep)."""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ticks", type=int, default=2100)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    os.environ["DOOM_AGENT_WEIGHTS"] = args.weights
    sys.path.insert(0, os.getcwd())
    from doom_env import make_env
    from doom_env.wad import read_wad
    from submission.agent import DoomAgent

    files = sorted(glob.glob(os.path.join(args.dir, "*.wad")))
    print(f"{'fixture':22s} {'map':7s} {'steps':>5s} {'outcome':8s} {'kills':>5s} {'dmg':>6s} {'hp':>5s} {'cells':>5s}")
    for path in files:
        names = [l.name for l in read_wad(path)]
        maps = [n for n in names if n.startswith("MAP")]
        name = maps[0] if maps else "MAP01"
        env = make_env(path, name, episode_ticks=args.ticks, render_buffers=False)
        obs, _ = env.reset(seed=0)
        agent = DoomAgent(env.observation_space, env.action_space, "cuda")
        steps = 0
        cells = set()
        try:
            while True:
                priv = env.privileged_state()
                cells.add((int(priv["x"]) // 96, int(priv["y"]) // 96))
                a = agent.act(obs, stochastic=True, temperature=args.temperature)
                obs, _, term, trunc, _ = env.step(a)
                steps += 1
                if term or trunc:
                    break
            fin = env.privileged_state()
            outcome = "exit" if fin.get("exit_reached") else ("died" if fin.get("dead") else "tick")
            print(f"{os.path.basename(path):22s} {name:7s} {steps:5d} {outcome:8s} "
                  f"{fin.get('kills', 0):5d} {fin.get('damage_taken', 0):6.0f} "
                  f"{fin.get('health', 0):5.0f} {len(cells):5d}")
        finally:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
