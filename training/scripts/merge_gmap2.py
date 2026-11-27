"""Merge gmap2 collection shards into per-tier and combined datasets."""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def load_tier(tier: str, prefix: str = "gmap2"):
    Xs, Gs, ys = [], [], []
    for f in sorted(glob.glob(f"training/data/{prefix}_{tier}_*.npz")):
        if os.path.getsize(f) < 1024:
            print(f"skip empty shard {f}", flush=True)
            continue
        d = np.load(f)
        if d["y"].size:
            Xs.append(d["X"].reshape(int(d["X"].size // d["X"].shape[-1]), d["X"].shape[-1]))
            Gs.append(d["G"])
            ys.append(d["y"].reshape(-1))
    if not Xs:
        return None
    return np.concatenate(Xs), np.concatenate(Gs), np.concatenate(ys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="combat,exploration,progression,gauntlet")
    ap.add_argument("--out", default="gmap2_all")
    ap.add_argument("--boost", default="", help="e.g. exploration=2 repeats a tier")
    ap.add_argument("--prefix", default="gmap2")
    args = ap.parse_args()

    boost = {}
    for item in [x for x in args.boost.split(",") if x]:
        name, mult = item.split("=")
        boost[name] = int(mult)

    parts = []
    for tier in args.tiers.split(","):
        got = load_tier(tier, args.prefix)
        if got is None:
            print(f"{tier}: NO DATA", flush=True)
            continue
        X, G, y = got
        np.savez_compressed(f"training/data/gmap2_{tier}.npz", X=X, G=G, y=y)
        mult = boost.get(tier, 1)
        print(f"{tier}: samples={len(y)} G={G.shape} x{mult}", flush=True)
        for _ in range(mult):
            parts.append((X, G, y))

    if not parts:
        print("nothing to merge", flush=True)
        return 1

    X = np.concatenate([p[0] for p in parts])
    G = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    path = f"training/data/{args.out}.npz"
    np.savez_compressed(path, X=X, G=G, y=y)
    print(f"{args.out}: samples={len(y)} G={G.shape} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
