"""Merge per-tier RGB BC shards into one all-tier set."""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def load_tier(tier: str, prefix: str):
    Xs, Rs, ys = [], [], []
    for f in sorted(glob.glob(f"training/data/{prefix}_{tier}_*.npz")):
        if os.path.getsize(f) < 1024:
            continue
        d = np.load(f)
        if d["y"].size:
            Xs.append(d["X"].reshape(len(d["y"]), -1))
            Rs.append(d["R"])
            ys.append(d["y"].reshape(-1))
    if not Xs:
        return None
    return np.concatenate(Xs), np.concatenate(Rs), np.concatenate(ys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="rgb3")
    ap.add_argument("--tiers", default="combat,exploration,progression,gauntlet")
    ap.add_argument("--boost", default="", help="tier=mult, e.g. gauntlet=2")
    ap.add_argument("--out", default="rgb3_all")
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
        X, R, y = got
        mult = boost.get(tier, 1)
        print(f"{tier}: {len(y)} samples x{mult}", flush=True)
        for _ in range(mult):
            parts.append((X, R, y))

    X = np.concatenate([p[0] for p in parts])
    R = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    path = f"training/data/{args.out}.npz"
    np.savez_compressed(path, X=X, R=R, y=y)
    print(f"{args.out}: {len(y)} samples -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
