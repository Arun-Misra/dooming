"""Concatenate two gmap datasets (BC + DAgger) into one."""

from __future__ import annotations

import argparse

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="comma separated npz paths")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    Xs, Gs, ys = [], [], []
    for path in args.inputs.split(","):
        d = np.load(path)
        Xs.append(d["X"].reshape(len(d["y"]), -1))
        Gs.append(d["G"])
        ys.append(d["y"])
        print(f"{path}: {len(d['y'])} samples, X width {d['X'].shape[-1]}", flush=True)
    widths = {x.shape[1] for x in Xs}
    if len(widths) != 1:
        raise SystemExit(f"feature width mismatch: {widths}")

    X = np.concatenate(Xs)
    G = np.concatenate(Gs)
    y = np.concatenate(ys)
    np.savez_compressed(f"training/data/{args.out}.npz", X=X, G=G, y=y)
    print(f"{args.out}: total {len(y)} samples, X {X.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
