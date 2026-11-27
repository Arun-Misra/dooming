import glob
import numpy as np

parts = []
for tier in ("combat", "exploration", "progression", "gauntlet"):
    Xs, Gs, ys = [], [], []
    files = sorted(glob.glob(f"training/data/gmap2_{tier}_*.npz"))
    for f in files:
        d = np.load(f)
        if d["y"].size:
            Xs.append(d["X"].reshape(-1, 256))
            Gs.append(d["G"])
            ys.append(d["y"].reshape(-1))
    if not Xs:
        print(f"{tier}: no data")
        continue
    X = np.concatenate(Xs)
    G = np.concatenate(Gs)
    y = np.concatenate(ys)
    np.savez_compressed(f"training/data/gmap2_{tier}.npz", X=X, G=G, y=y)
    print(f"{tier}: files={len(files)} samples={len(y)} G={G.shape}", flush=True)
    parts.append((X, G, y))

X = np.concatenate([p[0] for p in parts])
G = np.concatenate([p[1] for p in parts])
y = np.concatenate([p[2] for p in parts])
np.savez_compressed("training/data/gmap2_all.npz", X=X, G=G, y=y)
print(f"ALL: samples={len(y)} G={G.shape}", flush=True)
