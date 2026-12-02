import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import fill_gaps, load_raw, trim

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="data/splits.csv")
ap.add_argument("--lm-dir", default="data/landmarks")
a = ap.parse_args()

df = pd.read_csv(a.splits)
rows = []
for _, r in df.iterrows():
    raw = fill_gaps(trim(load_raw(Path(a.lm_dir) / r["npz"])))
    H, P = raw["hands"], raw["hand_present"]
    path = []
    for h in (0, 1):
        w = H[:, h, 0, :2]
        both = (P[1:, h] * P[:-1, h]) > 0
        path.append(float((np.linalg.norm(w[1:] - w[:-1], axis=1) * both).sum()))
    rows.append({"signer": r["signer"], "frames": len(H), "vis0": P[:, 0].mean(), "vis1": P[:, 1].mean(),
                 "p0": path[0], "p1": path[1]})
S = pd.DataFrame(rows)
g = S.groupby("signer").agg(videos=("frames", "size"), med_frames=("frames", "median"),
                            vis0=("vis0", "mean"), vis1=("vis1", "mean"), p0=("p0", "sum"), p1=("p1", "sum"))
g["slot0_share"] = g.p0 / (g.p0 + g.p1 + 1e-9)
print(g.drop(columns=["p0", "p1"]).round(2).to_string())