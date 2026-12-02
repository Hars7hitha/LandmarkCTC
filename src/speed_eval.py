import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ISLDataset, collate
from models import build_model
from features import load_raw, trim

def load_run(run):
    ck = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    m = build_model(a["model"], len(ck["vocab"]), a["d"], a["layers"], a["heads"], a["ff"], a["dropout"])
    m.load_state_dict(ck["model"])
    m.eval()
    return ck, a, m


@torch.no_grad()
def nll_matrix(model, loader, cands):
    rows = []
    for x, xl, y, yl in loader:
        logp, ol = model(x, xl)
        lp, B = logp.transpose(0, 1), len(xl)
        cols = []
        for c in cands:
            tgt = torch.tensor(c * B, dtype=torch.long)
            tl = torch.full((B,), len(c), dtype=torch.long)
            nll = nn.functional.ctc_loss(lp, tgt, ol, tl, blank=0, reduction="none", zero_infinity=False)
            cols.append(torch.nan_to_num(nll, nan=1e9, posinf=1e9))
        rows.append(torch.stack(cols, 1))
    return torch.cat(rows).numpy()


def topk(M, ref_ids, ks=(1, 3)):
    order = np.argsort(M, 1)
    return [100.0 * np.mean([ref_ids[i] in order[i, :k] for i in range(len(ref_ids))]) for k in ks]


ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--speeds", nargs="+", type=float, default=[0.8, 1.0, 1.25, 1.5])
ap.add_argument("--auto", action="store_true", help="speed = test-signer median length / train median length")
a = ap.parse_args()

runs = [load_run(r) for r in a.runs]
ck0, args0, _ = runs[0]
vocab = ck0["vocab"]
df = pd.read_csv(args0["splits"])
if args0.get("test_signer"):
    df["split"] = "train"
    df.loc[df.signer == args0["test_signer"], "split"] = "test"
    df.loc[df.signer == args0["val_signer"], "split"] = "val"
    known = df.text.map(lambda t: all(w in vocab for w in t.split()))
    df = df[(df.split == "train") | known]
cands = [list(c) for c in sorted({tuple(vocab[w] for w in t.split()) for t in df[df.split == "train"].text})]
cand_idx = {tuple(c): i for i, c in enumerate(cands)}
test_df = df[df.split == "test"]
ref_ids = [cand_idx.get(tuple(vocab[w] for w in t.split()), -1) for t in test_df.text]
print(f"test signer(s) {sorted(test_df.signer.unique())}: {len(test_df)} videos, {len(cands)} candidate sentences")
def med_len(d):
    return float(np.median([len(trim(load_raw(Path(args0["lm_dir"]) / f))["hands"]) for f in d["npz"]]))


if a.auto:
    fac = med_len(test_df) / med_len(df[df.split == "train"])
    a.speeds = [round(fac, 3)]
    print(f"auto tempo factor = {fac:.2f}")
per_speed = {}
for sp in a.speeds:
    mats = []
    for ck, args, model in runs:
        ds = ISLDataset(test_df, vocab, args["lm_dir"], stats=(ck["mean"], ck["std"]),
                        norm=args.get("norm", "none"), speed=sp)
        mats.append(nll_matrix(model, DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate), cands))
    per_speed[sp] = np.mean(mats, 0)
    t1, t3 = topk(per_speed[sp], ref_ids)
    print(f"speed {sp:4.2f}x : top-1 {t1:5.1f} | top-3 {t3:5.1f}")

best = np.min(np.stack(list(per_speed.values())), 0)
t1, t3 = topk(best, ref_ids)
print(f"best-of-speeds  : top-1 {t1:5.1f} | top-3 {t3:5.1f}   (min NLL over {a.speeds})")