import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ISLDataset, collate
from metrics import accuracy_at_margin, selective_table
from models import build_model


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


ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--margins", nargs="*", type=float, default=None)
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

mats = []
for ck, args, model in runs:
    ds = ISLDataset(test_df, vocab, args["lm_dir"], stats=(ck["mean"], ck["std"]), norm=args.get("norm", "none"))
    mats.append(nll_matrix(model, DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate), cands))
M = np.mean(mats, 0)
print(f"test signer(s) {sorted(test_df.signer.unique())}: {len(test_df)} videos, {len(runs)} model(s)")
if a.margins:
    for thr in a.margins:
        cov, acc = accuracy_at_margin(M, ref_ids, thr)
        print(f"margin >= {thr:6.2f} : answers {100 * cov:5.1f}% of clips | accuracy on answered {acc:5.1f}%")
else:
    print("coverage | margin threshold | accuracy on answered clips")
    for c, thr, acc in selective_table(M, ref_ids):
        print(f"  {100 * c:5.0f}% | {thr:8.2f}         | {acc:5.1f}%")