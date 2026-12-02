import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ISLDataset, collate
from metrics import corpus_wer, sentence_acc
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
    """(N videos, C candidate sentences) CTC negative log-likelihoods."""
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


def score(nll, refs, cands, inv):
    hyps = [[inv[i] for i in cands[j]] for j in nll.argmin(1)]
    return corpus_wer(refs, hyps), sentence_acc(refs, hyps)


ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
a = ap.parse_args()

first_ck, first_args, _ = load_run(a.runs[0])
vocab = first_ck["vocab"]
inv = {i: w for w, i in vocab.items()}
df = pd.read_csv(first_args["splits"])
if first_args.get("test_signer"):
    df["split"] = "train"
    df.loc[df.signer == first_args["test_signer"], "split"] = "test"
    df.loc[df.signer == first_args["val_signer"], "split"] = "val"
    known = df.text.map(lambda t: all(w in vocab for w in t.split()))
    df = df[(df.split == "train") | known]
cands = [list(c) for c in sorted({tuple(vocab[w] for w in t.split()) for t in df[df.split == "train"].text})]
refs = {s: [t.split() for t in df[df.split == s].text] for s in ("val", "test")}

mats = {"val": [], "test": []}
for run in a.runs:
    ck, args, model = load_run(run)
    stats, norm = (ck["mean"], ck["std"]), args.get("norm", "none")
    line = f"{run:28s}"
    for s in ("val", "test"):
        ds = ISLDataset(df[df.split == s], vocab, args["lm_dir"], stats=stats, norm=norm)
        M = nll_matrix(model, DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate), cands)
        mats[s].append(M)
        w, sa = score(M, refs[s], cands, inv)
        line += f" | {s} WER {w:5.2f} SA {sa:5.1f}"
    print(line)
from scipy.special import logsumexp

Lc = np.array([len(c) for c in cands], dtype=np.float64)


def fuse(Ms, variant):
    if variant == "logpost":        # per-model log-posterior over the 99 sentences, then average
        return np.mean([M + logsumexp(-M, axis=1, keepdims=True) for M in Ms], 0)
    if variant == "mean_len":       # mean NLL divided by sentence length (in words)
        return np.mean(Ms, 0) / Lc[None, :]
    return np.mean(Ms, 0)           # "mean": plain mean NLL


cand_idx = {tuple(c): i for i, c in enumerate(cands)}
print()
for variant in ("mean", "logpost", "mean_len"):
    for s in ("val", "test"):
        M = fuse(mats[s], variant)
        ref_ids = [cand_idx.get(tuple(vocab[w] for w in r), -1) for r in refs[s]]
        order = np.argsort(M, 1)
        acc = {k: 100.0 * np.mean([ref_ids[i] in order[i, :k] for i in range(len(ref_ids))]) for k in (1, 3, 5)}
        print(f"{variant:9s} {s:4s} top-1 {acc[1]:5.1f} | top-3 {acc[3]:5.1f} | top-5 {acc[5]:5.1f}")