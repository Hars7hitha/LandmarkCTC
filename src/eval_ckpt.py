import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ISLDataset, collate
from models import build_model
from train import evaluate, rescore

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="e.g. runs/tf_rescore")
a = ap.parse_args()

ck = torch.load(Path(a.run) / "best.pt", map_location="cpu", weights_only=False)
args, vocab = ck["args"], ck["vocab"]
inv = {i: w for w, i in vocab.items()}

df = pd.read_csv(args["splits"])
if args.get("test_signer"):
    df["split"] = "train"
    df.loc[df.signer == args["test_signer"], "split"] = "test"
    df.loc[df.signer == args["val_signer"], "split"] = "val"
    known = df.text.map(lambda t: all(w in vocab for w in t.split()))
    df = df[(df.split == "train") | known]

stats, norm = (ck["mean"], ck["std"]), args.get("norm", "none")
va = ISLDataset(df[df.split == "val"], vocab, args["lm_dir"], stats=stats, norm=norm)
te = ISLDataset(df[df.split == "test"], vocab, args["lm_dir"], stats=stats, norm=norm)
vl = DataLoader(va, batch_size=32, shuffle=False, collate_fn=collate)
tel = DataLoader(te, batch_size=32, shuffle=False, collate_fn=collate)

model = build_model(args["model"], len(vocab), args["d"], args["layers"], args["heads"], args["ff"], args["dropout"])
model.load_state_dict(ck["model"])
ctc = nn.CTCLoss(blank=0, zero_infinity=True)

_, vw, vs, _, _ = evaluate(model, vl, inv, "cpu", ctc, 0.0)
_, tw, ts, _, _ = evaluate(model, tel, inv, "cpu", ctc, 0.0)
print(f"\n1) RAW CTC           : val WER {vw:.2f} SA {vs:.1f} || test WER {tw:.2f} SA {ts:.1f}")

pens = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
val_w = {p: evaluate(model, vl, inv, "cpu", ctc, p)[1] for p in pens}
bp = min(val_w, key=val_w.get)
_, tw2, ts2, _, _ = evaluate(model, tel, inv, "cpu", ctc, bp)
print(f"2) + BLANK PENALTY {bp}: val WER {val_w[bp]:.2f} || test WER {tw2:.2f} SA {ts2:.1f}   (chosen on val)")

cands = [list(c) for c in sorted({tuple(vocab[w] for w in t.split()) for t in df[df.split == "train"].text})]
vw3, vs3 = rescore(model, vl, cands, inv, "cpu")
tw3, ts3 = rescore(model, tel, cands, inv, "cpu")
print(f"3) CLOSED-SET ({len(cands)} sentences): val WER {vw3:.2f} SA {vs3:.1f} || test WER {tw3:.2f} SA {ts3:.1f}")