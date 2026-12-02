import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ISLDataset, collate
from features import N_FEAT
from metrics import corpus_wer, ctc_greedy, sentence_acc
from models import build_model, count_params


def evaluate(model, loader, inv, device, ctc, blank_pen=0.0):
    model.eval()
    tot, n, refs, hyps = 0.0, 0, [], []
    for x, xl, y, yl in loader:
        x, xl, y, yl = x.to(device), xl.to(device), y.to(device), yl.to(device)
        logp, ol = model(x, xl)
        tot += ctc(logp.transpose(0, 1), y, ol, yl).item() * len(xl)
        n += len(xl)
        lp = logp.clone()
        lp[..., 0] -= blank_pen          # blank_pen > 0 makes the model emit more words
        ids, ol_c = lp.argmax(-1).cpu().numpy(), ol.cpu().numpy()
        for b, ref in enumerate(torch.split(y.cpu(), yl.cpu().tolist())):
            refs.append([inv[int(t)] for t in ref])
            hyps.append(ctc_greedy(ids[b], int(ol_c[b]), inv))
    return tot / max(n, 1), corpus_wer(refs, hyps), sentence_acc(refs, hyps), refs, hyps

@torch.no_grad()
def rescore(model, loader, cands, inv, device):
    """Closed-set decoding: pick the known training sentence with the highest CTC likelihood."""
    model.eval()
    refs, hyps = [], []
    for x, xl, y, yl in loader:
        x, xl = x.to(device), xl.to(device)
        logp, ol = model(x, xl)
        lp = logp.transpose(0, 1)
        B = len(xl)
        scores = []
        for c in cands:
            tgt = torch.tensor(c * B, dtype=torch.long, device=device)
            tl = torch.full((B,), len(c), dtype=torch.long, device=device)
            nll = nn.functional.ctc_loss(lp, tgt, ol, tl, blank=0, reduction="none", zero_infinity=False)
            scores.append(torch.nan_to_num(nll, nan=1e9, posinf=1e9))
        best = torch.stack(scores, 1).argmin(1).cpu().tolist()
        for b, ref in enumerate(torch.split(y, yl.tolist())):
            refs.append([inv[int(t)] for t in ref])
            hyps.append([inv[i] for i in cands[best[b]]])
    return corpus_wer(refs, hyps), sentence_acc(refs, hyps)

def cpu_latency(model, n_frames=95, runs=20):
    m = copy.deepcopy(model).cpu().eval()
    x, xl = torch.randn(1, n_frames, N_FEAT), torch.tensor([n_frames])
    ts = []
    with torch.no_grad():
        for i in range(runs + 3):
            t0 = time.perf_counter()
            m(x, xl)
            if i >= 3:
                ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--vocab", default="data/vocab.json")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--model", choices=["transformer", "lstm"], default="transformer")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-signer", default=None)
    ap.add_argument("--val-signer", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--norm", choices=["none", "ctx", "all"], default="none")
    ap.add_argument("--aug", choices=["base", "strong"], default="base")
    ap.add_argument("--mirror", type=float, default=0.0)
    ap.add_argument("--merge-val", action="store_true", help="also train on the val signer (final model)")
    ap.add_argument("--save-last", action="store_true", help="save last epoch instead of best-val")
    ap.add_argument("--merge-test", action="store_true", help="also train on the test signer (deployment model; test numbers are then meaningless)")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(a.splits)
    if a.test_signer:
        assert a.val_signer, "give --val-signer too"
        df["split"] = "train"
        df.loc[df.signer == a.test_signer, "split"] = "test"
        df.loc[df.signer == a.val_signer, "split"] = "val"
        words = sorted({w for t in df[df.split == "train"].text for w in t.split()})
        vocab = {"<blank>": 0, **{w: i for i, w in enumerate(words, 1)}}
        known = df.text.map(lambda t: all(w in vocab for w in t.split()))
        df = df[(df.split == "train") | known]
    else:
        vocab = json.load(open(a.vocab))
    inv = {i: w for w, i in vocab.items()}

    print(f"config: model={a.model} norm={a.norm} aug={a.aug} mirror={a.mirror} d={a.d} layers={a.layers} "
          f"dropout={a.dropout} lr={a.lr} patience={a.patience}")
    train_df = df[df.split == "train"]
    if a.merge_val:
        train_df = pd.concat([train_df, df[df.split == "val"]])
    if a.merge_test:
        train_df = pd.concat([train_df, df[df.split == "test"]])
    tr = ISLDataset(train_df, vocab, a.lm_dir, train=True, seed=a.seed,
                    norm=a.norm, aug=a.aug, mirror=a.mirror)
    stats = tr.compute_stats()
    tr.stats = stats
    va = ISLDataset(df[df.split == "val"], vocab, a.lm_dir, stats=stats, norm=a.norm)
    te = ISLDataset(df[df.split == "test"], vocab, a.lm_dir, stats=stats, norm=a.norm)
    
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
    vl = DataLoader(va, batch_size=32, shuffle=False, collate_fn=collate, num_workers=0)
    tel = DataLoader(te, batch_size=32, shuffle=False, collate_fn=collate, num_workers=0)
    print(f"train {len(tr)} | val {len(va)} | test {len(te)} videos | vocab {len(vocab) - 1} words | device {device}")

    model = build_model(a.model, len(vocab), a.d, a.layers, a.heads, a.ff, a.dropout).to(device)
    print(f"{a.model}: {count_params(model) / 1e6:.2f} M parameters")
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    def lr_lambda(ep):
        if ep < a.warmup:
            return (ep + 1) / a.warmup
        p = (ep - a.warmup) / max(1, a.epochs - a.warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    name = a.name or f"{a.model}_test{a.test_signer or 'default'}"
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    best, bad = 1e9, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, n, t0 = 0.0, 0, time.time()
        for x, xl, y, yl in tl:
            x, xl, y, yl = x.to(device), xl.to(device), y.to(device), yl.to(device)
            logp, ol = model(x, xl)
            loss = ctc(logp.transpose(0, 1), y, ol, yl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(xl)
            n += len(xl)
        sched.step()
        vloss, vwer, vsa, _, _ = evaluate(model, vl, inv, device, ctc)
        flag = ""
        if vwer < best or a.save_last:
            best, bad, flag = vwer, 0, " *"
            torch.save({"model": model.state_dict(), "args": vars(a), "vocab": vocab,
                        "mean": stats[0], "std": stats[1]}, out / "best.pt")
        else:
            bad += 1
        print(f"ep {ep:3d} | train loss {tot / n:6.3f} | val loss {vloss:6.3f} | val WER {vwer:6.2f} | "
              f"val SA {vsa:5.1f} | {time.time() - t0:4.1f}s{flag}")
        if bad >= a.patience:
            print(f"early stop (no val-WER gain for {a.patience} epochs)")
            break

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    _, vwer, vsa, _, _ = evaluate(model, vl, inv, device, ctc)
    _, twer, tsa, refs, hyps = evaluate(model, tel, inv, device, ctc)
    lat = cpu_latency(model)
    print(f"avg words per sentence: ref {np.mean([len(r) for r in refs]):.2f} | hyp {np.mean([len(h) for h in hyps]):.2f}")
        
    pens = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    val_w = {bp_: evaluate(model, vl, inv, device, ctc, bp_)[1] for bp_ in pens}
    bp = min(val_w, key=val_w.get)
    print("val WER by blank penalty:", {k: round(v, 2) for k, v in val_w.items()}, "-> chosen", bp)
    _, twer_b, tsa_b, _, _ = evaluate(model, tel, inv, device, ctc, bp)
    print(f"test WER with blank penalty {bp}: {twer_b:.2f} | SA {tsa_b:.1f}   (raw CTC: {twer:.2f})")

    cands = [list(c) for c in sorted({tuple(vocab[w] for w in t.split()) for t in df[df.split == "train"].text})]
    vw, vs = rescore(model, vl, cands, inv, device)
    tw, ts = rescore(model, tel, cands, inv, device)
    print(f"closed-set rescoring ({len(cands)} known sentences): val WER {vw:.2f} | SA {vs:.1f}  "
          f"|| test WER {tw:.2f} | SA {ts:.1f}")

    print("\n=== FINAL (best val epoch) ===")
    print(f"val  WER {vwer:.2f} | SA {vsa:.1f}")
    print(f"test WER {twer:.2f} | SA {tsa:.1f}   <- report this (test signer(s): "
          f"{sorted(df[df.split == 'test'].signer.unique())})")
    print(f"params {count_params(model) / 1e6:.2f} M | CPU latency {lat:.1f} ms per ~95-frame sentence (encoder only)")
    for r, h in list(zip(refs, hyps))[:6]:
        print("  REF:", " ".join(r), "\n  HYP:", " ".join(h))
    json.dump({"model": a.model, "val_wer": vwer, "val_sa": vsa, "test_wer": twer, "test_sa": tsa,
               "params_M": count_params(model) / 1e6, "cpu_ms": lat, "args": vars(a)},
              open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()