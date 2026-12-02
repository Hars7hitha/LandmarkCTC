"""Step 3: train/val/test split + vocabulary."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


def per_sentence_split(df, rng, n_test=1, n_val=1):
    val_idx, test_idx = [], []
    for _, g in df.groupby("text"):
        idx = list(g.index)
        rng.shuffle(idx)
        if len(idx) >= 4:
            test_idx += idx[:n_test]
            val_idx += idx[n_test:n_test + n_val]
        elif len(idx) == 3:
            test_idx += idx[:1]
    return val_idx, test_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest_npz.csv")
    ap.add_argument("--lm-dir", default="data/landmarks")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-word-clips", action="store_true")
    ap.add_argument("--min-frames", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--test-signers", nargs="*", default=None)
    ap.add_argument("--val-signers", nargs="*", default=None)
    ap.add_argument("--signer-dependent", action="store_true")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    df = pd.read_csv(a.manifest)
    print(f"Manifest rows: {len(df)}")
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""]

    if "is_sentence" in df.columns and not a.keep_word_clips:
        n0 = len(df)
        df = df[df["is_sentence"]]
        print(f"Dropped {n0 - len(df)} single-word clips -> {len(df)} left")

    nf = []
    for f in df["npz"]:
        fp = Path(a.lm_dir) / f
        nf.append(np.load(fp)["pose_present"].shape[0] if fp.exists() else -1)
    df["n_frames"] = nf
    bad = (df["n_frames"] < a.min_frames) | (df["n_frames"] > a.max_frames)
    print(f"Dropped {int(bad.sum())} samples outside {a.min_frames}-{a.max_frames} frames")
    df = df[~bad].reset_index(drop=True)
    print(f"Frames per kept sample: min {df['n_frames'].min()}, "
          f"median {int(df['n_frames'].median())}, max {df['n_frames'].max()}")

    signers = sorted(df["signer"].unique())
    n = len(signers)
    df["split"] = "train"

    if a.signer_dependent:
        v, t = per_sentence_split(df, rng)
        df.loc[v, "split"] = "val"
        df.loc[t, "split"] = "test"
        mode = "signer-DEPENDENT (same signers in train/val/test, unseen takes)"
    elif a.test_signers is not None:
        df.loc[df["signer"].isin(a.test_signers), "split"] = "test"
        if a.val_signers:
            df.loc[df["signer"].isin(a.val_signers), "split"] = "val"
        else:
            v, _ = per_sentence_split(df[df["split"] == "train"], rng)
            df.loc[v, "split"] = "val"
        mode = "manual signer choice"
    elif n >= 4:
        sh = signers[:]
        rng.shuffle(sh)
        n_test, n_val = max(1, round(0.2 * n)), max(1, round(0.1 * n))
        df.loc[df["signer"].isin(sh[:n_test]), "split"] = "test"
        df.loc[df["signer"].isin(sh[n_test:n_test + n_val]), "split"] = "val"
        mode = "signer-independent (train/val/test signers all disjoint)"
    elif n >= 2:
        df.loc[df["signer"] == signers[-1], "split"] = "test"
        v, _ = per_sentence_split(df[df["split"] == "train"], rng)
        df.loc[v, "split"] = "val"
        mode = "test signer held out; val = random videos of training signers"
    else:
        v, t = per_sentence_split(df, rng)
        df.loc[v, "split"] = "val"
        df.loc[t, "split"] = "test"
        mode = "per-sentence split, single/unknown signer: NOT signer-independent"
        print("[!] Only one signer label. Result = take-independent, not signer-independent.")

    train_words = sorted({w for t in df[df["split"] == "train"]["text"] for w in t.split()})
    vocab = {"<blank>": 0, **{w: i for i, w in enumerate(train_words, start=1)}}
        # val/test sentences with words never seen in train cannot be recognised: drop them
    def known(t):
        return all(w in vocab for w in t.split())
    drop = (df["split"] != "train") & ~df["text"].map(known)
    print(f"Dropping {int(drop.sum())} val/test videos whose sentence has words unseen in train")
    df = df[~drop].reset_index(drop=True)
    oov = {sp: sum(w not in vocab for t in df[df["split"] == sp]["text"] for w in t.split())
           for sp in ["val", "test"]}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "splits.csv", index=False)
    json.dump(vocab, open(out / "vocab.json", "w"), indent=1)

    print(f"\nSplit mode: {mode}")
    for sp in ["train", "val", "test"]:
        d = df[df["split"] == sp]
        print(f"{sp:5}: {len(d):4d} videos | signers {sorted(d['signer'].unique())[:8]} | "
              f"{d['text'].nunique()} sentences")
    print(f"\nVocabulary (train): {len(vocab) - 1} words (+ blank)")
    print(f"Out-of-vocabulary words -> val: {oov['val']}, test: {oov['test']}")


if __name__ == "__main__":
    main()