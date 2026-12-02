import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from features import N_FEAT, augment_raw, build_features, load_raw, speed_raw, time_mask

class ISLDataset(Dataset):
    def __init__(self, df, vocab, lm_dir, train=False, stats=None, seed=0, norm="none", aug="base", mirror=0.0,
                 speed=1.0):
        self.df = df.reset_index(drop=True)
        self.vocab, self.train, self.stats = vocab, train, stats
        self.norm, self.aug, self.mirror, self.speed = norm, aug, mirror, speed
        self.raw = [load_raw(Path(lm_dir) / f) for f in self.df["npz"]]   # small: keep in RAM
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.df)

    def feats(self, i, aug=False):
        raw = self.raw[i]
        if self.speed != 1.0:
            raw = speed_raw(raw, self.speed)
        if aug:
            raw = augment_raw(raw, self.rng, strong=(self.aug == "strong"), mirror_p=self.mirror)
        return build_features(raw, self.norm)

    def compute_stats(self):
        X = np.concatenate([self.feats(i) for i in range(len(self))])
        mean, std = X.mean(0), X.std(0) + 1e-6
        mean[285:], std[285:] = 0.0, 1.0
        return mean.astype(np.float32), std.astype(np.float32)

    def __getitem__(self, i):
        x = self.feats(i, self.train)
        if self.stats is not None:
            x = (x - self.stats[0]) / self.stats[1]
        if self.train:
            x = time_mask(x, self.rng)
        y = [self.vocab[w] for w in self.df.loc[i, "text"].split()]
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(y, dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    x_len = torch.tensor([len(x) for x in xs], dtype=torch.long)
    y_len = torch.tensor([len(y) for y in ys], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    return x, x_len, torch.cat(ys), y_len


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--vocab", default="data/vocab.json")
    ap.add_argument("--lm-dir", default="data/landmarks")
    a = ap.parse_args()

    df = pd.read_csv(a.splits)
    vocab = json.load(open(a.vocab))
    tr = ISLDataset(df[df.split == "train"], vocab, a.lm_dir, train=True)
    tr.stats = tr.compute_stats()
    x, xl, y, yl = next(iter(DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate)))
    print(f"train samples: {len(tr)}")
    print(f"batch x {tuple(x.shape)} (expect last dim {N_FEAT}) | x_len {xl.tolist()}")
    print(f"targets {tuple(y.shape)} | y_len {yl.tolist()}")
    lens = [len(build_features(r)) for r in tr.raw]
    print(f"frames after trimming: min {min(lens)}, median {int(np.median(lens))}, max {max(lens)}")
    F = np.concatenate([build_features(r) for r in tr.raw])
    print(f"hand 0 visible {100 * F[:, 285].mean():.0f}% | hand 1 visible {100 * F[:, 286].mean():.0f}% of frames")
    print(f"NaN in features: {bool(np.isnan(F).any())}")
    print("min frames per word:", round(min(l / len(t.split()) for l, t in zip(lens, tr.df['text'])), 1))