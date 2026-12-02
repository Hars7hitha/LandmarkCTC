"""Recover signer IDs from appearance (clothing colour)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from tqdm import tqdm


def read_frames(path, fracs=(0.2, 0.35, 0.5, 0.65, 0.8)):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in fracs:
        if n > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * f))
        ok, fr = cap.read()
        if ok:
            out.append(fr)
    cap.release()
    return out


def feature(frames):
    hs = []
    for fr in frames:
        h, w = fr.shape[:2]
        roi = fr[int(0.45 * h):int(0.92 * h), int(0.25 * w):int(0.75 * w)]  # torso / clothes
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hs.append(hist / (hist.sum() + 1e-9))
    return np.sqrt(np.mean(hs, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--montage", default="data/signer_montage.png")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    X, thumbs = [], []
    for p in tqdm(df["path"], desc="features"):
        fr = read_frames(p)
        X.append(feature(fr) if fr else np.zeros(12 * 4 * 4))
        thumbs.append(cv2.resize(fr[len(fr) // 2], (160, 120)) if fr else np.zeros((120, 160, 3), np.uint8))
    X = np.array(X)

    km = KMeans(n_clusters=a.k, n_init=20, random_state=a.seed).fit(X)
    lab, C = km.labels_.copy(), km.cluster_centers_.copy()
    groups = df.groupby("text").indices

    for it in range(5):
        new = lab.copy()
        for _, idx in groups.items():
            idx = np.array(idx)
            D = np.linalg.norm(X[idx][:, None, :] - C[None, :, :], axis=2)
            r, c = linear_sum_assignment(D)          # one video per signer within a sentence
            for ri, ci in zip(r, c):
                new[idx[ri]] = ci
            for ri in set(range(len(idx))) - set(r):  # more videos than signers
                new[idx[ri]] = int(D[ri].argmin())
        changed = int((new != lab).sum())
        lab = new
        C = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(a.k)])
        print(f"refine {it + 1}: {changed} videos changed")
        if changed == 0:
            break

    distinct = np.mean([len(set(lab[idx])) == len(idx) for idx in groups.values()])
    print(f"\nCluster sizes: {np.bincount(lab, minlength=a.k).tolist()}  (expect ~equal, ~{len(df) // a.k} each)")
    print(f"Sentences where every video got a different signer: {100 * distinct:.0f}%")

    df["signer"] = [f"S{j + 1}" for j in lab]
    df.to_csv(a.manifest, index=False)
    npz_csv = Path(a.manifest).with_name("manifest_npz.csv")
    if npz_csv.exists():
        d2 = pd.read_csv(npz_csv)
        if len(d2) == len(df) and (d2["path"] == df["path"]).all():
            d2["signer"] = df["signer"]
            d2.to_csv(npz_csv, index=False)
            print("Updated", npz_csv)
        else:
            print("[!] manifest_npz.csv does not match manifest.csv - re-run extract_landmarks.py")

    rng = np.random.RandomState(0)
    rows = []
    for j in range(a.k):
        idx = np.where(lab == j)[0]
        pick = rng.choice(idx, size=min(9, len(idx)), replace=False) if len(idx) else []
        tiles = [thumbs[i].copy() for i in pick]
        while len(tiles) < 9:
            tiles.append(np.zeros((120, 160, 3), np.uint8))
        cv2.putText(tiles[0], f"S{j + 1} (n={len(idx)})", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        rows.append(np.hstack(tiles))
    Path(a.montage).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.montage, np.vstack(rows))
    print("Saved", a.montage, "- check that each row is ONE person")


if __name__ == "__main__":
    main()