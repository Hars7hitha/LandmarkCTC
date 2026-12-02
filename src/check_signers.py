import argparse
import cv2
import numpy as np
import pandas as pd

W, H = 200, 150


def grab(path, frac=0.4):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    return cv2.resize(fr, (W, H)) if ok else np.zeros((H, W, 3), np.uint8)


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/manifest.csv")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--out", default="data/signer_problems.png")
a = ap.parse_args()

df = pd.read_csv(a.manifest)
signers = sorted(df["signer"].unique())
bad = []
for text, g in df.groupby("text"):
    c = g["signer"].value_counts()
    if (c > 1).any():
        missing = [s for s in signers if s not in set(g["signer"])]
        bad.append((text, list(c[c > 1].index), missing))
print(f"{len(bad)} of {df['text'].nunique()} sentences have a signer label used twice")
for t, dup, miss in bad[:30]:
    print(f"  {t!r}: twice={dup} missing={miss}")

rows = []
for t, _, _ in bad[:a.n]:
    g = df[df["text"] == t].sort_values("signer").head(8)
    tiles = []
    for _, r in g.iterrows():
        img = grab(r["path"])
        cv2.rectangle(img, (0, 0), (W, 32), (0, 0, 0), -1)
        cv2.putText(img, f"{r['signer']}  row {r.name}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(img, r["stem"][:26], (3, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) < 8:
        tiles.append(np.zeros((H, W, 3), np.uint8))
    rows.append(np.hstack(tiles))
if rows:
    cv2.imwrite(a.out, np.vstack(rows))
    print("Saved", a.out)