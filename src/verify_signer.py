import argparse

import cv2
import numpy as np
import pandas as pd

W, H = 128, 96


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
ap.add_argument("--signer", required=True)
ap.add_argument("--cols", type=int, default=10)
a = ap.parse_args()

df = pd.read_csv(a.manifest)
g = df[df["signer"] == a.signer]
tiles = []
for idx, r in g.iterrows():
    img = grab(r["path"])
    cv2.rectangle(img, (0, 0), (46, 15), (0, 0, 0), -1)
    cv2.putText(img, str(idx), (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    tiles.append(img)
while len(tiles) % a.cols:
    tiles.append(np.zeros((H, W, 3), np.uint8))
rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
out = f"data/verify_{a.signer}.png"
cv2.imwrite(out, np.vstack(rows))
print(f"{a.signer}: {len(g)} videos -> {out}")