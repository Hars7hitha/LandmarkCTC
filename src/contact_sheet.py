"""One picture with a frame from every video of a few sentences.
Tag S = looks like full sentence, W = single-word clip."""
import argparse
from pathlib import Path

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
    if not ok:
        return np.zeros((H, W, 3), np.uint8), n
    return cv2.resize(fr, (W, H)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="data/contact_sheet.png")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    sentences = sorted(df["text"].unique())[a.start:a.start + a.n]
    rows = []
    for s in sentences:
        g = df[df["text"] == s].sort_values("rel").head(8)
        tiles = []
        for _, r in g.iterrows():
            img, n = grab(r["path"])
            tag = "S" if r.get("is_sentence", True) else "W"
            cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(img, f"{tag} {r['stem'][:22]}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(img, f"{n} frames", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(img)
        while len(tiles) < 8:
            tiles.append(np.zeros((H, W, 3), np.uint8))
        rows.append(np.hstack(tiles))
        print(f"{s}: {len(g)} videos")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, np.vstack(rows))
    print("Saved", a.out)


if __name__ == "__main__":
    main()