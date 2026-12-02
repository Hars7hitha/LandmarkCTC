"""Step 4: sanity-check the extracted landmarks (your 'first checkpoint').

Usage:
    python src/check_landmarks.py --dir data/landmarks --plot data/check.png
Paste the printed summary back to me.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/landmarks")
    ap.add_argument("--plot", default="data/check.png")
    a = ap.parse_args()

    files = sorted(Path(a.dir).glob("*.npz"))
    assert files, f"no .npz files in {a.dir}"
    lens, miss_l, miss_r, miss_pose, all_missing = [], [], [], [], 0
    for f in files:
        d = np.load(f)
        T = d["hands"].shape[0]
        lens.append(T)
        hp = d["hand_present"]
        miss_l.append(1 - hp[:, 0].mean())
        miss_r.append(1 - hp[:, 1].mean())
        miss_pose.append(1 - d["pose_present"].mean())
        if hp.sum() == 0:
            all_missing += 1

    d0 = np.load(files[0])
    print(f"Samples loaded      : {len(files)}")
    print(f"Array shapes (1st)  : hands {d0['hands'].shape}, pose {d0['pose'].shape}")
    print(f"Frames per sample   : min {min(lens)}, median {int(np.median(lens))}, max {max(lens)}")
    print(f"Hand 0 missing rate : {100 * np.mean(miss_l):.1f}% of frames")
    print(f"Hand 1 missing rate : {100 * np.mean(miss_r):.1f}% of frames")
    print(f"Pose missing rate   : {100 * np.mean(miss_pose):.1f}% of frames")
    print(f"Samples with NO hand detected at all: {all_missing}")

    # draw the middle frame of the sample with the most detected hands
    best = max(files, key=lambda f: np.load(f)["hand_present"].sum())
    d = np.load(best)
    t = int(np.argmax(d["hand_present"].sum(1)))
    fig, ax = plt.subplots(figsize=(5, 5))
    for h, c in zip(range(2), ["tab:blue", "tab:red"]):
        if d["hand_present"][t, h]:
            P = d["hands"][t, h]
            ax.scatter(P[:, 0], P[:, 1], s=8, c=c)
            for i, j in HAND_EDGES:
                ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], c=c, lw=1)
    if d["pose_present"][t]:
        Q = d["pose"][t]
        ax.scatter(Q[:, 0], Q[:, 1], s=20, c="k")
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_title(f"{best.name} frame {t}")
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=120)
    print(f"Saved plot: {a.plot}  (hands should look like hands, not scribbles)")


if __name__ == "__main__":
    main()
