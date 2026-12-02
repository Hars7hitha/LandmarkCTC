"""Step 2: run MediaPipe once on every sample and cache raw landmarks as .npz

Per sample we store (T = number of frames after resampling to ~25 fps):
    hands        (T, 2, 21, 3)  x, y (0-1 image coords), z (relative depth). slot 0 = MediaPipe 'Left', 1 = 'Right'
    hand_present (T, 2)         1 if that hand was detected
    pose         (T, 7, 4)      nose, L/R shoulder, L/R elbow, L/R wrist -> x, y, z, visibility
    pose_present (T,)           1 if body pose detected

Usage:
    python src/extract_landmarks.py --manifest data/manifest.csv --out data/landmarks --workers 4
Re-running skips samples that are already done (safe to resume).
"""
import argparse
import re
from multiprocessing import Pool
from pathlib import Path
from tkinter.font import names

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

TARGET_FPS = 25.0
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

_hands = None
_pose = None


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def iter_frames(path: Path, target_fps: float):
    """Yield BGR frames. Videos are down-sampled to ~target_fps; image folders are used as is."""
    if path.is_dir():
        files = sorted([f for f in path.iterdir() if f.suffix.lower() in IMG_EXT], key=_natural_key)
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                yield img
        return
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = target_fps
    step = max(fps / target_fps, 1.0)
    next_keep, i = 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= next_keep - 1e-6:
            yield frame
            next_keep += step
        i += 1
    cap.release()


def _init_worker():
    global _hands, _pose
    _hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, model_complexity=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    _pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1,  # 1 = bundled in the pip package (no download needed)
        min_detection_confidence=0.5, min_tracking_confidence=0.5)


def process_sample(args):
    path, out_path = args
    if Path(out_path).exists():
        return out_path, "skipped", 0
    try:
        # fresh trackers per video so tracking state does not leak between samples
        _init_worker()
        hands_l, present_l, pose_l, pose_ok_l = [], [], [], []
        for bgr in iter_frames(Path(path), TARGET_FPS):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hr = _hands.process(rgb)
            pr = _pose.process(rgb)

            hand = np.zeros((2, 21, 3), np.float32)
            present = np.zeros(2, np.uint8)
            if hr.multi_hand_landmarks:
                found = []
                for lm, hd in zip(hr.multi_hand_landmarks, hr.multi_handedness):
                    arr = np.array([[l.x, l.y, l.z] for l in lm.landmark], np.float32)
                    found.append((hd.classification[0].label, arr))
                if len(found) == 2 and found[0][0] == found[1][0]:
                    # both got the same label -> assign by horizontal position instead
                    found.sort(key=lambda t: t[1][0, 0])
                    found = [("Left", found[0][1]), ("Right", found[1][1])]
                for label, arr in found:
                    slot = 0 if label == "Left" else 1
                    if not present[slot]:
                        hand[slot], present[slot] = arr, 1

            pose = np.zeros((7, 4), np.float32)
            pose_ok = 0
            if pr.pose_landmarks:
                lms = pr.pose_landmarks.landmark
                pose = np.array([[lms[i].x, lms[i].y, lms[i].z, lms[i].visibility] for i in POSE_IDX], np.float32)
                pose_ok = 1

            hands_l.append(hand)
            present_l.append(present)
            pose_l.append(pose)
            pose_ok_l.append(pose_ok)

        if not hands_l:
            return out_path, "no_frames", 0
        np.savez_compressed(
            out_path,
            hands=np.stack(hands_l), hand_present=np.stack(present_l),
            pose=np.stack(pose_l), pose_present=np.array(pose_ok_l, np.uint8))
        return out_path, "ok", len(hands_l)
    except Exception as e:  # noqa: BLE001
        return out_path, f"error: {e}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/landmarks")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N samples (for testing)")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # npz name = index in the FULL manifest, so it never changes
    df["npz"] = [f"{i:05d}.npz" for i in range(len(df))]
    todo = df.head(a.limit) if a.limit else df
    jobs = [(p, str(out_dir / n)) for p, n in zip(todo["path"], todo["npz"])]

    status = {}
    with Pool(a.workers) as pool:
        for out_path, st, n in tqdm(pool.imap_unordered(process_sample, jobs), total=len(jobs)):
            status[st.split(":")[0]] = status.get(st.split(":")[0], 0) + 1
            if st.startswith("error") or st == "no_frames":
                print(f"\n[!] {out_path}: {st}")

    # keep a manifest that links each row to its npz file
    df.to_csv(Path(a.manifest).with_name("manifest_npz.csv"), index=False)
    print("\nDone:", status)
    print("Wrote data/manifest_npz.csv (use this one from now on)")


if __name__ == "__main__":
    main()
