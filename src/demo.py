import argparse
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from demo_utils import LandmarkExtractor, draw_skeleton, landmarks_from_frames, read_video, render_skeleton, resample
from features import build_features
from models import build_model


# ---------------------------------------------------------------- text to speech
class Speaker:
    """Offline TTS (pyttsx3) on a background thread so the OpenCV window never freezes."""

    def __init__(self, rate=160, enabled=True):
        self.q = queue.Queue()
        self.rate = rate
        self.enabled = enabled
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import pyttsx3
        except ImportError:
            print("pyttsx3 not installed -> run: pip install pyttsx3   (voice disabled)")
            self.enabled = False
            while True:                       # keep draining so wait() never hangs
                self.q.get()
                self.q.task_done()
        while True:
            text = self.q.get()
            try:
                eng = pyttsx3.init()          # fresh engine per sentence = reliable on Windows
                eng.setProperty("rate", self.rate)
                eng.say(text)
                eng.runAndWait()
                eng.stop()
            except Exception as e:
                print("TTS error:", e)
            finally:
                self.q.task_done()

    def say(self, text):
        if self.enabled:
            self.q.put(text)

    def wait(self):
        if self.enabled:
            self.q.join()


# ---------------------------------------------------------------- model code
def load_models(runs):
    out = []
    for r in runs:
        ck = torch.load(Path(r) / "best.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        m = build_model(a["model"], len(ck["vocab"]), a["d"], a["layers"], a["heads"], a["ff"], a["dropout"])
        m.load_state_dict(ck["model"])
        m.eval()
        out.append({"model": m, "mean": ck["mean"], "std": ck["std"], "norm": a.get("norm", "none"),
                    "vocab": ck["vocab"], "args": a})
    assert all(o["vocab"] == out[0]["vocab"] for o in out), \
        "These runs use different vocabularies - ensemble only runs trained on the same split."
    return out


def load_sentences(models, splits_csv):
    vocab = models[0]["vocab"]
    texts = sorted(set(pd.read_csv(splits_csv).text.astype(str)))
    sents = [t for t in texts if t.strip() and all(w in vocab for w in t.split())]
    return sents, [[vocab[w] for w in t.split()] for t in sents]


@torch.no_grad()
def score_sentences(models, raw, cands):
    """Mean CTC negative log-likelihood of every known sentence (lower = more likely)."""
    allm = []
    for m in models:
        x = (build_features(raw, m["norm"]) - m["mean"]) / m["std"]
        x = torch.from_numpy(x.astype(np.float32))[None]
        logp, ol = m["model"](x, torch.tensor([x.shape[1]]))
        lp = logp.transpose(0, 1)
        nll = []
        for c in cands:
            nll.append(nn.functional.ctc_loss(lp, torch.tensor(c, dtype=torch.long)[None], ol,
                                              torch.tensor([len(c)]), blank=0, reduction="none").item())
        allm.append(np.nan_to_num(np.array(nll), nan=1e9, posinf=1e9))
    return np.mean(allm, 0)


def recognise(models, sents, cands, frames, times):
    t0 = time.time()
    raw = landmarks_from_frames(resample(frames, times))
    t1 = time.time()
    nll = score_sentences(models, raw, cands)
    t2 = time.time()
    order = np.argsort(nll)[:3]
    p = np.exp(-(nll[order] - nll[order[0]]))      # relative score (NOT a calibrated probability)
    p = p / p.sum()
    lines = [f"{i + 1}. {sents[j]}   ({100 * q:.0f}%)" for i, (j, q) in enumerate(zip(order, p))]
    n = len(raw["hands"])
    info = (f"{n} frames | landmarks {1000 * (t1 - t0) / n:.0f} ms/frame ({t1 - t0:.1f}s) | "
            f"models x{len(models)} {1000 * (t2 - t1):.0f} ms")
    best, best_p = sents[order[0]], float(p[0])
    return lines, info, raw, best, best_p


# ---------------------------------------------------------------- camera
def open_camera(index, width, height):
    """Try several Windows backends until one actually returns a frame."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    names = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF", cv2.CAP_ANY: "DEFAULT"}
    for b in backends:
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, _ = cap.read()
            if ok:
                print(f"camera {index} opened with {names[b]}")
                return cap
        cap.release()
    return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", default=None, help="csv with the sentence list (default: from the first run)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--max-sec", type=float, default=10.0)
    ap.add_argument("--save-skeleton", default=None, help="video mode: write the landmarks-only skeleton video here")
    ap.add_argument("--min-conf", type=float, default=0.5,
                    help="only speak if the top score is above this (relative score, not a true probability)")
    ap.add_argument("--no-voice", action="store_true", help="disable text to speech")
    ap.add_argument("--rate", type=int, default=160, help="speech speed")
    a = ap.parse_args()

    speaker = Speaker(rate=a.rate, enabled=not a.no_voice)
    last_best = None

    torch.set_num_threads(4)
    models = load_models(a.runs)
    sents, cands = load_sentences(models, a.splits or models[0]["args"]["splits"])
    print(f"loaded {len(models)} model(s), {len(sents)} known sentences")

    # ---------- video mode
    if a.video:
        frames, times = read_video(a.video)
        lines, info, raw, best, best_p = recognise(models, sents, cands, frames, times)
        print("reference (folder name):", Path(a.video).parent.name)
        print("\n".join(lines))
        print(info)
        if best_p >= a.min_conf:
            speaker.say(best)
        else:
            print(f"not sure enough to speak ({100 * best_p:.0f}% < {100 * a.min_conf:.0f}%)")
        if a.save_skeleton:
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(a.save_skeleton, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            for f in render_skeleton(raw, (w, h), flip=False):
                vw.write(f)
            vw.release()
            print("saved skeleton video:", a.save_skeleton)
        speaker.wait()
        return

    # ---------- webcam mode
    cap = open_camera(a.cam, a.width, a.height)
    if cap is None:
        print(f"cannot open camera {a.cam}. Try --cam 1, close Zoom/Teams/Camera app, "
              f"and check Windows Settings > Privacy > Camera.")
        return

    rec, frames, times = False, [], []
    ex = LandmarkExtractor()          # landmark overlay ON by default, press L to toggle
    live, last_raw = True, None
    lines = ["SPACE: start/stop | L: landmarks | P: replay skeleton | R: repeat voice | Q: quit"]
    info = ""

    def show(frame, status, skel=None):
        frame = frame.copy()
        if skel is not None:
            draw_skeleton(frame, *skel)
        view = cv2.flip(frame, 1)                       # mirrored preview ONLY; models get the un-mirrored frame
        cv2.rectangle(view, (0, 0), (view.shape[1], 40 + 30 * len(lines) + 30), (0, 0, 0), -1)
        cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if rec else (0, 255, 0), 2)
        for i, ln in enumerate(lines):
            cv2.putText(view, ln, (10, 62 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(view, info, (10, 62 + 30 * len(lines)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("ISL recogniser (offline, CPU)", view)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            break
        now = time.time()
        if rec:
            frames.append(frame.copy())
            times.append(now)
        stop = rec and (now - times[0] > a.max_sec)
        skel = None
        if live and not rec:
            skel = ex.process(frame)
        show(frame, "REC - sign now, SPACE to stop" if rec else "READY - SPACE to start", skel)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r") and last_best and not rec:
            speaker.say(last_best)
        if key == ord("l") and not rec:
            live = not live
        if key == ord("p") and last_raw is not None and not rec:
            hh, ww = frame.shape[:2]
            for f in render_skeleton(last_raw, (ww, hh)):
                cv2.putText(f, "what the model sees (landmarks only)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
                cv2.imshow("ISL recogniser (offline, CPU)", f)
                cv2.waitKey(40)
        if key == ord(" ") or stop:
            if not rec:
                rec, frames, times = True, [], []
            else:
                rec = False
                if len(frames) < 15:
                    lines, info = ["too short - try again"], ""
                else:
                    lines, info = ["processing..."], ""
                    show(frame, "PROCESSING")
                    cv2.waitKey(1)
                    lines, info, last_raw, best, best_p = recognise(models, sents, cands, frames, times)
                    if best_p >= a.min_conf:
                        last_best = best
                        speaker.say(best)
                    else:
                        lines.append("(not sure - not speaking)")
                frames, times = [], []

    cap.release()
    ex.close()
    cv2.destroyAllWindows()
    speaker.wait()


if __name__ == "__main__":
    main()