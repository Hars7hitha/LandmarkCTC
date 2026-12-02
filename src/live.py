"""Streaming ISL recogniser: live webcam (or a video file) with auto start/stop.
Run from the project root:  python src/live.py
Test on a file:             python src/live.py --video "path\\to\\clip.MP4" --no-window
"""
import argparse
import collections
import multiprocessing as mp_proc
import os
import queue
import re
import subprocess
import textwrap
import threading
import time

import cv2
import numpy as np

POSE_IDX = [0, 11, 12, 13, 14, 15, 16]   # must match extract_landmarks.py
FPS = 25.0
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (45, 60, 38)
PAPER = (242, 247, 245)
GREY = (130, 130, 130)
GREEN = (107, 134, 102)
RED = (60, 60, 190)


# ------------------------------------------------------------------
# Text helpers
# ------------------------------------------------------------------

def pretty(s):
    s = s.replace("collegeschool", "college").replace("xxxxxxxx", "(name)")
    s = re.sub(r"\bi\b", "I", s)
    return s[:1].upper() + s[1:]


def spoken(s):
    return pretty(s).replace("(name)", "name")


# ------------------------------------------------------------------
# MediaPipe workers (separate processes). Same logic as demo_utils.LandmarkExtractor,
# split in two so hands and pose run at the same time. Keep in sync with it.
# ------------------------------------------------------------------

def hands_worker(inq, outq):
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                     min_detection_confidence=0.5, min_tracking_confidence=0.5)
    outq.put("ready")
    while True:
        item = inq.get()
        if item is None:
            break
        idx, rgb = item
        hr = hands.process(rgb)
        hand = np.zeros((2, 21, 3), np.float32)
        present = np.zeros(2, np.uint8)
        if hr.multi_hand_landmarks:
            found = []
            for lm, hd in zip(hr.multi_hand_landmarks, hr.multi_handedness):
                arr = np.array([[l.x, l.y, l.z] for l in lm.landmark], np.float32)
                found.append((hd.classification[0].label, arr))
            if len(found) == 2 and found[0][0] == found[1][0]:
                found.sort(key=lambda t: t[1][0, 0])
                found = [("Left", found[0][1]), ("Right", found[1][1])]
            for label, arr in found:
                slot = 0 if label == "Left" else 1
                if not present[slot]:
                    hand[slot], present[slot] = arr, 1
        outq.put((idx, hand, present))
    hands.close()


def pose_worker(inq, outq):
    import mediapipe as mp
    pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    outq.put("ready")
    while True:
        item = inq.get()
        if item is None:
            break
        idx, rgb = item
        pr = pose_model.process(rgb)
        pose = np.zeros((7, 4), np.float32)
        ok = 0
        if pr.pose_landmarks:
            lms = pr.pose_landmarks.landmark
            pose = np.array([[lms[i].x, lms[i].y, lms[i].z, lms[i].visibility] for i in POSE_IDX], np.float32)
            ok = 1
        outq.put((idx, pose, ok))
    pose_model.close()


# ------------------------------------------------------------------
# Landmark buffer -> 25 fps raw dict (same keys as landmarks_from_frames)
# ------------------------------------------------------------------

def build_raw(entries, fps=FPS):
    if len(entries) < 2:
        return None
    ts = np.array([e[0] for e in entries], dtype=np.float64)
    order = np.argsort(ts)
    entries = [entries[i] for i in order]
    ts = ts[order]
    hands = np.stack([e[1] for e in entries])
    hp = np.stack([e[2] for e in entries]).astype(bool)
    pose = np.stack([e[3] for e in entries])
    pp = np.array([e[4] for e in entries]).astype(bool)
    n = len(ts)
    t = ts - ts[0]
    if t[-1] <= 0:
        return None
    m = int(t[-1] * fps) + 1
    g = np.arange(m) / fps
    i1 = np.clip(np.searchsorted(t, g, side="left"), 1, n - 1)
    i0 = i1 - 1
    span = np.maximum(t[i1] - t[i0], 1e-6)
    w = np.clip((g - t[i0]) / span, 0.0, 1.0)
    near = np.where(w < 0.5, i0, i1)

    both = hp[i0] & hp[i1]
    wh = w[:, None, None, None]
    h_lerp = hands[i0] * (1 - wh) + hands[i1] * wh
    h_out = np.where(both[:, :, None, None], h_lerp, hands[near]).astype(np.float32)
    hp_out = hp[near].astype(np.uint8)

    bothp = pp[i0] & pp[i1]
    wp = w[:, None, None]
    p_lerp = pose[i0] * (1 - wp) + pose[i1] * wp
    p_out = np.where(bothp[:, None, None], p_lerp, pose[near]).astype(np.float32)
    pp_out = pp[near].astype(np.uint8)
    return {"hands": h_out, "hand_present": hp_out, "pose": p_out, "pose_present": pp_out}


# ------------------------------------------------------------------
# Frame sources
# ------------------------------------------------------------------

class Camera(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        if os.name == "nt":
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.lock = threading.Lock()
        self.latest = None
        self.count = 0
        self.stop_flag = False

    def opened(self):
        return self.cap.isOpened()

    def run(self):
        while not self.stop_flag:
            ok, fr = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.count += 1
                self.latest = (self.count, fr, time.time())

    def get(self, last_id):
        with self.lock:
            if self.latest is None or self.latest[0] == last_id:
                return None
            return self.latest

    def peek(self):
        with self.lock:
            return None if self.latest is None else self.latest[1]

    def close(self):
        self.stop_flag = True
        time.sleep(0.05)
        self.cap.release()


class FileSource:
    def __init__(self, frames, times):
        self.frames, self.times = frames, times
        self.i = 0

    def get(self, last_id):
        if self.i >= len(self.frames):
            return "EOF"
        k = self.i
        self.i += 1
        return (k + 1, self.frames[k], self.times[k])

    def peek(self):
        if not self.frames:
            return None
        return self.frames[max(self.i - 1, 0)]

    def close(self):
        pass


# ------------------------------------------------------------------
# Sentence scoring in a background thread
# ------------------------------------------------------------------

class Scorer(threading.Thread):
    def __init__(self, score_fn, models, sents, cands):
        super().__init__(daemon=True)
        self.score_fn, self.models, self.sents, self.cands = score_fn, models, sents, cands
        self.lock = threading.Lock()
        self.pending = None
        self.wake = threading.Event()
        self.results = queue.Queue()
        self.stop_flag = False

    def submit(self, job):
        with self.lock:
            if self.pending is not None and self.pending["final"] and not job["final"]:
                return
            self.pending = job
        self.wake.set()

    def run(self):
        while not self.stop_flag:
            self.wake.wait(0.2)
            with self.lock:
                job, self.pending = self.pending, None
                self.wake.clear()
            if job is None:
                continue
            out = {"seg": job["seg"], "final": job["final"], "t_end": job.get("t_end")}
            try:
                t0 = time.time()
                nll = self.score_fn(self.models, job["raw"], self.cands)
                order = np.argsort(nll)[:3]
                out["top"] = [self.sents[j] for j in order]
                out["margin"] = float(nll[order[1]] - nll[order[0]])
                out["infer"] = time.time() - t0
            except Exception as ex:
                out["err"] = str(ex)
            self.results.put(out)


class Speaker:
    SCRIPT = ("Add-Type -AssemblyName System.Speech; "
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "while ($true) { $l = [Console]::In.ReadLine(); if ($l -eq $null) { break }; "
              "$s.SpeakAsyncCancelAll(); $s.SpeakAsync($l) | Out-Null }")

    def __init__(self, enabled):
        self.p = None
        if enabled and os.name == "nt":
            try:
                self.p = subprocess.Popen(["powershell", "-NoProfile", "-Command", self.SCRIPT],
                                          stdin=subprocess.PIPE, text=True, creationflags=0x08000000)
            except Exception:
                self.p = None

    def say(self, text):
        if self.p is None or self.p.poll() is not None:
            return
        try:
            self.p.stdin.write(spoken(text) + "\n")
            self.p.stdin.flush()
        except Exception:
            pass

    def close(self):
        if self.p is not None:
            try:
                self.p.stdin.close()
            except Exception:
                pass


# ------------------------------------------------------------------
# The live loop
# ------------------------------------------------------------------

class Live:
    def __init__(self, a, source, scorer, speaker, hin, pin, hout, pout, draw):
        self.a, self.source, self.scorer, self.speaker = a, source, scorer, speaker
        self.hin, self.pin, self.hout, self.pout, self.draw = hin, pin, hout, pout, draw
        self.state = "IDLE"
        self.buf = []
        self.recent = collections.deque(maxlen=10)
        self.pending = {}
        self.frame_t = {}
        self.seg = 0
        self.final_seg = -1
        self.expect = None
        self.seg_start = 0
        self.n_hand = 0
        self.sign_t0 = 0.0
        self.last_hand_t = 0.0
        self.last_partial_t = 0.0
        self.status = "Waiting for signing"
        self.live_guess = ""
        self.result = None
        self.done_times = collections.deque(maxlen=200)
        self.last_entry = None
        self.last_id = 0
        self.eof = False
        self.mirror = a.mirror_display

    # -- input side --
    def dispatch(self):
        if self.eof:
            return
        if self.hin.qsize() >= 2 or self.pin.qsize() >= 2:
            return
        got = self.source.get(self.last_id)
        if got is None:
            return
        if isinstance(got, str):
            self.eof = True
            return
        fid, frame, t = got
        self.last_id = fid
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.frame_t[fid] = t
        self.hin.put((fid, rgb))
        self.pin.put((fid, rgb))

    def collect(self):
        entries = []
        for q, kind in ((self.hout, "h"), (self.pout, "p")):
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, str):
                    continue
                d = self.pending.setdefault(item[0], {})
                d[kind] = item[1:]
                if "h" in d and "p" in d:
                    self.pending.pop(item[0])
                    t = self.frame_t.pop(item[0], None)
                    if t is not None:
                        entries.append((t, d["h"][0], d["h"][1], d["p"][0], d["p"][1]))
        entries.sort(key=lambda e: e[0])
        if len(self.pending) > 200:
            for k in sorted(self.pending)[:100]:
                self.pending.pop(k, None)
                self.frame_t.pop(k, None)
        return entries

    # -- segmentation --
    def step(self, e):
        t, hand, present, pose, ok = e
        anyhand = bool(present.any())
        self.last_entry = e
        self.done_times.append(time.time())
        self.buf.append(e)
        self.recent.append(anyhand)
        if self.state == "IDLE":
            if sum(self.recent) >= 5:
                self.state = "SIGNING"
                self.seg += 1
                self.seg_start = max(0, len(self.buf) - 18)
                self.sign_t0 = t
                self.last_hand_t = t
                self.last_partial_t = t
                self.n_hand = int(sum(self.recent))
                self.status = "Signing"
                self.live_guess = ""
                self.result = None
            elif len(self.buf) > 40:
                del self.buf[:len(self.buf) - 40]
            return
        if anyhand:
            self.last_hand_t = t
            self.n_hand += 1
        ended = (t - self.last_hand_t) >= self.a.pause
        too_long = (t - self.sign_t0) >= self.a.max_sec
        if ended or too_long:
            self.finalize()
            return
        if self.a.partial and (t - self.last_partial_t) >= self.a.interval and self.n_hand >= 15:
            self.last_partial_t = t
            raw = build_raw(self.buf[self.seg_start:])
            if raw is not None:
                self.scorer.submit({"seg": self.seg, "final": False, "raw": raw})

    def finalize(self):
        entries = self.buf[self.seg_start:]
        n_hand = self.n_hand
        self.buf = []
        self.recent.clear()
        self.state = "IDLE"
        if n_hand < self.a.min_frames:
            self.status = "Ignored (too short)"
            self.live_guess = ""
            return
        raw = build_raw(entries)
        if raw is None:
            self.status = "Ignored (too short)"
            return
        self.status = "Processing"
        self.expect = self.seg
        t_end = None if self.a.video else self.last_hand_t
        self.scorer.submit({"seg": self.seg, "final": True, "raw": raw, "t_end": t_end})

    # -- output side --
    def handle_results(self):
        while True:
            try:
                r = self.scorer.results.get_nowait()
            except queue.Empty:
                break
            if "err" in r:
                if r["final"]:
                    self.final_seg = r["seg"]
                    self.status = "Could not read that clip"
                    print("error:", r["err"])
                continue
            if r["final"]:
                self.final_seg = r["seg"]
                conf = r["margin"] >= self.a.margin
                lat = (time.time() - r["t_end"]) if r.get("t_end") else None
                self.result = {"top": r["top"], "margin": r["margin"], "confident": conf,
                               "infer": r["infer"], "lat": lat}
                self.live_guess = ""
                if self.state == "IDLE":
                    self.status = "Result"
                if conf:
                    self.speaker.say(r["top"][0])
                msg = "%s | margin %.2f | %s | inference %.2fs" % (
                    pretty(r["top"][0]), r["margin"], "RECOGNISED" if conf else "NOT SURE", r["infer"])
                if lat is not None:
                    msg += " | %.2fs after signing ended" % lat
                print(msg)
                if not conf:
                    print("  alternatives:", " / ".join(pretty(s) for s in r["top"]))
            elif r["seg"] == self.seg and r["seg"] != self.final_seg and self.state == "SIGNING":
                self.live_guess = pretty(r["top"][0])

    def speak_choice(self, k):
        if self.result is not None and not self.result["confident"] and k < len(self.result["top"]):
            self.speaker.say(self.result["top"][k])

    def drained(self):
        if not self.eof or self.frame_t:
            return False
        if self.state == "SIGNING":
            self.finalize()
        return self.expect is None or self.final_seg == self.expect

    # -- drawing --
    def render(self):
        frame = self.source.peek()
        if frame is None:
            frame = np.zeros((480, 640, 3), np.uint8)
        vis = frame.copy()
        if self.last_entry is not None:
            e = self.last_entry
            self.draw(vis, e[1], e[2], e[3], e[4])
        if self.mirror:
            vis = cv2.flip(vis, 1)
        w = vis.shape[1]
        panel = np.full((210, w, 3), PAPER, np.uint8)
        now = time.time()
        fps = sum(1 for x in self.done_times if x > now - 2.0) / 2.0
        cv2.putText(panel, "%s     processed fps: %.0f" % (self.status, fps), (12, 24), FONT, 0.55, GREY, 1, cv2.LINE_AA)
        r = self.result
        if r is not None and r["confident"]:
            cv2.putText(panel, "RECOGNISED", (12, 56), FONT, 0.6, GREEN, 2, cv2.LINE_AA)
            for i, ln in enumerate(textwrap.wrap(pretty(r["top"][0]), 34)[:3]):
                cv2.putText(panel, ln, (12, 94 + 34 * i), FONT, 0.9, INK, 2, cv2.LINE_AA)
        elif r is not None:
            cv2.putText(panel, "NOT SURE  (press 1, 2 or 3 to speak a suggestion)", (12, 56), FONT, 0.55, RED, 2, cv2.LINE_AA)
            for i, s in enumerate(r["top"][:3]):
                cv2.putText(panel, "%d  %s" % (i + 1, pretty(s)), (12, 92 + 30 * i), FONT, 0.7, INK, 1, cv2.LINE_AA)
        elif self.live_guess:
            cv2.putText(panel, "Live guess", (12, 56), FONT, 0.6, GREY, 2, cv2.LINE_AA)
            for i, ln in enumerate(textwrap.wrap(self.live_guess, 34)[:2]):
                cv2.putText(panel, ln, (12, 94 + 34 * i), FONT, 0.9, GREY, 2, cv2.LINE_AA)
        else:
            cv2.putText(panel, "Start signing. Lower your hands when done.", (12, 70), FONT, 0.65, INK, 1, cv2.LINE_AA)
        if r is not None:
            det = "margin %.2f   inference %.2fs" % (r["margin"], r["infer"])
            if r["lat"] is not None:
                det += "   %.2fs after signing ended" % r["lat"]
            cv2.putText(panel, det, (12, 200), FONT, 0.5, GREY, 1, cv2.LINE_AA)
        return np.vstack([vis, panel])


def run(a):
    import torch
    from demo import load_models, load_sentences, score_sentences
    from demo_utils import draw_skeleton, read_video

    torch.set_num_threads(a.threads)

    ctx = mp_proc.get_context("spawn")
    hin, hout, pin, pout = ctx.Queue(8), ctx.Queue(), ctx.Queue(8), ctx.Queue()
    procs = [ctx.Process(target=hands_worker, args=(hin, hout), daemon=True),
             ctx.Process(target=pose_worker, args=(pin, pout), daemon=True)]
    for p in procs:
        p.start()

    models = load_models(a.runs)
    sents, cands = load_sentences(models, a.splits or models[0]["args"]["splits"])
    print("Loaded %d model(s), %d sentences" % (len(models), len(sents)))

    ready, t0 = 0, time.time()
    while ready < 2 and time.time() - t0 < 120:
        for q in (hout, pout):
            try:
                m = q.get(timeout=0.05)
            except queue.Empty:
                continue
            if m == "ready":
                ready += 1
    if ready < 2:
        print("Landmark workers did not start.")
        return

    if a.video:
        frames, times = read_video(a.video)
        if not frames:
            print("Could not read video:", a.video)
            return
        source = FileSource(frames, times)
    else:
        source = Camera(a.camera)
        if not source.opened():
            print("Could not open camera", a.camera)
            return
        source.start()

    scorer = Scorer(score_sentences, models, sents, cands)
    scorer.start()
    speaker = Speaker(not a.no_speak)
    live = Live(a, source, scorer, speaker, hin, pin, hout, pout, draw_skeleton)

    print("Running. Press q in the window to quit.")
    try:
        while True:
            live.dispatch()
            for e in live.collect():
                live.step(e)
            live.handle_results()
            if a.video and live.drained():
                break
            if a.no_window:
                time.sleep(0.002)
                continue
            cv2.imshow("LandmarkCTC live", live.render())
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("m"):
                live.mirror = not live.mirror
            if k in (ord("1"), ord("2"), ord("3")):
                live.speak_choice(k - ord("1"))
        if a.video and not a.no_window:
            cv2.imshow("LandmarkCTC live", live.render())
            cv2.waitKey(2500)
    finally:
        scorer.stop_flag = True
        source.close()
        speaker.close()
        for q in (hin, pin):
            try:
                q.put_nowait(None)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/fin_s0", "runs/fin_s1", "runs/fin_s2"])
    ap.add_argument("--splits", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="test with a video file instead of the webcam")
    ap.add_argument("--pause", type=float, default=0.8, help="seconds with no hands that ends a sentence")
    ap.add_argument("--margin", type=float, default=4.2, help="confidence threshold")
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--interval", type=float, default=0.6, help="seconds between live guesses")
    ap.add_argument("--min-frames", type=int, default=20, help="minimum frames with hands to count as a sentence")
    ap.add_argument("--threads", type=int, default=2, help="torch threads (leave cores for MediaPipe)")
    ap.add_argument("--no-partial", dest="partial", action="store_false")
    ap.add_argument("--no-speak", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--mirror-display", action="store_true", help="mirror the preview only, not the model input")
    run(ap.parse_args())


if __name__ == "__main__":
    mp_proc.freeze_support()
    main()