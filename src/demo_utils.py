import cv2
import mediapipe as mp
import numpy as np

POSE_IDX = [0, 11, 12, 13, 14, 15, 16]   # must match extract_landmarks.py
TARGET_FPS = 25.0


def resample(frames, times, fps=TARGET_FPS):
    """Pick the frames closest to a regular 25 fps grid (webcam timing is irregular)."""
    t = np.asarray(times, dtype=np.float64)
    t = t - t[0]
    n = max(int(t[-1] * fps) + 1, 1)
    idx = np.clip(np.searchsorted(t, np.arange(n) / fps), 0, len(t) - 1)
    return [frames[i] for i in idx]


# def read_video(path):
#     cap = cv2.VideoCapture(str(path))
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     if not fps or fps != fps or fps <= 0:
#         fps = TARGET_FPS
#     frames, times, i = [], [], 0
#     while True:
#         ok, fr = cap.read()
#         if not ok:
#             break
#         frames.append(fr)
#         times.append(i / fps)
#         i += 1
#     cap.release()
#     return frames, times
def read_video(path):
    """Read all frames + timestamps (seconds). Uses per-frame timestamps when they look sane
    (browser webcam recordings often have bogus fps metadata), else falls back to index / fps."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, ts = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    n = len(frames)
    if n == 0:
        return [], []
    t = np.asarray(ts, dtype=np.float64)
    if n > 1 and np.all(np.diff(t) > 0) and 3.0 <= (n - 1) / max(t[-1] - t[0], 1e-6) <= 120.0:
        return frames, list(t)
    if not fps or fps != fps or not (3.0 <= fps <= 120.0):
        fps = 30.0
    return frames, [i / fps for i in range(n)]

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (0, 1), (0, 2)]   # indices into the 7 kept body points


class LandmarkExtractor:
    """Persistent MediaPipe trackers. Same per-frame logic and slot convention as extract_landmarks.py
    (do NOT change one without the other). Frames must be UN-mirrored, like the training videos."""

    def __init__(self):
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                           min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hr, pr = self.hands.process(rgb), self.pose.process(rgb)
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
        pose = np.zeros((7, 4), np.float32)
        ok = 0
        if pr.pose_landmarks:
            lms = pr.pose_landmarks.landmark
            pose = np.array([[lms[i].x, lms[i].y, lms[i].z, lms[i].visibility] for i in POSE_IDX], np.float32)
            ok = 1
        return hand, present, pose, ok

    def close(self):
        self.hands.close()
        self.pose.close()


def landmarks_from_frames(frames):
    ex = LandmarkExtractor()
    out = [ex.process(f) for f in frames]
    ex.close()
    return {"hands": np.stack([o[0] for o in out]), "hand_present": np.stack([o[1] for o in out]),
            "pose": np.stack([o[2] for o in out]), "pose_present": np.array([o[3] for o in out], np.uint8)}


def draw_skeleton(canvas, hand, present, pose, pose_ok):
    """Draw the landmarks the model actually receives onto `canvas` (in place)."""
    h, w = canvas.shape[:2]
    pt = lambda p: (int(p[0] * w), int(p[1] * h))
    if pose_ok:
        for i, j in POSE_EDGES:
            cv2.line(canvas, pt(pose[i]), pt(pose[j]), (255, 255, 255), 2)
        for q in pose:
            cv2.circle(canvas, pt(q), 5, (255, 255, 255), -1)
    for k, col in enumerate(((255, 160, 0), (0, 160, 255))):
        if present[k]:
            P = hand[k]
            for i, j in HAND_EDGES:
                cv2.line(canvas, pt(P[i]), pt(P[j]), col, 2)
            for q in P:
                cv2.circle(canvas, pt(q), 3, (0, 255, 0), -1)
    return canvas


def render_skeleton(raw, size, flip=True):
    """Yield black-background frames showing ONLY the landmarks (what the model 'sees')."""
    w, h = size
    for t in range(len(raw["hands"])):
        c = np.zeros((h, w, 3), np.uint8)
        draw_skeleton(c, raw["hands"][t], raw["hand_present"][t], raw["pose"][t], raw["pose_present"][t])
        yield cv2.flip(c, 1) if flip else c