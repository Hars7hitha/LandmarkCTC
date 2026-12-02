import numpy as np

SHAPE, DYN, CTX, VIS = slice(0, 126), slice(126, 258), slice(258, 285), slice(285, 287)
N_FEAT = 287


def load_raw(path):
    d = np.load(path)
    return {k: d[k] for k in ("hands", "hand_present", "pose", "pose_present")}
def speed_raw(raw, factor):
    """Deterministic time-warp: factor > 1 = faster (fewer frames), < 1 = slower. Nearest-frame resampling."""
    T = len(raw["hands"])
    Tn = max(8, int(round(T / factor)))
    src = np.clip(np.round(np.linspace(0, T - 1, Tn)).astype(int), 0, T - 1)
    return {k: v[src] for k, v in raw.items()}

def trim(raw, margin=5):
    """Cut leading/trailing frames where no hand is visible (signer at rest)."""
    any_h = raw["hand_present"].sum(1) > 0
    if not any_h.any():
        return raw
    idx = np.where(any_h)[0]
    a, b = max(0, idx[0] - margin), min(len(any_h), idx[-1] + margin + 1)
    return {k: v[a:b] for k, v in raw.items()}


def fill_gaps(raw, max_gap=3):
    """Linearly interpolate hand dropouts of at most max_gap frames."""
    hands, pres = raw["hands"].copy(), raw["hand_present"].copy()
    T = len(hands)
    for h in range(2):
        p, t = pres[:, h].copy(), 0
        while t < T:
            if p[t] == 0:
                s = t
                while t < T and p[t] == 0:
                    t += 1
                e = t
                if s > 0 and e < T and (e - s) <= max_gap:
                    for i in range(s, e):
                        w = (i - s + 1) / (e - s + 1)
                        hands[i, h] = (1 - w) * hands[s - 1, h] + w * hands[e, h]
                        pres[i, h] = 1
            else:
                t += 1
    return {**raw, "hands": hands, "hand_present": pres}


def build_features(raw, norm="none"):
    """norm: 'none' | 'ctx' (subtract per-video mean of body context) | 'all' (also per-video mean handshape)."""
    raw = fill_gaps(trim(raw))
    H = raw["hands"].astype(np.float32)               # (T,2,21,3)
    P = raw["hand_present"].astype(np.float32)        # (T,2)
    Q = raw["pose"][..., :3].astype(np.float32)       # (T,7,3): nose, Lsh, Rsh, Lel, Rel, Lwr, Rwr
    T = len(H)

    # SHAPE: wrist-centred, palm-scaled
    scale = np.maximum(np.linalg.norm(H[:, :, 9] - H[:, :, 0], axis=-1), 1e-4)
    S = ((H - H[:, :, 0:1]) / scale[:, :, None, None]) * P[:, :, None, None]
    S = S.reshape(T, 126)

    # CTX: origin at shoulder midpoint, unit = shoulder width
    mid = (Q[:, 1] + Q[:, 2]) / 2
    width = np.maximum(np.linalg.norm(Q[:, 1, :2] - Q[:, 2, :2], axis=-1), 1e-3)
    Qn = (Q - mid[:, None, :]) / width[:, None, None]
    wr_off = Qn[:, [5, 6], :] - Qn[:, [0], :]
    C = np.concatenate([Qn.reshape(T, 21), wr_off.reshape(T, 6)], 1)

    # DYN: change of SHAPE (only where the hand is visible in both frames) + wrist motion
    dS = np.zeros_like(S)
    if T > 1:
        both = P[1:] * P[:-1]
        dS[1:] = ((S[1:] - S[:-1]).reshape(T - 1, 2, 63) * both[:, :, None]).reshape(T - 1, 126)
    dW = np.zeros((T, 6), np.float32)
    if T > 1:
        dW[1:] = (Qn[1:, [5, 6], :] - Qn[:-1, [5, 6], :]).reshape(T - 1, 6)
    D = np.concatenate([dS, dW], 1)

        # per-video mean removal (like cepstral mean normalisation in speech): cancels signer-specific
    # posture / camera offsets. D is already a difference, so it is untouched.
    if norm in ("ctx", "all"):
        C = C - C.mean(0, keepdims=True)
    if norm == "all":
        S = S.copy()
        for h in range(2):
            m = P[:, h] > 0
            if m.any():
                S[m, h * 63:(h + 1) * 63] -= S[m, h * 63:(h + 1) * 63].mean(0)

    return np.concatenate([S, D, C, P], 1).astype(np.float32)


def mirror_raw(raw):
    """Left-right mirror: flip x, swap left/right hand slots and left/right body points."""
    H, Q, P = raw["hands"].copy(), raw["pose"].copy(), raw["hand_present"].copy()
    H[..., 0] = (1 - H[..., 0]) * P[:, :, None]          # keep absent (zero) hands at zero
    Q[..., 0] = 1 - Q[..., 0]
    return {"hands": H[:, ::-1].copy(), "hand_present": P[:, ::-1].copy(),
            "pose": Q[:, [0, 2, 1, 4, 3, 6, 5]].copy(), "pose_present": raw["pose_present"].copy()}


def augment_raw(raw, rng, strong=False, mirror_p=0.0):
    """strong=True: speed 0.6-1.5x, rotation +-15 deg, scale +-15%, more jitter, more hand dropout."""
    if mirror_p > 0 and rng.random() < mirror_p:
        raw = mirror_raw(raw)
    H, Q = raw["hands"].copy(), raw["pose"].copy()
    P, PP = raw["hand_present"].copy(), raw["pose_present"].copy()
    T = len(H)
    sp, rot, scl, jit, drop = ((0.6, 1.5), 15, 0.15, 0.005, 0.5) if strong else ((0.8, 1.2), 10, 0.10, 0.003, 0.3)

    f = rng.uniform(*sp)
    Tn = max(8, int(round(T / f)))
    src = np.clip(np.round(np.linspace(0, T - 1, Tn)).astype(int), 0, T - 1)
    H, Q, P, PP = H[src], Q[src], P[src], PP[src]
    T = Tn

    ang, sc = np.deg2rad(rng.uniform(-rot, rot)), rng.uniform(1 - scl, 1 + scl)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32) * sc
    for A in (H, Q):
        A[..., :2] = (A[..., :2] - 0.5) @ R.T + 0.5

    H[..., :2] += rng.normal(0, jit, H[..., :2].shape).astype(np.float32) * P[:, :, None, None]
    Q[..., :2] += rng.normal(0, jit, Q[..., :2].shape).astype(np.float32)

    if rng.random() < drop and T > 20:
        h, L = rng.integers(0, 2), rng.integers(5, 16)
        s0 = rng.integers(0, T - L)
        P[s0:s0 + L, h] = 0
        H[s0:s0 + L, h] = 0
    return {"hands": H, "hand_present": P, "pose": Q, "pose_present": PP}

def time_mask(x, rng, n=2, max_len=8):
    x = x.copy()
    for _ in range(n):
        L = int(rng.integers(0, max_len + 1))
        if L and len(x) > L + 1:
            s = int(rng.integers(0, len(x) - L))
            x[s:s + L] = 0
    return x