import numpy as np


def edit_distance(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[len(hyp)]


def corpus_wer(refs, hyps):
    errs = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    return 100.0 * errs / max(sum(len(r) for r in refs), 1)


def sentence_acc(refs, hyps):
    return 100.0 * float(np.mean([r == h for r, h in zip(refs, hyps)])) if refs else 0.0


def ctc_greedy(ids, length, inv):
    """Collapse repeats, drop blanks (id 0)."""
    words, prev = [], -1
    for t in ids[:length]:
        if t != prev and t != 0:
            words.append(inv[int(t)])
        prev = t
    return words

def margins(nll):
    """Gap between the best and second-best sentence score. Bigger = the system is more sure."""
    srt = np.sort(nll, axis=1)
    return srt[:, 1] - srt[:, 0]


def selective_table(nll, ref_ids, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Answer only the most confident videos: rows of (coverage, margin threshold, accuracy on answered)."""
    m = margins(nll)
    correct = np.array([p == r for p, r in zip(nll.argmin(1), ref_ids)])
    order = np.argsort(-m)
    rows = []
    for c in coverages:
        k = max(1, int(round(c * len(m))))
        keep = order[:k]
        rows.append((c, float(m[keep].min()), 100.0 * float(correct[keep].mean())))
    return rows


def accuracy_at_margin(nll, ref_ids, thr):
    m = margins(nll)
    keep = m >= thr
    if not keep.any():
        return 0.0, 0.0
    correct = np.array([p == r for p, r in zip(nll.argmin(1), ref_ids)])
    return float(keep.mean()), 100.0 * float(correct[keep].mean())