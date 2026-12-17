"""Calibration, temperature scaling and confidence-based auto-tagging."""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, y, T=1.0):
    p = softmax(logits, T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits, y):
    """One number T that makes probabilities honest (Guo et al., 2017)."""
    res = minimize_scalar(lambda t: nll(logits, y, t), bounds=(0.05, 10), method="bounded")
    return float(res.x)


def ece(probs, y, bins=15):
    """Expected calibration error: gap between confidence and accuracy."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def coverage_curve(probs, y, thresholds):
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"threshold": float(t), "auto_tagged_share": float(m.mean()),
                     "accuracy_auto_tagged": float(correct[m].mean()) if m.any() else np.nan,
                     "sent_to_review_share": float(1 - m.mean())})
    return rows


def threshold_for_accuracy(probs, y, target):
    """Lowest confidence threshold whose auto-tagged items reach the target accuracy."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    order = np.argsort(-conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(acc >= target)
    if len(ok) == 0:
        return 1.0
    return float(conf[order][ok.max()])
