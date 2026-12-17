import gzip

import numpy as np

from src.vision.data import read_idx, train_val_split
from src.vision.evaluation import (coverage_curve, ece, fit_temperature, nll, softmax,
                                   threshold_for_accuracy)


def test_read_idx_parses_header_and_shape():
    imgs = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = bytes([0, 0, 8, 3]) + b"".join(int(n).to_bytes(4, "big") for n in imgs.shape)
    out = read_idx(header + imgs.tobytes())
    assert out.shape == (2, 3, 4) and (out == imgs).all()


def test_split_is_stratified_and_disjoint():
    y = np.repeat(np.arange(10), 100)
    x = np.arange(1000)
    xtr, ytr, xva, yva = train_val_split(x, y, 200)
    assert len(xva) == 200 and np.bincount(yva).tolist() == [20] * 10
    assert not set(xtr) & set(xva)


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(1), 1) and np.allclose(p[1], 1 / 3)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    logits = rng.normal(0, 1, (2000, 3))
    logits[np.arange(2000), y] += 1.0
    logits *= 5  # make the model overconfident
    T = fit_temperature(logits, y)
    assert T > 1.5
    assert nll(logits, y, T) < nll(logits, y, 1.0)
    assert ece(softmax(logits, T), y) < ece(softmax(logits), y)


def test_threshold_and_coverage():
    probs = np.array([[0.99, 0.01], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([0, 0, 1, 0])
    thr = threshold_for_accuracy(probs, y, 1.0)
    assert thr == 0.9  # only the two most confident are all correct
    rows = coverage_curve(probs, y, [0.0, 0.9])
    assert rows[1]["auto_tagged_share"] == 0.5 and rows[1]["accuracy_auto_tagged"] == 1.0
