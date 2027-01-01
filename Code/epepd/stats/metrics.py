"""Classification and probabilistic metrics with optional observation weights.

Implemented directly (rather than through scikit-learn) so that the vertex-bootstrap weights of
dyadic data can be applied consistently; the unweighted results are checked against scikit-learn in
the test suite.
"""
from __future__ import annotations

import numpy as np


def roc_auc(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted area under the ROC curve (probability that a positive outranks a negative; ties 1/2)."""
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    w = np.ones_like(s) if w is None else np.asarray(w, float)
    m = np.isfinite(s) & (w > 0)
    y, s, w = y[m], s[m], w[m]
    wp, wn = w[y].sum(), w[~y].sum()
    if wp == 0 or wn == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    total = 0.0
    neg_below = 0.0
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        wp_tie = w[i:j][y[i:j]].sum()
        wn_tie = w[i:j][~y[i:j]].sum()
        total += wp_tie * (neg_below + 0.5 * wn_tie)
        neg_below += wn_tie
        i = j
    return float(total / (wp * wn))


def roc_curve(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted ROC curve: false- and true-positive rates at every distinct threshold (from the
    highest score down), starting at (0, 0) and ending at (1, 1)."""
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    w = np.ones_like(s) if w is None else np.asarray(w, float)
    m = np.isfinite(s) & (w > 0)
    y, s, w = y[m], s[m], w[m]
    if w[y].sum() == 0 or w[~y].sum() == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    distinct = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(w * y)[distinct] / w[y].sum()
    fp = np.cumsum(w * ~y)[distinct] / w[~y].sum()
    return np.r_[0.0, fp], np.r_[0.0, tp]


def average_precision(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted average precision (area under the precision-recall curve, step interpolation)."""
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    w = np.ones_like(s) if w is None else np.asarray(w, float)
    m = np.isfinite(s) & (w > 0)
    y, s, w = y[m], s[m], w[m]
    if w[y].sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    # group ties: precision/recall evaluated at distinct thresholds
    distinct = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(w * y)[distinct]
    fp = np.cumsum(w * ~y)[distinct]
    recall = tp / tp[-1]
    precision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def balanced_accuracy(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    y = np.asarray(y, bool)
    yhat = np.asarray(yhat, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tpr = np.sum(w * (y & yhat)) / np.sum(w * y) if np.sum(w * y) > 0 else np.nan
    tnr = np.sum(w * (~y & ~yhat)) / np.sum(w * ~y) if np.sum(w * ~y) > 0 else np.nan
    return float(0.5 * (tpr + tnr))


def brier(y: np.ndarray, prob: np.ndarray, w: np.ndarray | None = None) -> float:
    y = np.asarray(y, float)
    p = np.asarray(prob, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    m = np.isfinite(p)
    return float(np.sum(w[m] * (p[m] - y[m]) ** 2) / np.sum(w[m]))


def mae(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    m = np.isfinite(y) & np.isfinite(yhat)
    return float(np.sum(w[m] * np.abs(y[m] - yhat[m])) / np.sum(w[m]))


def rmse(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    m = np.isfinite(y) & np.isfinite(yhat)
    return float(np.sqrt(np.sum(w[m] * (y[m] - yhat[m]) ** 2) / np.sum(w[m])))
