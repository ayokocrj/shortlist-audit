"""Equal-weight vote, candidate pool filtering, and paired candidate bootstrap.

Adapted under the MIT License from Vela-Research/rule-forest-icaif
(commit 6fcedcc92f11a8e138947476d21845603ec89817: pool.py, vote.py, metrics.py).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.model_selection import StratifiedKFold

from .io import FoldRule

PRECISION_FLOOR = 0.02001
SIMILARITIES = ("hamming", "jaccard", "cosine", "none")


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall, and F0.5 from confusion counts (0 when undefined)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f05 = 0.0 if p + r == 0 else 1.25 * p * r / (0.25 * p + r)
    return p, r, f05


def _row_counts(A: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = y == 1
    tp = (A[:, pos] == 1).sum(1)
    fp = (A[:, ~pos] == 1).sum(1)
    return tp, fp, int(pos.sum()) - tp


def _row_precision(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    tp, fp, _ = _row_counts(A, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)


def _row_f05(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    tp, fp, fn = _row_counts(A, y)
    return np.array([prf(int(a), int(b), int(c))[2] for a, b, c in zip(tp, fp, fn)])


def candidate_pool(
    X: np.ndarray,
    y: np.ndarray,
    founders: np.ndarray,
    similarity: str = "hamming",
    threshold: float = 0.15,
    floor: float = PRECISION_FLOOR,
) -> list[int]:
    """Filter questions on training candidates only (precision floor + near-duplicate removal)."""
    if similarity not in SIMILARITIES:
        raise ValueError(f"similarity must be one of {SIMILARITIES}")
    A, yt = X[:, founders], y[founders]
    prec = _row_precision(A, yt)
    ever_yes = A.sum(1) > 0
    keep = [q for q in range(len(X)) if prec[q] >= floor and ever_yes[q]]
    if similarity == "none" or len(keep) < 2:
        return keep

    K = A[keep].astype(np.int32)
    p = prec[keep]
    removed: set[int] = set()
    if similarity in ("hamming", "jaccard"):
        Kf = K.astype(np.float64)
        both = Kf @ Kf.T
        s = Kf.sum(1)
        if similarity == "hamming":
            diff = np.rint(s[:, None] + s[None, :] - 2.0 * both).astype(np.int64)
            near = (diff / K.shape[1]) < threshold
        else:
            either = s[:, None] + s[None, :] - both
            near = (both / either) > threshold
        for i, j in zip(*np.triu_indices(len(keep), 1)):
            if near[i, j]:
                removed.add(keep[i] if p[i] < p[j] else keep[j])
    else:
        labels = fcluster(linkage(pdist(K, "cosine"), "average"), t=1 - threshold, criterion="distance")
        for lab in np.unique(labels):
            members = np.where(labels == lab)[0]
            best = members[int(np.argmax(p[members]))]
            removed |= {keep[m] for m in members if m != best}
    return [q for q in keep if q not in removed]


def _f05_grid(tp: np.ndarray, fp: np.ndarray, n_pos: int) -> np.ndarray:
    tp = np.asarray(tp)
    zero = np.zeros(tp.shape, dtype=float)
    p = np.divide(tp, tp + fp, out=zero.copy(), where=(tp + fp) > 0)
    r = tp / n_pos if n_pos > 0 else zero.copy()
    return np.divide(1.25 * p * r, 0.25 * p + r, out=zero.copy(), where=(p + r) != 0)


def _tune_nt(A: np.ndarray, y: np.ndarray, inner_splits: int, seed: int) -> tuple[int, int]:
    """Select (N, T) maximising mean inner-fold F0.5 (ties keep smallest N, then smallest T)."""
    Q = len(A)
    S = np.cumsum(A, axis=0, dtype=np.int64)
    t = np.arange(1, Q + 1)
    folds = StratifiedKFold(inner_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    scores = []
    for _, val in folds:
        Sv, yv = S[:, val], y[val]
        tp = np.zeros((Q, Q), dtype=np.int64)
        fp = np.zeros((Q, Q), dtype=np.int64)
        for n in range(Q):
            tp[n] = np.bincount(Sv[n, yv == 1], minlength=Q + 1)[::-1].cumsum()[::-1][t]
            fp[n] = np.bincount(Sv[n, yv == 0], minlength=Q + 1)[::-1].cumsum()[::-1][t]
        scores.append(_f05_grid(tp, fp, int((yv == 1).sum())))
    mean = np.mean(np.stack(scores, axis=-1), axis=-1)
    best = int(np.argmax(mean))
    return best // Q + 1, best % Q + 1


def nested_cv_vote(
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 10,
    n_splits: int = 10,
    inner_splits: int = 10,
    similarity: str = "hamming",
    threshold: float = 0.15,
    floor: float = PRECISION_FLOOR,
) -> tuple[np.ndarray, list[FoldRule]]:
    """Run nested cross-validation for the equal-weight vote and return (pred (R, F), fold rules)."""
    n_cand = len(y)
    M = np.full((n_repeats, n_cand), -1, dtype=np.int8)
    rules: list[FoldRule] = []

    for rep in range(1, n_repeats + 1):
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=42 + rep - 1)
        for k, (tr, te) in enumerate(skf.split(np.zeros(n_cand), y), start=1):
            rows = candidate_pool(X, y, tr, similarity=similarity, threshold=threshold, floor=floor)
            if not rows:
                raise ValueError("No question passed the precision floor on a training fold.")
            A, yt = X[rows][:, tr], y[tr]
            order = np.argsort(-_row_f05(A, yt), kind="stable")
            N, T = _tune_nt(A[order], yt, inner_splits, k + rep)
            sel = [rows[idx] for idx in order[:N]]
            pred = (X[sel][:, te].sum(0) >= T).astype(np.int8)
            M[rep - 1, te] = pred
            rules.append(FoldRule(N=N, T=T, selected=sel))

    return M, rules


def pooled_stat(M: np.ndarray, y: np.ndarray, w: np.ndarray, metric: str = "f05") -> float:
    """Pooled precision, recall, or F0.5 per repeat, averaged over repeats, with candidate weights w."""
    M2 = np.atleast_2d(M)
    pos = y == 1
    tp = ((M2 == 1) & pos) @ w
    fp = ((M2 == 1) & ~pos) @ w
    fn = ((M2 == 0) & pos) @ w
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    if metric == "precision":
        v = p
    elif metric == "recall":
        v = r
    elif metric == "f05":
        d = 0.25 * p + r
        v = np.divide(1.25 * p * r, d, out=np.zeros_like(d), where=d > 0)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    return float(v.mean())


def paired_bootstrap(
    A: np.ndarray,
    B: np.ndarray,
    y: np.ndarray,
    metric: str = "f05",
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict:
    """Difference stat(A) - stat(B), 95% percentile interval, and two-sided p via paired bootstrap."""
    rng = np.random.RandomState(seed)
    n = len(y)
    one = np.ones(n, dtype=float)
    a = pooled_stat(A, y, one, metric)
    b = pooled_stat(B, y, one, metric)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        w = np.bincount(rng.randint(0, n, n), minlength=n).astype(float)
        diffs[i] = pooled_stat(A, y, w, metric) - pooled_stat(B, y, w, metric)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_val = min(1.0, 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean())))
    return {
        "metric": metric,
        "a": a,
        "b": b,
        "delta": a - b,
        "ci95": (float(lo), float(hi)),
        "p": p_val,
        "n": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
