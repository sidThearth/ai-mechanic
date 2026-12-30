"""Significance statistics for paper v3 (NumPy/SciPy only).

The unit of replication is the machine-id (16 in v3), not the clip:
clips from one machine are not independent evidence about other
machines. Mean-AUC confidence intervals therefore bootstrap over
machine-ids, and model comparisons are paired per machine-id
(Wilcoxon signed-rank + sign test + bootstrap CI of the mean
difference), with Holm correction across the comparison family.
Per-machine-id AUC intervals bootstrap test clips stratified by label.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10_000,
                      seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for the mean of `values`."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "n": int(len(values)), "n_boot": n_boot}


def paired_comparison(aucs_a: np.ndarray, aucs_b: np.ndarray,
                      n_boot: int = 10_000, seed: int = 42) -> dict:
    """Paired per-machine-id comparison: is A better than B?

    Returns mean difference (A - B) with bootstrap CI, Wilcoxon
    signed-rank p (two-sided), and the exact sign-test p.
    """
    a, b = np.asarray(aucs_a, float), np.asarray(aucs_b, float)
    diffs = a - b
    out = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
    out["mean_diff"] = out.pop("mean")
    out["per_id_diff"] = [float(x) for x in diffs]
    out["wins"] = int((diffs > 0).sum())
    out["losses"] = int((diffs < 0).sum())
    out["ties"] = int((diffs == 0).sum())
    if np.all(diffs == 0):
        out["wilcoxon_p"] = 1.0
        out["sign_test_p"] = 1.0
    else:
        out["wilcoxon_p"] = float(
            stats.wilcoxon(a, b, alternative="two-sided").pvalue)
        n_decided = out["wins"] + out["losses"]
        out["sign_test_p"] = float(
            stats.binomtest(out["wins"], n_decided, 0.5).pvalue)
    return out


def holm_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, keyed like the input."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running_max = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running_max = max(running_max, (m - rank) * p)
        adjusted[name] = float(min(1.0, running_max))
    return adjusted


def auc_bootstrap_ci(y: np.ndarray, scores: np.ndarray,
                     n_boot: int = 1_000, seed: int = 42) -> dict:
    """Stratified bootstrap CI for one machine-id's ROC AUC."""
    y, scores = np.asarray(y), np.asarray(scores, float)
    pos, neg = scores[y == 1], scores[y == 0]
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        s = np.concatenate([rng.choice(pos, len(pos), replace=True),
                            rng.choice(neg, len(neg), replace=True)])
        yy = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        aucs.append(roc_auc_score(yy, s))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {"roc_auc": float(roc_auc_score(y, scores)),
            "ci95": [float(lo), float(hi)], "n_boot": n_boot}
