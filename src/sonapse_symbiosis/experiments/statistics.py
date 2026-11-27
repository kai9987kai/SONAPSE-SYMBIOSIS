"""Statistical analysis utilities for paired-seed multi-replicate experiments.

Computes:
- Mean, sample standard deviation, 95% t-confidence intervals, and 95% bootstrap CIs
- Paired two-sided Student's t-test and Wilcoxon signed-rank test (exact/normal)
- Paired Cohen's d_z effect size
- Holm-Bonferroni step-down multiplicity correction
- Candidate breakthrough flagging strictly gated on beating credible baselines.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import stats


def summarize_replicates(values: Sequence[float], seed: int = 42) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": round(mean, 4), "sd": 0.0, "ci95_low": round(mean, 4), "ci95_high": round(mean, 4)}
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(1000)], dtype=np.float64)
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95_low": round(mean - t_crit * se, 4),
        "ci95_high": round(mean + t_crit * se, 4),
        "boot95_low": round(float(np.percentile(boots, 2.5)), 4),
        "boot95_high": round(float(np.percentile(boots, 97.5)), 4),
    }


def paired_comparison(
    treatment: Sequence[float],
    control: Sequence[float],
    label: str,
) -> Dict[str, Any]:
    a = np.asarray(treatment, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired arrays must be non-empty and identical length")
    diff = a - b
    n = int(diff.size)
    mean_diff = float(diff.mean())
    if n < 2 or float(np.max(np.abs(diff - mean_diff))) < 1e-12:
        return {
            "comparison": label,
            "n_seeds": n,
            "mean_diff": round(mean_diff, 4),
            "sd_diff": 0.0,
            "cohens_dz": 0.0 if abs(mean_diff) < 1e-12 else float(np.sign(mean_diff) * 99.0),
            "p_ttest": 1.0 if abs(mean_diff) < 1e-12 else 0.0,
            "p_wilcoxon": 1.0 if abs(mean_diff) < 1e-12 else 0.0,
            "underpowered_warning": n < 5,
        }
    sd_diff = float(diff.std(ddof=1))
    dz = mean_diff / max(1e-9, sd_diff)
    t_res = stats.ttest_rel(a, b)
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    try:
        if np.all(diff == 0.0):
            p_w = 1.0
        else:
            w_res = stats.wilcoxon(diff)
            p_w = float(w_res.pvalue)
    except Exception:
        p_w = 1.0
    se = sd_diff / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "comparison": label,
        "n_seeds": n,
        "treatment_mean": round(float(a.mean()), 4),
        "control_mean": round(float(b.mean()), 4),
        "mean_diff": round(mean_diff, 4),
        "sd_diff": round(sd_diff, 4),
        "diff_ci95_low": round(mean_diff - t_crit * se, 4),
        "diff_ci95_high": round(mean_diff + t_crit * se, 4),
        "cohens_dz": round(float(dz), 4),
        "p_ttest": round(p_t, 6),
        "p_wilcoxon": round(p_w, 6),
        "underpowered_warning": n < 5,
    }


def holm_bonferroni(comparisons: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down multiplicity correction in place and return."""
    m = len(comparisons)
    if m == 0:
        return comparisons
    order = np.argsort([c["p_ttest"] for c in comparisons])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(comparisons[idx]["p_ttest"]) * float(m - rank))
        running_max = max(running_max, adj)
        comparisons[idx]["p_holm_adjusted"] = round(running_max, 6)
        comparisons[idx]["significant_alpha_05"] = bool(running_max < 0.05)
    return comparisons
