# ============================================================
# File: python/reporting.py
# Experiment: common (shared by exp2-exp6)
# Description: Accuracy summaries, comparison with Zhang's tables, paired win counts
# Reference: Zhang (2017) Tables 8.1-8.3, 9.1; decisions H4, H5, H6
# ============================================================
# Pure functions only: no I/O, no RNG, numpy + standard library only.
# Mirrors R/reporting.R (same function names, arguments and columns). Tables are
# column-oriented dicts (str -> list | np.ndarray), the Python stand-in for an R
# data.frame per the repo convention.

import math
from collections.abc import Mapping, Sequence

import numpy as np


def _z_score(diff: np.ndarray, se_comb: np.ndarray) -> np.ndarray:
    """Z-score with the SE_comb == 0 rule shared by H5 and H6.

    SE_comb == 0 -> z = 0 if Diff == 0, otherwise +inf / -inf (sign of Diff).
    """
    diff = np.asarray(diff, dtype=float)
    se_comb = np.asarray(se_comb, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = diff / se_comb
    return np.where(se_comb == 0, np.where(diff == 0, 0.0, np.copysign(np.inf, diff)), z)


def _within_2se(z: np.ndarray) -> np.ndarray:
    """Inclusive |z| <= 2 check.

    The 1e-9 slack keeps the boundary inclusive under floating point (e.g.
    (0.950 - 0.940) / 0.005 evaluates to 2.0000000000000018); it never changes
    a result away from the boundary.
    """
    return np.abs(np.asarray(z, dtype=float)) <= 2 + 1e-9


def summarize_accuracy(
    results: Mapping[str, Sequence[float]], labels: Mapping[str, str]
) -> dict[str, list | np.ndarray]:
    """Mean accuracy and SE per algorithm (Zhang 2017, Tables 8.1-8.3, 9.1 format).

    Decision H4: SE = std(x, ddof=1) / sqrt(n_rep).
    results: column -> per-replication accuracies. labels: Algorithm name -> column.
    Returns columns Algorithm, Accuracy, SE, Replicated ("%.3f ± %.3f").
    """
    missing_cols = [c for c in labels.values() if c not in results]
    if missing_cols:
        raise KeyError(f"columns not found in results: {', '.join(missing_cols)}")

    algorithms: list[str] = []
    acc: list[float] = []
    se: list[float] = []
    for name, col in labels.items():
        x = np.asarray(results[col], dtype=float)
        if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
            raise ValueError(f"column '{col}' must be a finite 1-D array with >= 2 values")
        algorithms.append(name)
        acc.append(float(np.mean(x)))
        se.append(float(np.std(x, ddof=1) / np.sqrt(x.size)))

    return {
        "Algorithm": algorithms,
        "Accuracy": np.array(acc),
        "SE": np.array(se),
        "Replicated": [f"{a:.3f} ± {s:.3f}" for a, s in zip(acc, se)],
    }


def compare_with_zhang(
    summary: Mapping[str, Sequence], zhang: Mapping[str, Sequence]
) -> dict[str, list | np.ndarray]:
    """Compare replicated accuracies with Zhang's reported values.

    Decision H6: Diff = Accuracy - Zhang_Accuracy; SE_comb = sqrt(SE^2 + Zhang_SE^2);
    z = Diff / SE_comb; Within_2SE = |z| <= 2 (inclusive).
    zhang: columns Algorithm, Zhang_Accuracy, Zhang_SE (caller cites the table).
    """
    summary_alg = list(summary["Algorithm"])
    zhang_alg = list(zhang["Algorithm"])
    missing_alg = [a for a in zhang_alg if a not in summary_alg]
    if missing_alg:
        raise KeyError(f"Zhang algorithms not found in summary: {', '.join(missing_alg)}")

    idx = [summary_alg.index(a) for a in zhang_alg]
    acc = np.asarray(summary["Accuracy"], dtype=float)[idx]
    se = np.asarray(summary["SE"], dtype=float)[idx]
    z_acc = np.asarray(zhang["Zhang_Accuracy"], dtype=float)
    z_se = np.asarray(zhang["Zhang_SE"], dtype=float)
    diff = acc - z_acc
    se_comb = np.sqrt(se**2 + z_se**2)
    z = _z_score(diff, se_comb)

    return {
        "Algorithm": zhang_alg,
        "Accuracy": acc,
        "SE": se,
        "Zhang_Accuracy": z_acc,
        "Zhang_SE": z_se,
        "Diff": diff,
        "SE_comb": se_comb,
        "z": z,
        "Within_2SE": _within_2se(z),
    }


def paired_wins(a: Sequence[float], b: Sequence[float], tol: float = 1e-12) -> dict[str, int]:
    """Paired per-replication comparison, FR (a) vs Euclidean (b).

    Decision H5: fr_wins: a - b > tol; ties: |a - b| <= tol; eu_wins: b - a > tol.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of the same length")
    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("a and b must be finite")
    d = a_arr - b_arr
    n = int(a_arr.size)
    fr_wins = int(np.sum(d > tol))
    ties = int(np.sum(np.abs(d) <= tol))
    eu_wins = int(np.sum(-d > tol))
    if fr_wins + ties + eu_wins != n:
        raise ValueError("fr_wins + ties + eu_wins != n")
    return {"n": n, "fr_wins": fr_wins, "ties": ties, "eu_wins": eu_wins}


def compare_wins_with_zhang(
    fr_wins: int, n: int, zhang_wins: int, zhang_n: int = 100
) -> dict[str, float | bool]:
    """Compare the FR win rate with Zhang's reported win count.

    Decision H5: p = fr_wins / n, p_Z = zhang_wins / zhang_n;
    SE_comb = sqrt(p(1-p)/n + p_Z(1-p_Z)/zhang_n); same SE_comb == 0 rule as H6.
    """
    if not (n > 0 and zhang_n > 0 and 0 <= fr_wins <= n and 0 <= zhang_wins <= zhang_n):
        raise ValueError("need n, zhang_n > 0, 0 <= fr_wins <= n, 0 <= zhang_wins <= zhang_n")
    p = fr_wins / n
    p_z = zhang_wins / zhang_n
    diff = p - p_z
    se_comb = math.sqrt(p * (1 - p) / n + p_z * (1 - p_z) / zhang_n)
    z = float(_z_score(diff, se_comb))
    return {
        "p": p,
        "p_Z": p_z,
        "Diff": diff,
        "SE_comb": se_comb,
        "z": z,
        "Within_2SE": bool(_within_2se(z)),
    }
