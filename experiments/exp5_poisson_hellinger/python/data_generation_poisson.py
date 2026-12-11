# ============================================================
# File: python/data_generation_poisson.py
# Experiment: exp5_poisson_hellinger
# Description: Poisson data generation and empirical probability matrix (Zhang Ch.7, Ch.9)
# Reference: Zhang (2017) Ch.7; Sec. 9.1, p. 48-49
# ============================================================

from collections.abc import Sequence

import numpy as np


def generate_dataset_poisson(
    lambda_list: Sequence[float],
    t: int = 100,
    n: int = 30,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate one Monte Carlo dataset of k*t empirical Poisson distributions.

    For each cluster j and each of its t distributions, draws n values from
    Poisson(lambda_j). Decision H3: each distribution becomes one row of the
    probability matrix P, columns = integers 0..M with M = maximum value observed
    in the replication, value = count / n (empirical pmf; rows sum to 1).
    Returns {"P": (k*t, M+1) array, "cluster": labels 1..k (1-indexed, as R),
    "lambda_hat": sample means, informative only}. Zhang (2017) Ch.7; Sec. 9.1.
    """
    if rng is None:
        raise ValueError("generate_dataset_poisson: rng is required (pass a seeded np.random.Generator)")
    k = len(lambda_list)
    assert k >= 1 and all(lam > 0 for lam in lambda_list)
    assert t > 1 and n > 1

    samples = np.empty((k * t, n), dtype=np.int64)
    cluster = np.empty(k * t, dtype=int)
    idx = 0
    for j in range(k):
        for _ in range(t):
            samples[idx] = rng.poisson(lambda_list[j], size=n)
            cluster[idx] = j + 1          # 1-indexed to match R
            idx += 1

    M = int(samples.max())
    P = np.vstack([np.bincount(row, minlength=M + 1) for row in samples]) / n
    return {"P": P, "cluster": cluster, "lambda_hat": samples.mean(axis=1)}
