# ============================================================
# File: python/data_generation.py
# Experiment: exp3_clustering_univariate_k3
# Description: Data generation pipeline (Zhang Ch.7); q-Gaussian sampler
#              (phase 1b extension, not a replication of Zhang 2017)
# Reference: Zhang (2017) Ch.7; Thistleton et al. (2007) generalized Box-Muller
# ============================================================

import math

import numpy as np

FAMILIES = ("normal", "qgauss")


# --- q-Gaussian sampler (phase 1b extension, not a replication) ---------------

def qgauss_sig_from_sd(sd: float | np.ndarray, q: float) -> float | np.ndarray:
    """Variance-matched q-Gaussian scale (decision E3).

    The q-Gaussian with scale sig has Var = sig^2 (3 - q) / (5 - 3q) (finite only for
    q < 5/3), so the scale that gives standard deviation sd is
    sig = sd * sqrt((5 - 3q) / (3 - q)). Same validations as R qgauss_sig_from_sd().
    """
    if isinstance(q, bool) or not isinstance(q, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(q)):
        raise ValueError("q must be a finite scalar")
    if q == 1:
        raise ValueError('q = 1 is the Gaussian: use family = "normal"')
    if q >= 5 / 3:
        raise ValueError("q must be < 5/3 (the variance is infinite for q >= 5/3)")
    sd_arr = np.asarray(sd, dtype=float)
    if not (np.all(np.isfinite(sd_arr)) and np.all(sd_arr > 0)):
        raise ValueError("sd must be finite and > 0")
    return sd * math.sqrt((5 - 3 * q) / (3 - q))


def sample_qgauss(n: int, q: float, mu: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """n draws from the q-Gaussian with location mu and standard deviation sd (decisions E2, E3).

    Port of qGaussian::rqgauss(meth = "Box-Muller") (R package qGaussian 0.1.8):
    Thistleton et al. (2007), generalized Box-Muller, with
    qg = (1 + q) / (3 - q), ln_q(u) = (u^(1 - qg) - 1) / (1 - qg) and
    x = mu + sig * sqrt(|2 ln_qg(u1)|) * sin(2 pi u2). sig is a scale, not the SD:
    Var = sig^2 (3 - q) / (5 - 3q). Draws come only from rng.
    """
    sig = qgauss_sig_from_sd(sd, q)
    qg  = (1 + q) / (3 - q)
    u   = rng.random((n, 2))
    u1  = 1.0 - u[:, 0]          # in (0, 1]: avoids ln_q(0)
    u2  = u[:, 1]
    lnq = (u1 ** (1 - qg) - 1) / (1 - qg)
    return mu + sig * np.sqrt(np.abs(2 * lnq)) * np.sin(2 * np.pi * u2)


# --- Dataset ----------------------------------------------------------------

def generate_dataset(
    mu_list: list[float],
    sigma_list: list[float],
    t: int = 100,
    n: int = 30,
    rng: np.random.Generator | None = None,
    family: str = "normal",
    q: float | None = None,
) -> dict[str, np.ndarray]:
    """Generate one Monte Carlo dataset: K*t estimated (mu_hat, sigma_hat) pairs.

    For each cluster k, draws t samples of size n from N(mu_k, sigma_k^2)
    (family="normal", default) or from the q-Gaussian with mean mu_k and standard
    deviation sigma_k (family="qgauss", phase 1b extension), estimates (mean, std)
    per sample, returns a dict of arrays. sigma_list is always the true standard
    deviation (decision E3). Zhang (2017) Ch.7
    """
    if rng is None:
        raise ValueError("generate_dataset: rng is required (pass a seeded np.random.Generator)")
    k = len(mu_list)
    assert len(sigma_list) == k
    assert all(s > 0 for s in sigma_list)
    assert t > 1 and n > 1
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if family == "qgauss":
        if q is None:
            raise ValueError('q is required when family = "qgauss"')
        qgauss_sig_from_sd(1.0, q)   # validates q before any draw (no RNG use)

    mu_hat_arr    = np.empty(k * t)
    sigma_hat_arr = np.empty(k * t)
    cluster_arr   = np.empty(k * t, dtype=int)

    idx = 0
    for j in range(k):
        for _ in range(t):
            if family == "normal":
                samp = rng.normal(mu_list[j], sigma_list[j], size=n)
            else:
                samp = sample_qgauss(n, q, mu_list[j], sigma_list[j], rng)
            mu_hat_arr[idx]     = np.mean(samp)
            sigma_hat_arr[idx]  = np.std(samp, ddof=1)
            cluster_arr[idx]    = j + 1          # 1-indexed to match R
            idx += 1

    return {"mu_hat": mu_hat_arr, "sigma_hat": sigma_hat_arr, "cluster": cluster_arr}
