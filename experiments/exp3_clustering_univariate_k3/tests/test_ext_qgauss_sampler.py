# ============================================================
# File: tests/test_ext_qgauss_sampler.py
# Experiment: exp3_clustering_univariate_k3
# Description: Known-value tests for the q-Gaussian sampler and the family argument
#              of generate_dataset() (mirrors tests/test_ext_qgauss_sampler.R).
#              EXTENSION (phase 1b), not a replication of Zhang (2017).
# Reference: Thistleton et al. (2007) generalized Box-Muller; port of qGaussian 0.1.8;
#            decisions E2 (sampler), E3 (variance-matched scale), E4 (estimators unchanged)
# ============================================================
# Run from any directory: python -I experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.py

import os
import sys
from collections.abc import Callable

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from data_generation import generate_dataset, qgauss_sig_from_sd, sample_qgauss  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

QS = (0.3, 0.7, 1.5)
MU = 1.5
SD = 1.5


def ok(name: str) -> None:
    print("OK:", name)


def fails(fn: Callable[[], object]) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


# Closed form of the q-Gaussian CDF with scale sig:
#   q > 1: Student t with nu = (3 - q) / (q - 1) degrees of freedom, (x - mu) / sig ~ t_nu;
#   q < 1: (x - mu) / (sig * c) = 2B - 1, B ~ Beta(a, a), c^2 = (3 - q) / (1 - q), a = (2 - q) / (1 - q).
def nu_q(q: float) -> float:
    return (3 - q) / (q - 1)


def c_q(q: float) -> float:
    return float(np.sqrt((3 - q) / (1 - q)))


def a_q(q: float) -> float:
    return (2 - q) / (1 - q)


def pq_closed(x: np.ndarray, q: float, mu: float, sig: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if q > 1:
        return stats.t.cdf((x - mu) / sig, nu_q(q))
    return stats.beta.cdf(((x - mu) / (sig * c_q(q)) + 1) / 2, a_q(q), a_q(q))


def main() -> None:
    mu_l = list(SCENARIOS["zhang_t8_2"]["mu_list"])
    sig_l = list(SCENARIOS["zhang_t8_2"]["sigma_list"])
    k = len(mu_l)

    # a) qgauss_sig_from_sd(1, q) known values; errors for q = 1, 5/3, 2 and sd = 0
    sig_known = {0.3: 1.2322818340, 0.7: 1.1228844844, 1.5: 0.5773502692}
    for q in QS:
        got = qgauss_sig_from_sd(1, q)
        print(f"  q = {q:.1f}: qgauss_sig_from_sd(1, q) = {got:.10f} (expected {sig_known[q]:.10f})")
        assert abs(got - sig_known[q]) < 1e-9
    errs = {"q1": fails(lambda: qgauss_sig_from_sd(1, 1)), "q53": fails(lambda: qgauss_sig_from_sd(1, 5 / 3)),
            "q2": fails(lambda: qgauss_sig_from_sd(1, 2)), "sd0": fails(lambda: qgauss_sig_from_sd(0, 0.7))}
    print(f"  errors raised: {errs}")
    assert all(errs.values())
    ok("a) qgauss_sig_from_sd: known values (1e-9); errors for q = 1, q = 5/3, q = 2 and sd = 0")

    # b) variance identity (deterministic), sd = 1.5
    for q in QS:
        sig = qgauss_sig_from_sd(SD, q)
        v = sig**2 * nu_q(q) / (nu_q(q) - 2) if q > 1 else sig**2 * c_q(q) ** 2 / (2 * a_q(q) + 1)
        print(f"  q = {q:.1f}: variance from the closed form = {v:.15f} (|diff| = {abs(v - SD**2):.3e})")
        assert abs(v - SD**2) < 1e-12
    ok("b) variance identity: Var = sd^2 = 2.25 for q = 0.3, 0.7 (scaled Beta) and 1.5 (scaled t), tolerance 1e-12")

    # c) CDF at known values: closed form (scipy.stats.t, scipy.stats.beta)
    x_c = np.array([-0.5, 0.7, 1.5, 2.2, 3.4])
    cdf_known = {
        0.3: np.array([0.1035576083, 0.3201307062, 0.5, 0.6582490231, 0.8822936735]),
        0.7: np.array([0.0984991229, 0.3105218717, 0.5, 0.6670587056, 0.8886058863]),
        1.5: np.array([0.0520440193, 0.2118715443, 0.5, 0.7609628074, 0.9420862868]),
    }
    for q in QS:
        p_cf = pq_closed(x_c, q, MU, qgauss_sig_from_sd(SD, q))
        d = float(np.max(np.abs(p_cf - cdf_known[q])))
        print(f"  q = {q:.1f}: closed = {', '.join(f'{p:.10f}' for p in p_cf)}; max |closed - known| = {d:.3e}")
        assert d < 1e-8
    ok("c) CDF at x = (-0.5, 0.7, 1.5, 2.2, 3.4): closed form (scipy t / beta) matches the known values (1e-8)")

    # d) sampler: 200 000 draws per q, seed 2017; KS against the closed form
    for q in QS:
        sig = qgauss_sig_from_sd(SD, q)
        x = sample_qgauss(200_000, q, MU, SD, np.random.default_rng(2017))
        ks = stats.kstest(x, lambda v, q=q, sig=sig: pq_closed(v, q, MU, sig))
        sd_x = float(np.std(x, ddof=1))
        line = f"  q = {q:.1f}: n = {x.size}, KS D = {ks.statistic:.6f}, p = {ks.pvalue:.4f}, sd(x) = {sd_x:.6f}"
        assert x.size == 200_000 and ks.pvalue > 0.001
        if q < 1:
            line += f", max |x - mu| = {np.max(np.abs(x - MU)):.6f} < sig*c = {sig * c_q(q):.6f}"
            assert np.all(np.abs(x - MU) < sig * c_q(q)) and abs(sd_x / SD - 1) < 0.01
        print(line)
    ok("d) sample_qgauss (seed 2017, 200 000 draws): KS p > 0.001 for each q; q < 1: support and |sd/1.5 - 1| < 0.01")

    # e) reproducibility: same seed (42) twice
    d1 = generate_dataset(mu_l, sig_l, t=5, n=30, rng=np.random.default_rng(42), family="qgauss", q=0.7)
    d2 = generate_dataset(mu_l, sig_l, t=5, n=30, rng=np.random.default_rng(42), family="qgauss", q=0.7)
    same = all(np.array_equal(d1[c], d2[c]) for c in ("mu_hat", "sigma_hat", "cluster"))
    print(f"  np.array_equal(d1, d2) on every column = {same} ({d1['mu_hat'].size} rows)")
    assert same
    ok('e) generate_dataset(family="qgauss", q=0.7, t=5, n=30) with seed 42 twice: identical')

    # f) "normal" branch: identical to the manual rng.normal loop (seed 7)
    d_n = generate_dataset(mu_l, sig_l, t=3, n=5, rng=np.random.default_rng(7))
    rng = np.random.default_rng(7)
    mu_m, sd_m, cl_m = [], [], []
    for j in range(k):
        for _ in range(3):
            s = rng.normal(mu_l[j], sig_l[j], size=5)
            mu_m.append(np.mean(s))
            sd_m.append(np.std(s, ddof=1))
            cl_m.append(j + 1)
    same = (np.array_equal(d_n["mu_hat"], np.array(mu_m)) and np.array_equal(d_n["sigma_hat"], np.array(sd_m))
            and np.array_equal(d_n["cluster"], np.array(cl_m)))
    print(f"  np.array_equal(generate_dataset, manual loop) on every column = {same} ({d_n['mu_hat'].size} rows)")
    assert same
    ok('f) family="normal" (default), seed 7, t=3, n=5: identical to the manual rng.normal + mean + std (ddof=1) loop')

    # g) structure with family = "qgauss"
    for q in QS:
        d = generate_dataset(mu_l, sig_l, t=20, n=30, rng=np.random.default_rng(11), family="qgauss", q=q)
        counts = np.bincount(d["cluster"])[1:]
        print(f"  q = {q:.1f}: rows = {d['mu_hat'].size}, per cluster = {'/'.join(map(str, counts))}, "
              f"min sigma_hat = {d['sigma_hat'].min():.4f}")
        assert d["mu_hat"].size == k * 20 and np.all(counts == 20) and len(counts) == k
        assert np.all(np.isfinite(d["sigma_hat"])) and np.all(d["sigma_hat"] > 0) and np.all(np.isfinite(d["mu_hat"]))
    ok('g) family="qgauss": k*t rows, t per cluster, sigma_hat finite and > 0')

    # h) errors
    errs = {"no_q": fails(lambda: generate_dataset(mu_l, sig_l, t=3, n=5, rng=np.random.default_rng(1), family="qgauss")),
            "unknown": fails(lambda: generate_dataset(mu_l, sig_l, t=3, n=5, rng=np.random.default_rng(1), family="student"))}
    print(f"  errors raised: {errs}")
    assert all(errs.values())
    ok('h) errors: family="qgauss" without q; unknown family')

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
