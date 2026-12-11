# ============================================================
# File: tests/test_poisson_distances.py
# Experiment: exp5_poisson_hellinger
# Description: Known-value tests for the exp5 distance matrices and probability matrix
#              (mirrors tests/test_poisson_distances.R)
# Reference: Zhang (2017) eq. 4.2 / 10.4, p. 48; decision H3
# ============================================================
# Run from any directory: python -I experiments/exp5_poisson_hellinger/tests/test_poisson_distances.py

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "exp1_distances", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from clustering_poisson import (  # noqa: E402
    euclidean_dist_matrix,
    hellinger_centroid,
    hellinger_dist_matrix,
    hellinger_to_centers,
)
from data_generation_poisson import generate_dataset_poisson  # noqa: E402
from distances import hellinger_discrete  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402


def ok(name: str) -> None:
    print("OK:", name)


def main() -> None:
    rng = np.random.default_rng(2017)
    dat = generate_dataset_poisson(SCENARIOS["zhang_t9_1"]["lambda_list"], t=20, n=30, rng=rng)
    P = dat["P"]
    H = hellinger_dist_matrix(P)
    E = euclidean_dist_matrix(P)

    # a) 50 random pairs: matrix entries vs exp1 hellinger_discrete and the direct Euclidean formula
    pairs = [rng.choice(P.shape[0], size=2, replace=False) for _ in range(50)]
    d_he = max(abs(H[i, j] - hellinger_discrete(P[i], P[j])) for i, j in pairs)
    d_eu = max(abs(E[i, j] - np.sqrt(np.sum((P[i] - P[j]) ** 2))) for i, j in pairs)
    print(f"  max |hellinger_dist_matrix - hellinger_discrete| over {len(pairs)} pairs = {d_he:.3e}")
    print(f"  max |euclidean_dist_matrix - direct formula|     over {len(pairs)} pairs = {d_eu:.3e}")
    assert len(pairs) == 50 and d_he < 1e-12 and d_eu < 1e-12
    ok("a) hellinger_dist_matrix == exp1 hellinger_discrete; euclidean_dist_matrix == direct formula (50 pairs, < 1e-12)")

    # b) Zhang (2017), p. 48 example. Counts READ from the figures (not printed in the text):
    #    Fig. 9.2b and Fig. 9.3 (value: count).
    fig_9_2b = {1: 4, 2: 6, 3: 10, 4: 14, 5: 18, 6: 16, 7: 15, 8: 5, 9: 8, 10: 2, 11: 2}
    fig_9_3 = {1: 5, 2: 8, 3: 12, 4: 15, 5: 12, 6: 19, 7: 16, 8: 8, 9: 3, 10: 2}
    m_ex = 11

    def to_pmf(cnt: dict[int, int]) -> np.ndarray:
        v = np.zeros(m_ex + 1)
        for value, c in cnt.items():
            v[value] = c
        return v / v.sum()

    P_ex = np.vstack([to_pmf(fig_9_2b), to_pmf(fig_9_3)])
    h_ex = hellinger_dist_matrix(P_ex)[0, 1]
    e_ex = euclidean_dist_matrix(P_ex)[0, 1]
    print(f"  Zhang p. 48 example: Hellinger = {h_ex:.10f} (round 3: {round(h_ex, 3):.3f}), "
          f"Euclidean = {e_ex:.10f} (round 4: {round(e_ex, 4):.4f})")
    assert sum(fig_9_2b.values()) == 100 and sum(fig_9_3.values()) == 100
    assert round(h_ex, 3) == 0.152 and round(e_ex, 4) == 0.0970
    ok("b) Zhang p. 48 example: Hellinger 0.152 (3 dp), Euclidean 0.0970 (4 dp)")

    # c) H3: rows sum to 1; appending zero columns changes neither distance
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1)))
    P_pad = np.hstack([P, np.zeros((P.shape[0], 5))])
    d_pad_he = float(np.max(np.abs(hellinger_dist_matrix(P_pad) - H)))
    d_pad_eu = float(np.max(np.abs(euclidean_dist_matrix(P_pad) - E)))
    print(f"  max |rowSums(P) - 1| = {row_err:.3e}; padding 5 zero columns: max change "
          f"Hellinger = {d_pad_he:.3e}, Euclidean = {d_pad_eu:.3e}")
    assert row_err < 1e-12 and d_pad_he == 0 and d_pad_eu == 0
    ok("c) H3: rows of P sum to 1; zero columns appended leave both distance matrices unchanged")

    # d) H10: centroids of a small fixed cluster
    P_c = np.array([[0.10, 0.20, 0.30, 0.40, 0.00],
                    [0.00, 0.50, 0.25, 0.25, 0.00],
                    [0.20, 0.20, 0.20, 0.20, 0.20],
                    [0.05, 0.15, 0.40, 0.30, 0.10]])

    def sum_h2(z: np.ndarray) -> float:
        return float(np.sum(hellinger_to_centers(P_c, z[None, :]) ** 2))

    z_opt = hellinger_centroid(P_c, "optimal")
    z_mean = hellinger_centroid(P_c, "mean")
    z_1013 = hellinger_centroid(P_c, "eq10_13")
    rng_d = np.random.default_rng(1013)
    rand_h2 = []
    for _ in range(1000):
        e = rng_d.exponential(size=P_c.shape[1])
        rand_h2.append(sum_h2(e / e.sum()))
    exact_1013 = np.array_equal(z_1013, 4 * np.sqrt(P_c).mean(axis=0) ** 2)
    print(f"  optimal: sum(z) = {float(z_opt.sum())!r}, sum H^2 = {sum_h2(z_opt):.10f}; eq. 6.2 mean: "
          f"sum H^2 = {sum_h2(z_mean):.10f}; min over 1000 random simplex points = {min(rand_h2):.10f}")
    print(f"  eq. 10.13: sum(z) = {z_1013.sum():.6f}; identical to 4 * mean(sqrt(x))^2: {exact_1013}")
    assert abs(z_opt.sum() - 1) < 1e-12
    assert sum_h2(z_opt) <= sum_h2(z_mean)
    assert all(sum_h2(z_opt) <= h for h in rand_h2)
    assert exact_1013
    ok("d) H10: optimal centroid sums to 1 and minimises sum H^2 (vs eq. 6.2 mean and 1000 random "
       "simplex points); eq. 10.13 == 4 * mean(sqrt(x))^2 exactly")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
