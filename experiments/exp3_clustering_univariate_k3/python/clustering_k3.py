# ============================================================
# File: python/clustering_k3.py
# Experiment: exp3_clustering_univariate_k3
# Description: K-Means and hierarchical clustering with Fisher-Rao / Euclidean
# Reference: Zhang (2017) Ch.8; Selim & Ismail (1984)
# ============================================================

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from itertools import permutations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../exp1_distances/python"))
from distances import fisher_rao_univariate  # noqa: E402

from data_generation import generate_dataset  # noqa: E402
from scenarios import DEFAULT_SCENARIO, SCENARIOS, get_scenario  # noqa: E402


# --- Distance matrices -------------------------------------------------------

def fisher_rao_dist_matrix(params: dict[str, np.ndarray]) -> np.ndarray:
    """Pairwise Fisher-Rao distance matrix over (mu_hat, sigma_hat) pairs."""
    mu    = params["mu_hat"]
    sigma = params["sigma_hat"]
    n     = len(mu)
    mat   = np.zeros((n, n))
    for i in range(n - 1):
        for j in range(i + 1, n):
            d          = fisher_rao_univariate(mu[i], sigma[i], mu[j], sigma[j])
            mat[i, j]  = d
            mat[j, i]  = d
    return mat


def euclidean_dist_matrix(params: dict[str, np.ndarray]) -> np.ndarray:
    """Pairwise Euclidean distance matrix over (mu_hat, sigma_hat) pairs."""
    pts = np.column_stack([params["mu_hat"], params["sigma_hat"]])
    return squareform(pdist(pts, metric="euclidean"))


# --- K-Means with Fisher-Rao distance ----------------------------------------

def kmeans_fr(
    params: dict[str, np.ndarray],
    k: int,
    max_iter: int = 100,
    n_init: int = 10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """K-Means using Fisher-Rao distance for assignment.

    Centroid update: arithmetic mean of parameters (Zhang 2017, eq. 6.5);
    NOT the Fréchet mean. Selim (1984).
    Returns 1-indexed integer array of cluster labels (matches R convention).
    """
    if rng is None:
        raise ValueError("kmeans_fr: rng is required (pass a seeded np.random.Generator)")
    mu    = params["mu_hat"]
    sigma = params["sigma_hat"]
    n     = len(mu)

    best_labels  = np.zeros(n, dtype=int)
    best_inertia = np.inf

    for _ in range(n_init):
        init_idx      = rng.choice(n, size=k, replace=False)
        centers_mu    = mu[init_idx].copy()
        centers_sigma = sigma[init_idx].copy()
        labels        = np.zeros(n, dtype=int)
        dists         = np.empty((n, k))

        for _ in range(max_iter):
            for cl in range(k):
                dists[:, cl] = np.array([
                    fisher_rao_univariate(mu[i], sigma[i], centers_mu[cl], centers_sigma[cl])
                    for i in range(n)
                ])
            new_labels = np.argmin(dists, axis=1)

            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels

            for cl in range(k):
                mask = labels == cl
                if mask.any():
                    centers_mu[cl]    = mu[mask].mean()
                    centers_sigma[cl] = sigma[mask].mean()

        inertia = np.sum(dists[np.arange(n), labels] ** 2)
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels  = labels + 1          # convert to 1-indexed

    return best_labels


# --- Hierarchical clustering -------------------------------------------------

def hclust_custom(
    dist_matrix: np.ndarray, k: int, method: str = "complete"
) -> np.ndarray:
    """Hierarchical clustering from a precomputed distance matrix.

    Returns 1-indexed integer array of cluster labels.
    """
    condensed = squareform(dist_matrix)
    Z         = linkage(condensed, method=method)
    return fcluster(Z, t=k, criterion="maxclust")


# --- Accuracy with optimal label matching (k=3: all 3! permutations) ---------

def match_accuracy_k3(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Best accuracy over all 3! = 6 label permutations. Zhang (2017) Ch.8.

    Permutes the full label set {1, 2, 3} (mirrors R clustering_k3.R), so a
    prediction with fewer than 3 clusters is still matched optimally.
    """
    labels = np.array([1, 2, 3])
    pred   = np.asarray(pred_labels)
    if not np.all(np.isin(pred, labels)):
        raise ValueError("match_accuracy_k3: pred_labels must take values in {1, 2, 3}")
    best = 0.0
    for perm in permutations(labels):
        mapping = np.array([0, *perm])          # mapping[pred_label] -> remapped label
        acc     = float(np.mean(mapping[pred] == true_labels))
        if acc > best:
            best = acc
    return best


# --- Monte Carlo replication driver ------------------------------------------

def run_replications(
    mu_list: Sequence[float] = SCENARIOS[DEFAULT_SCENARIO]["mu_list"],
    sigma_list: Sequence[float] = SCENARIOS[DEFAULT_SCENARIO]["sigma_list"],
    k: int = 3,
    t: int = 100,
    n: int = 30,
    n_rep: int = 100,
    hclust_method: str = "complete",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run n_rep Monte Carlo replications; return dict of accuracy arrays.

    Defaults are the zhang_t8_2 scenario (Zhang 2017, Table 8.2).
    """
    if not (len(mu_list) == len(sigma_list) == k):
        raise ValueError(
            f"len(mu_list)={len(mu_list)}, len(sigma_list)={len(sigma_list)} must both equal k={k}"
        )
    rng     = np.random.default_rng(seed)
    km_fr   = np.empty(n_rep)
    km_eu   = np.empty(n_rep)
    hc_fr   = np.empty(n_rep)
    hc_eu   = np.empty(n_rep)

    from sklearn.cluster import KMeans  # noqa: PLC0415

    for r in range(n_rep):
        dat         = generate_dataset(mu_list, sigma_list, t=t, n=n, rng=rng)
        true_labels = dat["cluster"]
        pts         = np.column_stack([dat["mu_hat"], dat["sigma_hat"]])

        fr_dist = fisher_rao_dist_matrix(dat)
        eu_dist = euclidean_dist_matrix(dat)

        km_fr_pred  = kmeans_fr(dat, k=k, rng=rng)
        eu_km_pred  = KMeans(n_clusters=k, n_init=10,
                             random_state=int(rng.integers(1_000_000))).fit_predict(pts) + 1

        km_fr[r] = match_accuracy_k3(true_labels, km_fr_pred)
        km_eu[r] = match_accuracy_k3(true_labels, eu_km_pred)
        hc_fr[r] = match_accuracy_k3(true_labels, hclust_custom(fr_dist, k=k, method=hclust_method))
        hc_eu[r] = match_accuracy_k3(true_labels, hclust_custom(eu_dist, k=k, method=hclust_method))

    return {"km_fr": km_fr, "km_eu": km_eu, "hc_fr": hc_fr, "hc_eu": hc_eu}


# --- Summary and output ------------------------------------------------------

ALGORITHMS = {
    "K-Means + Fisher-Rao":      "km_fr",
    "K-Means + Euclidean":        "km_eu",
    "Hierarchical + Fisher-Rao":  "hc_fr",
    "Hierarchical + Euclidean":   "hc_eu",
}


def summarize_accuracy(results: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """Mean ± SE per algorithm; same columns as the R accuracy_summary CSV.

    SE = arr.std() / sqrt(n_rep), with n_rep = number of replications run.
    """
    rows = []
    for algo, col in ALGORITHMS.items():
        arr  = results[col]
        mean = float(arr.mean())
        se   = float(arr.std() / arr.size**0.5)
        rows.append({"Algorithm": algo, "Accuracy": mean, "SE": se,
                     "Replicated": f"{mean:.3f} ± {se:.3f}"})
    return rows


def write_results(
    results: dict[str, np.ndarray], summary: list[dict[str, object]], out_dir: str
) -> None:
    """Write replication_results_py.csv and accuracy_summary_py.csv (full-precision floats)."""
    os.makedirs(out_dir, exist_ok=True)
    cols = list(ALGORITHMS.values())
    with open(os.path.join(out_dir, "replication_results_py.csv"), "w",
              newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["replication", *cols])
        for r in range(results[cols[0]].size):
            w.writerow([r + 1, *(repr(float(results[c][r])) for c in cols)])
    with open(os.path.join(out_dir, "accuracy_summary_py.csv"), "w",
              newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Algorithm", "Accuracy", "SE", "Replicated"])
        for row in summary:
            w.writerow([row["Algorithm"], repr(row["Accuracy"]), repr(row["SE"]),
                        row["Replicated"]])


# --- Entry point -------------------------------------------------------------

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Exp 3: clustering univariate Gaussians, k=3")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    args     = parser.parse_args()
    scenario = get_scenario(args.scenario)

    print(f"Scenario {args.scenario}: {scenario['description']}")
    print("Running Monte Carlo replications (k=3, t=100, n=30)…")
    results = run_replications(scenario["mu_list"], scenario["sigma_list"])
    summary = summarize_accuracy(results)

    print(f"\n{'Algorithm':<30}  {'Replicated (mean ± SE)':>22}")
    print("-" * 56)
    for row in summary:
        print(f"{row['Algorithm']:<30}  {row['Replicated']:>22}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "tables", args.scenario)
    write_results(results, summary, out_dir)
    print(f"\nResults written to results/tables/{args.scenario}/")
