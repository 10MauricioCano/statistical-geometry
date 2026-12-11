# ============================================================
# File: python/clustering_k2.py
# Experiment: exp2_clustering_univariate_k2
# Description: K-Means and hierarchical clustering with Fisher-Rao / Euclidean
# Reference: Zhang (2017) Ch.8; Selim & Ismail (1984)
# ============================================================

import argparse
import csv
import os
import sys
from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../exp1_distances/python"))
from distances import fisher_rao_univariate  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../common/python"))
from reporting import compare_with_zhang, summarize_accuracy  # noqa: E402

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

    Centroid update: arithmetic mean of (mu_hat, sigma_hat) — Fréchet mean
    approximation for well-separated clusters. Zhang (2017) Ch.8; Selim (1984).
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


# --- Accuracy with optimal label matching ------------------------------------

def match_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """For k=2: best accuracy over both possible label assignments."""
    acc = np.mean(pred_labels == true_labels)
    return float(max(acc, 1.0 - acc))


# --- Monte Carlo replication driver ------------------------------------------

def run_replications(
    mu_list: Sequence[float] = SCENARIOS[DEFAULT_SCENARIO]["mu_list"],
    sigma_list: Sequence[float] = SCENARIOS[DEFAULT_SCENARIO]["sigma_list"],
    k: int = 2,
    t: int = 100,
    n: int = 30,
    n_rep: int = 100,
    hclust_method: str = "complete",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run n_rep Monte Carlo replications; return dict of accuracy arrays.

    Defaults are the zhang_t8_1 scenario (Zhang 2017, Sec. 8.1, Table 8.1).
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
        # H7: random starts, mirroring R stats::kmeans(nstart = 10); Lloyd vs
        # Hartigan-Wong residual difference monitored under M7.
        eu_km_pred  = KMeans(n_clusters=k, init="random", n_init=10,
                             random_state=int(rng.integers(1_000_000))).fit_predict(pts) + 1

        km_fr[r] = match_accuracy(true_labels, km_fr_pred)
        km_eu[r] = match_accuracy(true_labels, eu_km_pred)
        hc_fr[r] = match_accuracy(true_labels, hclust_custom(fr_dist, k=k, method=hclust_method))
        hc_eu[r] = match_accuracy(true_labels, hclust_custom(eu_dist, k=k, method=hclust_method))

    return {"km_fr": km_fr, "km_eu": km_eu, "hc_fr": hc_fr, "hc_eu": hc_eu}


# --- Output ------------------------------------------------------------------

ALGORITHMS = {
    "K-Means + Fisher-Rao":      "km_fr",
    "K-Means + Euclidean":        "km_eu",
    "Hierarchical + Fisher-Rao":  "hc_fr",
    "Hierarchical + Euclidean":   "hc_eu",
}


def write_results(
    results: dict[str, np.ndarray], summary: dict[str, list | np.ndarray], out_dir: str
) -> None:
    """Write replication_results_py.csv and accuracy_summary_py.csv (full-precision floats).

    summary: column dict from experiments/common summarize_accuracy (decision H4).
    """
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
        for algo, acc, se, rep in zip(summary["Algorithm"], summary["Accuracy"],
                                      summary["SE"], summary["Replicated"]):
            w.writerow([algo, repr(float(acc)), repr(float(se)), rep])


def _csv_cell(value: object) -> str:
    """Format one CSV cell: bools as TRUE/FALSE (as R writes them), floats with repr."""
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def write_table(table: dict[str, Sequence], path: str, comment: str | None = None) -> None:
    """Write a column-oriented table (str -> column) to CSV; optional '# comment' first line."""
    cols = list(table)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if comment is not None:
            fh.write(f"# {comment}\r\n")
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(len(table[cols[0]])):
            w.writerow([_csv_cell(table[c][i]) for c in cols])


H9_COMMENT = ("SENSITIVITY (H9) — Zhang_SE = 0.001 instead of the printed 0.01; "
              "not the official comparison")
H9_ALGORITHM = "K-Means + Euclidean"
H9_ZHANG_SE = 0.001   # H9: likely intended SE (printed as 0.01 in Table 8.1)


def h9_sensitivity(summary: dict[str, list | np.ndarray], zhang_ref: dict) -> dict[str, list | np.ndarray]:
    """H9 sensitivity: compare_with_zhang (H6) for K-Means + Euclidean only, Zhang_SE = 0.001.

    Table 8.1 prints K-Means + Euclidean as 0.965 ± 0.01 (likely a typo for 0.001); the
    official comparison uses the printed value. Not the official comparison.
    """
    acc = zhang_ref["accuracy"]
    j = list(acc["Algorithm"]).index(H9_ALGORITHM)
    zhang = {"Algorithm": [H9_ALGORITHM], "Zhang_Accuracy": [acc["Zhang_Accuracy"][j]],
             "Zhang_SE": [H9_ZHANG_SE]}
    return compare_with_zhang(summary, zhang)


# --- Entry point -------------------------------------------------------------

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Exp 2: clustering univariate Gaussians, k=2")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    args     = parser.parse_args()
    scenario = get_scenario(args.scenario)

    print(f"Scenario {args.scenario}: {scenario['description']}")
    print("Running 100 Monte Carlo replications (k=2, t=100, n=30)…")
    results = run_replications(scenario["mu_list"], scenario["sigma_list"])
    summary = summarize_accuracy(results, ALGORITHMS)   # decision H4 (experiments/common)

    zhang_ref = scenario["zhang_reference"]              # None: not a replication

    print(f"\n{'Algorithm':<30}  {'Replicated (mean ± SE)':>22}")
    print("-" * 56)
    for algo, rep in zip(summary["Algorithm"], summary["Replicated"]):
        print(f"{algo:<30}  {rep:>22}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "tables", args.scenario)
    write_results(results, summary, out_dir)
    if zhang_ref is not None:
        # Decision H6: accuracy vs Zhang (2017) Table 8.1, p. 39. No wins (H5: not reported).
        comparison = compare_with_zhang(summary, zhang_ref["accuracy"])
        write_table(comparison, os.path.join(out_dir, "comparison_zhang_py.csv"))
        print(f"\n{'Algorithm':<27} {'Zhang':>6} {'z':>7}  Within_2SE")
        for i, algo in enumerate(comparison["Algorithm"]):
            print(f"{algo:<27} {comparison['Zhang_Accuracy'][i]:>6.3f} "
                  f"{comparison['z'][i]:>+7.2f}  {bool(comparison['Within_2SE'][i])}")

        # H9 sensitivity (not the official comparison): written only to diagnostics/.
        diag_dir = os.path.join(out_dir, "diagnostics")
        os.makedirs(diag_dir, exist_ok=True)
        h9 = h9_sensitivity(summary, zhang_ref)
        write_table(h9, os.path.join(diag_dir, "h9_km_eu_se_0p001_py.csv"), comment=H9_COMMENT)
        print(f"\n{H9_COMMENT}")
        print(f"{h9['Algorithm'][0]:<27} {h9['Zhang_Accuracy'][0]:>6.3f} "
              f"{h9['z'][0]:>+7.2f}  {bool(h9['Within_2SE'][0])}")
    print(f"\nResults written to results/tables/{args.scenario}/")
