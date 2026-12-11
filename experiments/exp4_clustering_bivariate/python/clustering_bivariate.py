# ============================================================
# File: python/clustering_bivariate.py
# Experiment: exp4_clustering_bivariate
# Description: K-Means and hierarchical clustering with bivariate Fisher-Rao / Euclidean
# Reference: Zhang (2017) Ch.8, Sec.8.3; Selim & Ismail (1984)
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../common/python"))
from reporting import compare_with_zhang, paired_wins, summarize_accuracy  # noqa: E402

from data_generation_bivariate import generate_dataset_bivariate  # noqa: E402
from scenarios import DEFAULT_SCENARIO, SCENARIOS, get_scenario  # noqa: E402


# --- Vectorized bivariate Fisher-Rao (inlined for performance) ---------------

def _fr_bivariate_pair_arrays(
    mu_i: np.ndarray, s1_i: np.ndarray, s2_i: np.ndarray,
    mu_j: np.ndarray, s1_j: np.ndarray, s2_j: np.ndarray,
) -> np.ndarray:
    """Bivariate Fisher-Rao distance for arrays of parameter pairs. Zhang eq. 4.12/8.2."""
    dm = (mu_i - mu_j) / np.sqrt(2)

    A1 = np.sqrt(dm**2 + (s1_i + s1_j)**2)
    B1 = np.sqrt(dm**2 + (s1_i - s1_j)**2)
    t1 = np.log((A1 + B1)**2 / (4 * s1_i * s1_j))

    A2 = np.sqrt(dm**2 + (s2_i + s2_j)**2)
    B2 = np.sqrt(dm**2 + (s2_i - s2_j)**2)
    t2 = np.log((A2 + B2)**2 / (4 * s2_i * s2_j))

    return np.sqrt(2 * (t1**2 + t2**2))


def fisher_rao_bivariate_dist_matrix(params: dict[str, np.ndarray]) -> np.ndarray:
    """Pairwise bivariate Fisher-Rao distance matrix (vectorised over upper triangle)."""
    mu = params["mu_hat"]
    s1 = params["sigma1_hat"]
    s2 = params["sigma2_hat"]
    n  = len(mu)
    rows, cols = np.triu_indices(n, k=1)
    d   = _fr_bivariate_pair_arrays(mu[rows], s1[rows], s2[rows],
                                     mu[cols], s1[cols], s2[cols])
    mat = np.zeros((n, n))
    mat[rows, cols] = d
    mat[cols, rows] = d
    return mat


def _fr_bivariate_to_center(
    mu: np.ndarray, s1: np.ndarray, s2: np.ndarray,
    mu_c: float, s1_c: float, s2_c: float,
) -> np.ndarray:
    """Distances from all n points to one center."""
    return _fr_bivariate_pair_arrays(
        mu, s1, s2,
        np.full_like(mu, mu_c), np.full_like(s1, s1_c), np.full_like(s2, s2_c),
    )


def euclidean_dist_matrix_3d(params: dict[str, np.ndarray]) -> np.ndarray:
    """Pairwise Euclidean distance matrix in (mu, sigma1, sigma2) space."""
    pts = np.column_stack([params["mu_hat"], params["sigma1_hat"], params["sigma2_hat"]])
    return squareform(pdist(pts, metric="euclidean"))


# --- K-Means with bivariate Fisher-Rao ---------------------------------------

def kmeans_fr_bivariate(
    params: dict[str, np.ndarray],
    k: int,
    max_iter: int = 100,
    n_init: int = 10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """K-Means using bivariate Fisher-Rao distance for assignment.

    Centroid update: arithmetic mean of (mu_hat, sigma1_hat, sigma2_hat).
    Best of n_init random restarts. Zhang (2017) Ch.8; Selim (1984).
    Returns 1-indexed integer array of cluster labels.
    """
    if rng is None:
        raise ValueError("kmeans_fr_bivariate: rng is required (pass a seeded np.random.Generator)")
    mu = params["mu_hat"]
    s1 = params["sigma1_hat"]
    s2 = params["sigma2_hat"]
    n  = len(mu)

    best_labels  = np.zeros(n, dtype=int)
    best_inertia = np.inf

    for _ in range(n_init):
        init_idx = rng.choice(n, size=k, replace=False)
        cmu = mu[init_idx].copy()
        cs1 = s1[init_idx].copy()
        cs2 = s2[init_idx].copy()
        labels = np.zeros(n, dtype=int)
        dists  = np.empty((n, k))

        for _ in range(max_iter):
            for cl in range(k):
                dists[:, cl] = _fr_bivariate_to_center(mu, s1, s2, cmu[cl], cs1[cl], cs2[cl])
            new_labels = np.argmin(dists, axis=1)

            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels

            for cl in range(k):
                mask = labels == cl
                if mask.any():
                    cmu[cl] = mu[mask].mean()
                    cs1[cl] = s1[mask].mean()
                    cs2[cl] = s2[mask].mean()

        inertia = np.sum(dists[np.arange(n), labels] ** 2)
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels  = labels + 1      # 1-indexed

    return best_labels


# --- Hierarchical clustering -------------------------------------------------

def hclust_custom(
    dist_matrix: np.ndarray, k: int, method: str = "complete"
) -> np.ndarray:
    """Hierarchical clustering from a precomputed distance matrix. Returns 1-indexed labels."""
    condensed = squareform(dist_matrix)
    Z         = linkage(condensed, method=method)
    return fcluster(Z, t=k, criterion="maxclust")


# --- Accuracy with optimal label matching (k=3: all 3! permutations) ---------

def match_accuracy_k3(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Best accuracy over all 3! = 6 label permutations. Zhang (2017) Ch.8.

    Permutes the full label set {1, 2, 3} (mirrors R clustering_bivariate.R), so a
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
    sigma_list: Sequence[Sequence[float]] = SCENARIOS[DEFAULT_SCENARIO]["sigma_list"],
    k: int = 3,
    t: int = 100,
    n: int = 30,
    n_rep: int = 100,
    hclust_method: str = "complete",
    seed: int = 42,
    km_nstart_diag: int | None = None,
) -> dict[str, np.ndarray]:
    """Run n_rep Monte Carlo replications; return dict of accuracy arrays.

    Defaults are the zhang_t8_3 scenario (Zhang 2017, Sec. 8.3, Table 8.3).
    km_nstart_diag (default None = off): H7 diagnostic (D-A); adds keys
    "km_fr_diag" and "km_eu_diag".
    """
    if not (len(mu_list) == len(sigma_list) == k):
        raise ValueError(
            f"len(mu_list)={len(mu_list)}, len(sigma_list)={len(sigma_list)} must both equal k={k}"
        )
    if km_nstart_diag is not None and km_nstart_diag < 1:
        raise ValueError("km_nstart_diag must be None or >= 1")
    rng   = np.random.default_rng(seed)
    km_fr = np.empty(n_rep)
    km_eu = np.empty(n_rep)
    hc_fr = np.empty(n_rep)
    hc_eu = np.empty(n_rep)
    # H7 diagnostic RNG: separate stream, so the main rng sequence is untouched.
    diag_on    = km_nstart_diag is not None
    diag_rng   = np.random.default_rng([seed, 7]) if diag_on else None
    km_fr_diag = np.empty(n_rep) if diag_on else None
    km_eu_diag = np.empty(n_rep) if diag_on else None

    from sklearn.cluster import KMeans  # noqa: PLC0415

    for r in range(n_rep):
        dat         = generate_dataset_bivariate(mu_list, sigma_list, t=t, n=n, rng=rng)
        true_labels = dat["cluster"]
        pts         = np.column_stack([dat["mu_hat"], dat["sigma1_hat"], dat["sigma2_hat"]])

        fr_dist = fisher_rao_bivariate_dist_matrix(dat)
        eu_dist = euclidean_dist_matrix_3d(dat)

        km_fr_pred = kmeans_fr_bivariate(dat, k=k, rng=rng)
        # H7: random starts, mirroring R stats::kmeans(nstart = 10); Lloyd vs
        # Hartigan-Wong residual difference monitored under M7.
        eu_km_pred = KMeans(n_clusters=k, init="random", n_init=10,
                            random_state=int(rng.integers(1_000_000))).fit_predict(pts) + 1

        # H7 diagnostic (D-A): tests the hypothesis that Zhang used a single start in
        # both k-means; never replaces the baseline (10 starts). Same data; RNG from
        # diag_rng only.
        if diag_on:
            fr_diag_pred = kmeans_fr_bivariate(dat, k=k, n_init=km_nstart_diag, rng=diag_rng)
            eu_diag_pred = KMeans(n_clusters=k, init="random", n_init=km_nstart_diag,
                                  random_state=int(diag_rng.integers(1_000_000))
                                  ).fit_predict(pts) + 1
            km_fr_diag[r] = match_accuracy_k3(true_labels, fr_diag_pred)
            km_eu_diag[r] = match_accuracy_k3(true_labels, eu_diag_pred)

        km_fr[r] = match_accuracy_k3(true_labels, km_fr_pred)
        km_eu[r] = match_accuracy_k3(true_labels, eu_km_pred)
        hc_fr[r] = match_accuracy_k3(true_labels, hclust_custom(fr_dist, k=k, method=hclust_method))
        hc_eu[r] = match_accuracy_k3(true_labels, hclust_custom(eu_dist, k=k, method=hclust_method))

    out = {"km_fr": km_fr, "km_eu": km_eu, "hc_fr": hc_fr, "hc_eu": hc_eu}
    if diag_on:
        out["km_fr_diag"] = km_fr_diag
        out["km_eu_diag"] = km_eu_diag
    return out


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


H7_COMMENT = "DIAGNOSTIC (H7, D-A) — not the baseline"

# Method -> (short name, baseline column, diagnostic column)
H7_METHODS = {
    "K-Means + Fisher-Rao": ("FR", "km_fr", "km_fr_diag"),
    "K-Means + Euclidean":  ("Euclidean", "km_eu", "km_eu_diag"),
}


def h7_diagnostic_tables(
    results: dict[str, np.ndarray], n_diag: int, zhang_ref: dict | None
) -> dict[str, dict[str, list | np.ndarray]]:
    """H7 diagnostic (D-A) tables: baseline (10 starts) vs diagnostic (n_diag starts).

    H7 diagnostic (D-A): tests the hypothesis that Zhang used a single start in both
    k-means; never replaces the baseline (10 starts). Uses experiments/common only:
    summarize_accuracy (H4), compare_with_zhang (H6), paired_wins (H5).
    """
    starts = f"{n_diag} start{'' if n_diag == 1 else 's'}"

    def lbl_base(m: str) -> str:
        return f"{m} (baseline, 10 starts)"

    def lbl_diag(m: str) -> str:
        return f"{m} (diagnostic, {starts})"

    diag_results: dict[str, np.ndarray] = {}
    diag_labels: dict[str, str] = {}
    for m, (short, base, diag) in H7_METHODS.items():
        diff_col = f"{base}_diff"
        diag_results[base] = results[base]
        diag_results[diag] = results[diag]
        diag_results[diff_col] = results[diag] - results[base]
        diag_labels[lbl_base(m)] = base
        diag_labels[lbl_diag(m)] = diag
        diag_labels[f"Paired difference {short} (diag - baseline)"] = diff_col
    summary = summarize_accuracy(diag_results, diag_labels)
    tables: dict[str, dict[str, list | np.ndarray]] = {"summary": summary}

    if zhang_ref is not None:
        acc = zhang_ref["accuracy"]
        algs = list(acc["Algorithm"])
        zhang: dict[str, list] = {"Algorithm": [], "Zhang_Accuracy": [], "Zhang_SE": []}
        for m in H7_METHODS:
            j = algs.index(m)
            for lbl in (lbl_base(m), lbl_diag(m)):
                zhang["Algorithm"].append(lbl)
                zhang["Zhang_Accuracy"].append(acc["Zhang_Accuracy"][j])
                zhang["Zhang_SE"].append(acc["Zhang_SE"][j])
        tables["vs_zhang"] = compare_with_zhang(summary, zhang)

    paired: dict[str, list] = {"Method": [], "n": [], "baseline_better": [],
                               "ties": [], "diag_better": []}
    for m, (_, base, diag) in H7_METHODS.items():
        pw = paired_wins(results[base], results[diag])
        paired["Method"].append(m)
        paired["n"].append(pw["n"])
        paired["baseline_better"].append(pw["fr_wins"])
        paired["ties"].append(pw["ties"])
        paired["diag_better"].append(pw["eu_wins"])
    tables["paired"] = paired
    return tables


# --- Entry point -------------------------------------------------------------

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Exp 4: clustering bivariate Gaussians, k=3")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    parser.add_argument("--diag-km-nstart", type=int, default=None, metavar="N",
                        help="H7 diagnostic (D-A, opt-in): both k-means with N random starts")
    args     = parser.parse_args()
    scenario = get_scenario(args.scenario)

    print(f"Scenario {args.scenario}: {scenario['description']}")
    print("Running 100 Monte Carlo replications (k=3, t=100, n=30, bivariate)…")
    results = run_replications(scenario["mu_list"], scenario["sigma_list"],
                               km_nstart_diag=args.diag_km_nstart)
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
        # Decision H6: accuracy vs Zhang (2017) Table 8.3, p. 45. No wins (H5: not reported).
        comparison = compare_with_zhang(summary, zhang_ref["accuracy"])
        write_table(comparison, os.path.join(out_dir, "comparison_zhang_py.csv"))
        print(f"\n{'Algorithm':<27} {'Zhang':>6} {'z':>7}  Within_2SE")
        for i, algo in enumerate(comparison["Algorithm"]):
            print(f"{algo:<27} {comparison['Zhang_Accuracy'][i]:>6.3f} "
                  f"{comparison['z'][i]:>+7.2f}  {bool(comparison['Within_2SE'][i])}")
    print(f"\nResults written to results/tables/{args.scenario}/")

    if args.diag_km_nstart is not None:
        n_diag   = args.diag_km_nstart
        diag_dir = os.path.join(out_dir, "diagnostics")
        os.makedirs(diag_dir, exist_ok=True)
        tables = h7_diagnostic_tables(results, n_diag, zhang_ref)
        names = {"summary": f"h7_kmeans_nstart{n_diag}_py.csv",
                 "vs_zhang": f"h7_kmeans_nstart{n_diag}_vs_zhang_py.csv",
                 "paired": f"h7_kmeans_nstart{n_diag}_paired_py.csv"}
        print(f"\n{H7_COMMENT}")
        for key, table in tables.items():
            write_table(table, os.path.join(diag_dir, names[key]), comment=H7_COMMENT)
            print(f"  wrote diagnostics/{names[key]}")
