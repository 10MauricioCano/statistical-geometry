# ============================================================
# File: python/clustering_poisson.py
# Experiment: exp5_poisson_hellinger
# Description: K-Means and hierarchical clustering of Poisson pmfs with Hellinger / Euclidean
# Reference: Zhang (2017) Ch.9, Ch.10; Selim & Ismail (1984)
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../common/python"))
from reporting import (  # noqa: E402
    compare_wins_with_zhang,
    compare_with_zhang,
    paired_wins,
    summarize_accuracy,
)

from data_generation_poisson import generate_dataset_poisson  # noqa: E402
from scenarios import DEFAULT_SCENARIO, SCENARIOS, get_scenario  # noqa: E402


# --- Distance matrices -------------------------------------------------------

def hellinger_dist_matrix(P: np.ndarray) -> np.ndarray:
    """Pairwise Hellinger distance between rows of the probability matrix P.

    H(i, j) = sqrt(0.5 * sum((sqrt(p_i) - sqrt(p_j))^2)), Zhang (2017) eq. 4.2 / 10.4.
    Vectorised: Euclidean distance between rows of sqrt(P), divided by sqrt(2).
    """
    return squareform(pdist(np.sqrt(P), metric="euclidean")) / np.sqrt(2)


def euclidean_dist_matrix(P: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance between rows of P (Zhang 2017, p. 48)."""
    return squareform(pdist(P, metric="euclidean"))


def hellinger_to_centers(P: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(n, k) Hellinger distances from each row of P to each centroid row (eq. 4.2)."""
    sq = np.sqrt(P)
    return np.column_stack([
        np.sqrt(0.5 * np.sum((sq - np.sqrt(c)) ** 2, axis=1)) for c in centers
    ])


# --- K-Means with Hellinger distance -----------------------------------------

CENTROIDS = ("mean", "optimal", "eq10_13")


def hellinger_centroid(P_cluster: np.ndarray, centroid: str = "mean") -> np.ndarray:
    """Centroid of the rows of P_cluster (one cluster's pmfs).

    "mean"    : baseline, mean of the rows (decision H10; Zhang 2017, eq. 6.2, p. 28).
    "optimal" : H10 diagnostic, Hellinger-optimal centroid on the simplex:
                z_t = c_t^2 / sum_s c_s^2, c_t = mean of sqrt(p_jt) over the members.
    "eq10_13" : H10 diagnostic, Zhang (2017) eq. 10.13, p. 57, as printed:
                z_t = (2 * c_t)^2 = (2 * sum_j sqrt(x_jt) / m)^2, NOT normalised.
    """
    if centroid not in CENTROIDS:
        raise ValueError(f"centroid must be one of {CENTROIDS}")
    if centroid == "mean":
        return P_cluster.mean(axis=0)
    c_t = np.sqrt(P_cluster).mean(axis=0)
    if centroid == "optimal":
        return c_t**2 / np.sum(c_t**2)
    return (2 * c_t) ** 2


def kmeans_hellinger(
    P: np.ndarray,
    k: int,
    max_iter: int = 100,
    n_init: int = 10,
    rng: np.random.Generator | None = None,
    centroid: str = "mean",
) -> np.ndarray:
    """K-Means with Hellinger distance for assignment.

    Centroid update: mean of the rows of the cluster (decision H10; Zhang 2017,
    eq. 6.2, p. 28); the "optimal" and "eq10_13" centroids exist only for the H10
    diagnostic (see hellinger_centroid). Best of n_init random restarts by inertia
    (sum of H^2). Returns 1-indexed integer array of cluster labels (matches R convention).
    """
    if rng is None:
        raise ValueError("kmeans_hellinger: rng is required (pass a seeded np.random.Generator)")
    if centroid not in CENTROIDS:
        raise ValueError(f"centroid must be one of {CENTROIDS}")
    n = P.shape[0]

    best_labels  = np.zeros(n, dtype=int)
    best_inertia = np.inf

    for _ in range(n_init):
        centers = P[rng.choice(n, size=k, replace=False)].copy()
        labels  = np.zeros(n, dtype=int)

        for _ in range(max_iter):
            dists      = hellinger_to_centers(P, centers)
            new_labels = np.argmin(dists, axis=1)

            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels

            for cl in range(k):
                mask = labels == cl
                if mask.any():
                    centers[cl] = hellinger_centroid(P[mask], centroid)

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

    Permutes the full label set {1, 2, 3} (mirrors R clustering_poisson.R), so a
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
    lambda_list: Sequence[float] = SCENARIOS[DEFAULT_SCENARIO]["lambda_list"],
    k: int = 3,
    t: int = 100,
    n: int = 30,
    n_rep: int = 100,
    hclust_method: str = "complete",
    seed: int = 42,
    diag_h10: bool = False,
) -> dict[str, np.ndarray]:
    """Run n_rep Monte Carlo replications; return dict of accuracy arrays.

    Defaults are the zhang_t9_1 scenario (Zhang 2017, Sec. 9.1, Table 9.1).
    diag_h10 (default False = off): H10 diagnostic; adds keys "km_he_optc" and
    "km_he_z1013".
    """
    if len(lambda_list) != k:
        raise ValueError(f"len(lambda_list)={len(lambda_list)} must equal k={k}")
    rng   = np.random.default_rng(seed)
    km_he = np.empty(n_rep)
    km_eu = np.empty(n_rep)
    hc_he = np.empty(n_rep)
    hc_eu = np.empty(n_rep)
    # H10 diagnostic RNG: separate stream, so the main rng sequence is untouched.
    diag_rng    = np.random.default_rng([seed, 11]) if diag_h10 else None
    km_he_optc  = np.empty(n_rep) if diag_h10 else None
    km_he_z1013 = np.empty(n_rep) if diag_h10 else None

    from sklearn.cluster import KMeans  # noqa: PLC0415

    for r in range(n_rep):
        dat         = generate_dataset_poisson(lambda_list, t=t, n=n, rng=rng)
        true_labels = dat["cluster"]
        P           = dat["P"]

        he_dist = hellinger_dist_matrix(P)
        eu_dist = euclidean_dist_matrix(P)

        km_he_pred = kmeans_hellinger(P, k=k, rng=rng)
        # H7: random starts, mirroring R stats::kmeans(nstart = 10); Lloyd vs
        # Hartigan-Wong residual difference monitored under M7.
        km_eu_pred = KMeans(n_clusters=k, init="random", n_init=10,
                            random_state=int(rng.integers(1_000_000))).fit_predict(P) + 1

        # H10 diagnostic: Hellinger-optimal centroid on the simplex
        # (km_he_optc) and Zhang's printed eq. 10.13, which has an algebra error, factor 4
        # (km_he_z1013); never replaces the baseline (eq. 6.2 mean centroid).
        # Same data (same P); RNG from diag_rng only.
        if diag_h10:
            optc_pred  = kmeans_hellinger(P, k=k, rng=diag_rng, centroid="optimal")
            z1013_pred = kmeans_hellinger(P, k=k, rng=diag_rng, centroid="eq10_13")
            km_he_optc[r]  = match_accuracy_k3(true_labels, optc_pred)
            km_he_z1013[r] = match_accuracy_k3(true_labels, z1013_pred)

        km_he[r] = match_accuracy_k3(true_labels, km_he_pred)
        km_eu[r] = match_accuracy_k3(true_labels, km_eu_pred)
        hc_he[r] = match_accuracy_k3(true_labels, hclust_custom(he_dist, k=k, method=hclust_method))
        hc_eu[r] = match_accuracy_k3(true_labels, hclust_custom(eu_dist, k=k, method=hclust_method))

    out = {"km_he": km_he, "km_eu": km_eu, "hc_he": hc_he, "hc_eu": hc_eu}
    if diag_h10:
        out["km_he_optc"]  = km_he_optc
        out["km_he_z1013"] = km_he_z1013
    return out


# --- Summary and output ------------------------------------------------------

ALGORITHMS = {
    "K-Means + Hellinger":       "km_he",
    "K-Means + Euclidean":       "km_eu",
    "Hierarchical + Hellinger":  "hc_he",
    "Hierarchical + Euclidean":  "hc_eu",
}

# Paired Hellinger-vs-Euclidean comparisons: Method -> (Hellinger column, Euclidean column)
WIN_PAIRS = {
    "K-Means":      ("km_he", "km_eu"),
    "Hierarchical": ("hc_he", "hc_eu"),
}


def paired_wins_table(results: dict[str, np.ndarray]) -> dict[str, list]:
    """Strict wins and ties per method (decision H5, experiments/common paired_wins).

    Returns columns Method, n, he_wins, ties, eu_wins (same as paired_wins_R.csv);
    he_wins / eu_wins are paired_wins' first / second argument wins.
    """
    table: dict[str, list] = {"Method": [], "n": [], "he_wins": [], "ties": [], "eu_wins": []}
    for method, (he_col, eu_col) in WIN_PAIRS.items():
        w = paired_wins(results[he_col], results[eu_col])
        table["Method"].append(method)
        table["n"].append(w["n"])
        table["he_wins"].append(w["fr_wins"])
        table["ties"].append(w["ties"])
        table["eu_wins"].append(w["eu_wins"])
    return table


def wins_vs_zhang_table(
    wins: dict[str, list], zhang_wins: dict[str, Sequence]
) -> dict[str, list]:
    """Hellinger win rate vs Zhang (2017), pp. 49-50 (decision H5, compare_wins_with_zhang).

    Returns columns Method, he_wins, n, zhang_wins, zhang_n, p, p_Z, Diff, SE_comb, z,
    Within_2SE (same as wins_zhang_R.csv).
    """
    cols = ["Method", "he_wins", "n", "zhang_wins", "zhang_n",
            "p", "p_Z", "Diff", "SE_comb", "z", "Within_2SE"]
    table: dict[str, list] = {c: [] for c in cols}
    zhang_methods = list(zhang_wins["Method"])
    for method, he_wins, n in zip(wins["Method"], wins["he_wins"], wins["n"]):
        j = zhang_methods.index(method)
        z_wins, z_n = zhang_wins["zhang_wins"][j], zhang_wins["zhang_n"][j]
        cw = compare_wins_with_zhang(he_wins, n, z_wins, z_n)
        row = {"Method": method, "he_wins": he_wins, "n": n,
               "zhang_wins": z_wins, "zhang_n": z_n, **cw}
        for c in cols:
            table[c].append(row[c])
    return table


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


H10_COMMENT = "DIAGNOSTIC (H10) — not the baseline"

# Label of each accuracy row of the H10 diagnostic -> results column
H10_BASE  = "K-Means + Hellinger (baseline, eq. 6.2 mean)"
H10_OPTC  = "K-Means + Hellinger (diagnostic, optimal centroid)"
H10_Z1013 = "K-Means + Hellinger (diagnostic, Zhang eq. 10.13 as printed)"
# Variant -> (diagnostic column, paired-difference label)
H10_VARIANTS = {
    "optimal centroid":             ("km_he_optc", "Paired difference optimal - baseline"),
    "Zhang eq. 10.13 as printed":   ("km_he_z1013", "Paired difference eq. 10.13 - baseline"),
}


def h10_diagnostic_tables(
    results: dict[str, np.ndarray], zhang_ref: dict | None
) -> dict[str, dict[str, list | np.ndarray]]:
    """H10 diagnostic tables: baseline (eq. 6.2 mean) vs optimal and eq. 10.13 centroids.

    H10 diagnostic: Hellinger-optimal centroid on the simplex (km_he_optc) and Zhang's
    printed eq. 10.13, which has an algebra error, factor 4 (km_he_z1013); never replaces
    the baseline (eq. 6.2 mean centroid). Uses experiments/common only:
    summarize_accuracy (H4), compare_with_zhang (H6), paired_wins (H5).
    """
    diag_results = {
        "km_he": results["km_he"],
        "km_he_optc": results["km_he_optc"],
        "km_he_z1013": results["km_he_z1013"],
        "diff_optc": results["km_he_optc"] - results["km_he"],
        "diff_z1013": results["km_he_z1013"] - results["km_he"],
    }
    diag_labels = {
        H10_BASE: "km_he",
        H10_OPTC: "km_he_optc",
        H10_Z1013: "km_he_z1013",
        H10_VARIANTS["optimal centroid"][1]: "diff_optc",
        H10_VARIANTS["Zhang eq. 10.13 as printed"][1]: "diff_z1013",
    }
    summary = summarize_accuracy(diag_results, diag_labels)
    tables: dict[str, dict[str, list | np.ndarray]] = {"summary": summary}

    if zhang_ref is not None:
        acc = zhang_ref["accuracy"]
        j = list(acc["Algorithm"]).index("K-Means + Hellinger")
        labels = [H10_BASE, H10_OPTC, H10_Z1013]
        zhang = {"Algorithm": labels,
                 "Zhang_Accuracy": [acc["Zhang_Accuracy"][j]] * len(labels),
                 "Zhang_SE": [acc["Zhang_SE"][j]] * len(labels)}
        tables["vs_zhang"] = compare_with_zhang(summary, zhang)

    paired: dict[str, list] = {"Variant": [], "n": [], "baseline_better": [],
                               "ties": [], "diag_better": []}
    for variant, (col, _) in H10_VARIANTS.items():
        pw = paired_wins(results["km_he"], results[col])
        paired["Variant"].append(variant)
        paired["n"].append(pw["n"])
        paired["baseline_better"].append(pw["fr_wins"])
        paired["ties"].append(pw["ties"])
        paired["diag_better"].append(pw["eu_wins"])
    tables["paired"] = paired
    return tables


# --- Entry point -------------------------------------------------------------

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Exp 5: clustering Poisson distributions, k=3")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    parser.add_argument("--diag-h10", action="store_true",
                        help="H10 diagnostic (opt-in): optimal and eq. 10.13 Hellinger centroids")
    args     = parser.parse_args()
    scenario = get_scenario(args.scenario)

    print(f"Scenario {args.scenario}: {scenario['description']}")
    print("Running 100 Monte Carlo replications (k=3, t=100, n=30, Poisson)…")
    results = run_replications(scenario["lambda_list"], diag_h10=args.diag_h10)
    summary = summarize_accuracy(results, ALGORITHMS)   # decision H4 (experiments/common)
    wins    = paired_wins_table(results)                 # decision H5 (experiments/common)
    zhang_ref = scenario["zhang_reference"]              # None: not a replication

    print(f"\n{'Algorithm':<30}  {'Replicated (mean ± SE)':>22}")
    print("-" * 56)
    for algo, rep in zip(summary["Algorithm"], summary["Replicated"]):
        print(f"{algo:<30}  {rep:>22}")

    print(f"\n{'Method':<14} {'n':>4} {'he_wins':>8} {'ties':>5} {'eu_wins':>8}")
    for i, method in enumerate(wins["Method"]):
        print(f"{method:<14} {wins['n'][i]:>4} {wins['he_wins'][i]:>8} "
              f"{wins['ties'][i]:>5} {wins['eu_wins'][i]:>8}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "tables", args.scenario)
    write_results(results, summary, out_dir)
    write_table(wins, os.path.join(out_dir, "paired_wins_py.csv"))
    if zhang_ref is not None:
        # Decision H6: accuracy vs Zhang (2017) Table 9.1, p. 49; H5: wins vs pp. 49-50
        comparison = compare_with_zhang(summary, zhang_ref["accuracy"])
        write_table(comparison, os.path.join(out_dir, "comparison_zhang_py.csv"))
        write_table(wins_vs_zhang_table(wins, zhang_ref["wins"]),
                    os.path.join(out_dir, "wins_zhang_py.csv"))
        print(f"\n{'Algorithm':<27} {'Zhang':>6} {'z':>7}  Within_2SE")
        for i, algo in enumerate(comparison["Algorithm"]):
            print(f"{algo:<27} {comparison['Zhang_Accuracy'][i]:>6.3f} "
                  f"{comparison['z'][i]:>+7.2f}  {bool(comparison['Within_2SE'][i])}")
    print(f"\nResults written to results/tables/{args.scenario}/")

    if args.diag_h10:
        diag_dir = os.path.join(out_dir, "diagnostics")
        os.makedirs(diag_dir, exist_ok=True)
        tables = h10_diagnostic_tables(results, zhang_ref)
        names = {"summary": "h10_centroid_py.csv",
                 "vs_zhang": "h10_centroid_vs_zhang_py.csv",
                 "paired": "h10_centroid_paired_py.csv"}
        print(f"\n{H10_COMMENT}")
        for key, table in tables.items():
            write_table(table, os.path.join(diag_dir, names[key]), comment=H10_COMMENT)
            print(f"  wrote diagnostics/{names[key]}")
