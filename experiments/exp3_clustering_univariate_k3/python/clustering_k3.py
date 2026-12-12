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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../common/python"))
from reporting import (  # noqa: E402
    compare_wins_with_zhang,
    compare_with_zhang,
    paired_wins,
    summarize_accuracy,
)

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
    km_eu_nstart_diag: int | None = None,
    family: str = "normal",
    q: float | None = None,
) -> dict[str, np.ndarray]:
    """Run n_rep Monte Carlo replications; return dict of accuracy arrays.

    Defaults are the zhang_t8_2 scenario (Zhang 2017, Table 8.2).
    km_eu_nstart_diag (default None = off): H7 diagnostic; adds key "km_eu_diag".
    family / q: generating family, passed to generate_dataset ("normal" default;
    "qgauss" is the phase 1b extension).
    """
    if not (len(mu_list) == len(sigma_list) == k):
        raise ValueError(
            f"len(mu_list)={len(mu_list)}, len(sigma_list)={len(sigma_list)} must both equal k={k}"
        )
    if km_eu_nstart_diag is not None and km_eu_nstart_diag < 1:
        raise ValueError("km_eu_nstart_diag must be None or >= 1")
    rng     = np.random.default_rng(seed)
    km_fr   = np.empty(n_rep)
    km_eu   = np.empty(n_rep)
    hc_fr   = np.empty(n_rep)
    hc_eu   = np.empty(n_rep)
    # H7 diagnostic RNG: separate stream, so the main rng sequence is untouched.
    diag_rng   = np.random.default_rng([seed, 7]) if km_eu_nstart_diag is not None else None
    km_eu_diag = np.empty(n_rep) if km_eu_nstart_diag is not None else None

    from sklearn.cluster import KMeans  # noqa: PLC0415

    for r in range(n_rep):
        dat         = generate_dataset(mu_list, sigma_list, t=t, n=n, rng=rng,
                                       family=family, q=q)
        true_labels = dat["cluster"]
        pts         = np.column_stack([dat["mu_hat"], dat["sigma_hat"]])

        fr_dist = fisher_rao_dist_matrix(dat)
        eu_dist = euclidean_dist_matrix(dat)

        km_fr_pred  = kmeans_fr(dat, k=k, rng=rng)
        # H7: random starts, mirroring R stats::kmeans(nstart = 10); Lloyd vs
        # Hartigan-Wong residual difference monitored under M7.
        eu_km_pred  = KMeans(n_clusters=k, init="random", n_init=10,
                             random_state=int(rng.integers(1_000_000))).fit_predict(pts) + 1

        # H7 diagnostic: tests the hypothesis that Zhang used R's default nstart = 1;
        # never replaces the baseline (nstart = 10). Same pts; RNG from diag_rng only.
        if km_eu_nstart_diag is not None:
            diag_pred = KMeans(n_clusters=k, init="random", n_init=km_eu_nstart_diag,
                               random_state=int(diag_rng.integers(1_000_000))
                               ).fit_predict(pts) + 1
            km_eu_diag[r] = match_accuracy_k3(true_labels, diag_pred)

        km_fr[r] = match_accuracy_k3(true_labels, km_fr_pred)
        km_eu[r] = match_accuracy_k3(true_labels, eu_km_pred)
        hc_fr[r] = match_accuracy_k3(true_labels, hclust_custom(fr_dist, k=k, method=hclust_method))
        hc_eu[r] = match_accuracy_k3(true_labels, hclust_custom(eu_dist, k=k, method=hclust_method))

    out = {"km_fr": km_fr, "km_eu": km_eu, "hc_fr": hc_fr, "hc_eu": hc_eu}
    if km_eu_diag is not None:
        out["km_eu_diag"] = km_eu_diag
    return out


# --- Summary and output ------------------------------------------------------

ALGORITHMS = {
    "K-Means + Fisher-Rao":      "km_fr",
    "K-Means + Euclidean":        "km_eu",
    "Hierarchical + Fisher-Rao":  "hc_fr",
    "Hierarchical + Euclidean":   "hc_eu",
}


# Paired FR-vs-Euclidean comparisons: Method -> (Fisher-Rao column, Euclidean column)
WIN_PAIRS = {
    "K-Means":      ("km_fr", "km_eu"),
    "Hierarchical": ("hc_fr", "hc_eu"),
}


def paired_wins_table(results: dict[str, np.ndarray]) -> dict[str, list]:
    """Strict wins and ties per method (decision H5, experiments/common paired_wins).

    Returns columns Method, n, fr_wins, ties, eu_wins (same as paired_wins_R.csv).
    """
    table: dict[str, list] = {"Method": [], "n": [], "fr_wins": [], "ties": [], "eu_wins": []}
    for method, (fr_col, eu_col) in WIN_PAIRS.items():
        w = paired_wins(results[fr_col], results[eu_col])
        table["Method"].append(method)
        for key in ("n", "fr_wins", "ties", "eu_wins"):
            table[key].append(w[key])
    return table


def wins_vs_zhang_table(
    wins: dict[str, list], zhang_wins: dict[str, Sequence]
) -> dict[str, list]:
    """FR win rate vs Zhang (2017), p. 42 (decision H5, compare_wins_with_zhang).

    Returns columns Method, fr_wins, n, zhang_wins, zhang_n, p, p_Z, Diff, SE_comb, z,
    Within_2SE (same as wins_zhang_R.csv).
    """
    cols = ["Method", "fr_wins", "n", "zhang_wins", "zhang_n",
            "p", "p_Z", "Diff", "SE_comb", "z", "Within_2SE"]
    table: dict[str, list] = {c: [] for c in cols}
    zhang_methods = list(zhang_wins["Method"])
    for method, fr_wins, n in zip(wins["Method"], wins["fr_wins"], wins["n"]):
        j = zhang_methods.index(method)
        z_wins, z_n = zhang_wins["zhang_wins"][j], zhang_wins["zhang_n"][j]
        cw = compare_wins_with_zhang(fr_wins, n, z_wins, z_n)
        row = {"Method": method, "fr_wins": fr_wins, "n": n,
               "zhang_wins": z_wins, "zhang_n": z_n, **cw}
        for c in cols:
            table[c].append(row[c])
    return table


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


H7_COMMENT = "DIAGNOSTIC (H7) — not the baseline"


def h7_diagnostic_tables(
    results: dict[str, np.ndarray], n_diag: int, zhang_ref: dict | None
) -> dict[str, dict[str, list | np.ndarray]]:
    """H7 diagnostic tables (baseline nstart 10 vs diagnostic nstart n_diag).

    H7 diagnostic: tests the hypothesis that Zhang used R's default nstart = 1;
    never replaces the baseline (nstart = 10). Uses experiments/common only:
    summarize_accuracy (H4), compare_with_zhang (H6), paired_wins (H5).
    """
    lbl_base = "K-Means + Euclidean (baseline, nstart 10)"
    lbl_diag = f"K-Means + Euclidean (diagnostic, nstart {n_diag})"
    diag_results = {
        "km_eu": results["km_eu"],
        "km_eu_diag": results["km_eu_diag"],
        "diff": results["km_eu_diag"] - results["km_eu"],
    }
    summary = summarize_accuracy(diag_results, {
        lbl_base: "km_eu",
        lbl_diag: "km_eu_diag",
        "Paired difference (diag - baseline)": "diff",
    })
    tables: dict[str, dict[str, list | np.ndarray]] = {"summary": summary}
    if zhang_ref is not None:
        acc = zhang_ref["accuracy"]
        j = list(acc["Algorithm"]).index("K-Means + Euclidean")
        tables["vs_zhang"] = compare_with_zhang(summary, {
            "Algorithm": [lbl_base, lbl_diag],
            "Zhang_Accuracy": [acc["Zhang_Accuracy"][j]] * 2,
            "Zhang_SE": [acc["Zhang_SE"][j]] * 2,
        })
    pw = paired_wins(results["km_eu"], results["km_eu_diag"])
    tables["paired"] = {"n": [pw["n"]], "baseline_better": [pw["fr_wins"]],
                        "ties": [pw["ties"]], "diag_better": [pw["eu_wins"]]}
    return tables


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


# --- Entry point -------------------------------------------------------------

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Exp 3: clustering univariate Gaussians, k=3")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, choices=list(SCENARIOS))
    parser.add_argument("--diag-km-eu-nstart", type=int, default=None, metavar="N",
                        help="H7 diagnostic (opt-in): Euclidean k-means with N random starts")
    args     = parser.parse_args()
    scenario = get_scenario(args.scenario)

    family   = scenario.get("family", "normal")   # absent = "normal"
    q        = scenario.get("q")                   # absent = None

    print(f"Scenario {args.scenario}: {scenario['description']}")
    if family == "qgauss":
        print(f"Data: family = {family}, q = {q:g} (variance-matched; phase 1b extension, "
              "not a replication of Zhang 2017)")
    print("Running Monte Carlo replications (k=3, t=100, n=30)…")
    results = run_replications(scenario["mu_list"], scenario["sigma_list"],
                               km_eu_nstart_diag=args.diag_km_eu_nstart,
                               family=family, q=q)
    summary = summarize_accuracy(results, ALGORITHMS)   # decision H4 (experiments/common)
    wins    = paired_wins_table(results)                 # decision H5 (experiments/common)
    zhang_ref = scenario["zhang_reference"]              # None: not a replication

    print(f"\n{'Algorithm':<30}  {'Replicated (mean ± SE)':>22}")
    print("-" * 56)
    for algo, rep in zip(summary["Algorithm"], summary["Replicated"]):
        print(f"{algo:<30}  {rep:>22}")

    print(f"\n{'Method':<14} {'n':>4} {'fr_wins':>8} {'ties':>5} {'eu_wins':>8}")
    for i, method in enumerate(wins["Method"]):
        print(f"{method:<14} {wins['n'][i]:>4} {wins['fr_wins'][i]:>8} "
              f"{wins['ties'][i]:>5} {wins['eu_wins'][i]:>8}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "tables", args.scenario)
    write_results(results, summary, out_dir)
    write_table(wins, os.path.join(out_dir, "paired_wins_py.csv"))
    if zhang_ref is not None:
        # Decision H6: accuracy vs Zhang (2017) Table 8.2, p. 41; H5: wins vs p. 42
        write_table(compare_with_zhang(summary, zhang_ref["accuracy"]),
                    os.path.join(out_dir, "comparison_zhang_py.csv"))
        write_table(wins_vs_zhang_table(wins, zhang_ref["wins"]),
                    os.path.join(out_dir, "wins_zhang_py.csv"))
    print(f"\nResults written to results/tables/{args.scenario}/")

    if args.diag_km_eu_nstart is not None:
        n_diag   = args.diag_km_eu_nstart
        diag_dir = os.path.join(out_dir, "diagnostics")
        os.makedirs(diag_dir, exist_ok=True)
        tables = h7_diagnostic_tables(results, n_diag, zhang_ref)
        names = {"summary": f"h7_km_eu_nstart{n_diag}_py.csv",
                 "vs_zhang": f"h7_km_eu_nstart{n_diag}_vs_zhang_py.csv",
                 "paired": f"h7_km_eu_nstart{n_diag}_paired_py.csv"}
        print(f"\n{H7_COMMENT}")
        for key, table in tables.items():
            write_table(table, os.path.join(diag_dir, names[key]), comment=H7_COMMENT)
            print(f"  wrote diagnostics/{names[key]}")
