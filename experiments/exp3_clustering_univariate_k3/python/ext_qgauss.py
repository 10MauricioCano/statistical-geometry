# ============================================================
# File: python/ext_qgauss.py
# Experiment: exp3_clustering_univariate_k3
# Description: q-Gaussian extension (phase 1b, NOT a replication of Zhang 2017):
#              loop over the ext_qgauss_* scenarios and paired Fisher-Rao vs
#              Euclidean summary (mirrors R/ext_qgauss.R)
# Reference: decisions E1, E3, E4, E5; H4, H5 (experiments/common)
# ============================================================
# Every path is built from exp_dir; nothing depends on the working directory.

import argparse
import csv
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "python"))
sys.path.insert(0, HERE)
from reporting import _z_score, paired_wins, summarize_accuracy  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

# Paired FR-vs-Euclidean comparisons: Method -> (Fisher-Rao column, Euclidean column)
EXT_QGAUSS_PAIRS = {"K-Means": ("km_fr", "km_eu"), "Hierarchical": ("hc_fr", "hc_eu")}
EXT_QGAUSS_REFERENCE = "zhang_t8_2"   # normal data, read as q = 1
EXP_DIR = os.path.normpath(os.path.join(HERE, ".."))
SUMMARY_COLS = ["scenario", "q", "role", "Method", "acc_fr", "se_fr", "acc_eu", "se_eu",
                "diff_mean", "diff_se", "z_diff", "category", "n", "fr_wins", "ties", "eu_wins"]
VS_REF_COLS = ["dfr_vs_ref", "z_fr_vs_ref", "deu_vs_ref", "z_eu_vs_ref", "ddiff_vs_ref", "z_diff_vs_ref"]


def ext_qgauss_scenarios(scenarios: Mapping[str, dict] = SCENARIOS) -> list[str]:
    """Names of the scenarios with family == "qgauss", by ascending q."""
    qg = [name for name, s in scenarios.items() if s.get("family") == "qgauss"]
    return sorted(qg, key=lambda name: scenarios[name]["q"])


def classify_fr_advantage(z: float) -> str:
    """Reading criterion fixed before running, on z of the paired FR - Euclidean difference.

    Same inclusive 1e-9 slack as _within_2se (experiments/common).
    """
    if z > 2 + 1e-9:
        return "maintained"
    if z < -2 - 1e-9:
        return "reversed"
    return "no_difference"


def summarize_fr_eu(
    results: Mapping[str, Sequence[float]], scenario: str, q: float, role: str
) -> dict[str, list]:
    """Two rows (K-Means, Hierarchical) of the paired FR-vs-Euclidean summary.

    results: columns km_fr, km_eu, hc_fr, hc_eu (one value per replication). Accuracies and
    SE from summarize_accuracy (H4); paired difference d = fr - eu (summarize_accuracy over d);
    z_diff with the _z_score rule; category (classify_fr_advantage); paired wins (H5).
    """
    out: dict[str, list] = {c: [] for c in SUMMARY_COLS}
    for method, (fr_col, eu_col) in EXT_QGAUSS_PAIRS.items():
        fr = np.asarray(results[fr_col], dtype=float)
        eu = np.asarray(results[eu_col], dtype=float)
        acc = summarize_accuracy({"fr": fr, "eu": eu, "d": fr - eu}, {"fr": "fr", "eu": "eu", "d": "d"})
        z = float(_z_score(acc["Accuracy"][2], acc["SE"][2]))
        w = paired_wins(fr, eu)
        row = {"scenario": scenario, "q": float(q), "role": role, "Method": method,
               "acc_fr": float(acc["Accuracy"][0]), "se_fr": float(acc["SE"][0]),
               "acc_eu": float(acc["Accuracy"][1]), "se_eu": float(acc["SE"][1]),
               "diff_mean": float(acc["Accuracy"][2]), "diff_se": float(acc["SE"][2]),
               "z_diff": z, "category": classify_fr_advantage(z),
               "n": w["n"], "fr_wins": w["fr_wins"], "ties": w["ties"], "eu_wins": w["eu_wins"]}
        for c in SUMMARY_COLS:
            out[c].append(row[c])
    return out


def ext_qgauss_summary(
    results_by_scenario: Mapping[str, Mapping[str, Sequence[float]]],
    q_by_scenario: Mapping[str, float],
    reference: str = EXT_QGAUSS_REFERENCE,
) -> dict[str, list]:
    """Pure function: paired FR-vs-Euclidean summary of the reference and the extension scenarios.

    The reference row gets q = 1 and role "reference"; the others role "extension".
    Descriptive changes vs the reference of the same Method, independent SEs:
    d*_vs_ref = value - value_ref, z*_vs_ref = d*_vs_ref / sqrt(se^2 + se_ref^2), for acc_fr,
    acc_eu and diff_mean; NaN (written "NA") in the reference rows.
    Order: ascending q; within each q, K-Means then Hierarchical.
    """
    if reference not in results_by_scenario:
        raise KeyError(f"reference '{reference}' not in results_by_scenario")
    parts = [summarize_fr_eu(results_by_scenario[reference], reference, 1.0, "reference")]
    for s in results_by_scenario:
        if s != reference:
            parts.append(summarize_fr_eu(results_by_scenario[s], s, q_by_scenario[s], "extension"))
    rows = [{c: p[c][i] for c in SUMMARY_COLS} for p in parts for i in range(len(p["Method"]))]
    ref = {r["Method"]: r for r in rows if r["role"] == "reference"}
    for r in rows:
        rr = ref[r["Method"]]
        for d_col, z_col, v, se in (("dfr_vs_ref", "z_fr_vs_ref", "acc_fr", "se_fr"),
                                    ("deu_vs_ref", "z_eu_vs_ref", "acc_eu", "se_eu"),
                                    ("ddiff_vs_ref", "z_diff_vs_ref", "diff_mean", "diff_se")):
            if r["role"] == "reference":
                r[d_col], r[z_col] = math.nan, math.nan
            else:
                d = r[v] - rr[v]
                r[d_col] = d
                r[z_col] = float(_z_score(d, math.sqrt(r[se] ** 2 + rr[se] ** 2)))
    order = list(EXT_QGAUSS_PAIRS)
    rows.sort(key=lambda r: (r["q"], order.index(r["Method"])))
    return {c: [r[c] for r in rows] for c in SUMMARY_COLS + VS_REF_COLS}


def _read_replications(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cols = [c for pair in EXT_QGAUSS_PAIRS.values() for c in pair]
    return {c: np.array([float(r[c]) for r in rows]) for c in cols}


def _na_cell(v: object) -> object:
    """NaN -> "NA" and +/-inf -> "Inf"/"-Inf", as R's write.csv writes them."""
    if isinstance(v, float) and math.isnan(v):
        return "NA"
    if isinstance(v, float) and math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return v


def consolidate_ext_qgauss(
    exp_dir: str = EXP_DIR, lang: str = "py", scenarios: Sequence[str] | None = None,
    reference: str = EXT_QGAUSS_REFERENCE,
) -> dict[str, list]:
    """Read the reference (existing CSVs, not re-run) and q-Gaussian replication results;
    write results/tables/ext_qgauss_summary_<lang>.csv (NaN written as "NA", full-precision floats).
    """
    from clustering_k3 import write_table  # noqa: PLC0415

    if lang not in ("R", "py"):
        raise ValueError('lang must be "R" or "py"')
    scenarios = ext_qgauss_scenarios() if scenarios is None else list(scenarios)
    tables = os.path.join(exp_dir, "results", "tables")
    results = {s: _read_replications(os.path.join(tables, s, f"replication_results_{lang}.csv"))
               for s in [reference, *scenarios]}
    q_by = {s: SCENARIOS[s]["q"] for s in scenarios}
    summary = ext_qgauss_summary(results, q_by, reference=reference)
    write_table({c: [_na_cell(v) for v in col] for c, col in summary.items()},
                os.path.join(tables, f"ext_qgauss_summary_{lang}.csv"))
    return summary


def run_ext_qgauss(exp_dir: str = EXP_DIR, scenarios: Sequence[str] | None = None) -> dict[str, list]:
    """The loop (decision E5): one clustering_k3.py run per named scenario, then the summary.

    Each scenario resets the RNG with set.seed(seed = 42) inside run_replications()
    (np.random.default_rng(seed) in Python), so each q is reproducible on its own,
    independent of loop order.
    """
    scenarios = ext_qgauss_scenarios() if scenarios is None else list(scenarios)
    script = os.path.join(exp_dir, "python", "clustering_k3.py")
    for s in scenarios:
        subprocess.run([sys.executable, script, "--scenario", s], check=True)
    return consolidate_ext_qgauss(exp_dir, "py", scenarios=scenarios)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Exp 3 q-Gaussian extension (phase 1b, not a replication of Zhang 2017)")
    parser.add_argument("--scenarios", nargs="+", default=None, choices=ext_qgauss_scenarios(),
                        help="optional subset of the ext_qgauss_* scenarios (default: all)")
    parser.add_argument("--summarize-only", action="store_true",
                        help="skip the runs; only rebuild ext_qgauss_summary_py.csv from existing CSVs")
    args = parser.parse_args()
    if args.summarize_only:
        consolidate_ext_qgauss(EXP_DIR, "py", scenarios=args.scenarios)
    else:
        run_ext_qgauss(EXP_DIR, scenarios=args.scenarios)
    print("Summary written to results/tables/ext_qgauss_summary_py.csv")
