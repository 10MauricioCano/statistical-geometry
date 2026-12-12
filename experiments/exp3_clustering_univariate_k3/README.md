# Exp 3 — Clustering Univariate Gaussians, k=3

**Status: Replicated — matches Zhang (2017) Table 8.2 within 2 SE (R and Python)**

## Objective

Extends exp2 to k=3 clusters. With three Gaussian families having different
spreads, the Fisher-Rao metric captures both mean and variance separation,
demonstrating a measurable advantage over Euclidean distance.

## Parameters

| Parameter | Value |
|-----------|-------|
| k         | 3     |
| t         | 100 distributions / cluster |
| n         | 30 samples / distribution  |
| replications | 100 Monte Carlo |
| seed      | 42 (argument of `run_replications`) |

Two scenarios run through the same code (`R/scenarios.R`, `python/scenarios.py`):

| Scenario | (μ₁, σ₁) | (μ₂, σ₂) | (μ₃, σ₃) | Source |
|----------|----------|----------|----------|--------|
| `zhang_t8_2` (default) | (1, 1) | (1.5, 1.5) | (2, 1) | Zhang (2017), Ch. 8.2, p. 41, Table 8.2 — replication |
| `ext_mu123` | (1, 1.0) | (2, 1.5) | (3, 2.0) | Own extension — NOT a replication of Zhang |

Zhang's reference values (Table 8.2, p. 41; wins, p. 42) live only in the
`zhang_reference` field of the `zhang_t8_2` scenario.

## Results — `zhang_t8_2` (Zhang 2017, Table 8.2; seed 42, 100 reps)

Accuracy, mean ± SE; z = (replicated − Zhang) / sqrt(SE² + SE_Zhang²) (H6):

| Algorithm | Zhang (Table 8.2) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.9050 ± 0.0050 | 0.8973 ± 0.0068 | -0.91 | 0.8911 ± 0.0075 | -1.54 | yes / yes |
| Hierarchical + Euclidean | 0.8580 ± 0.0070 | 0.8461 ± 0.0076 | -1.15 | 0.8533 ± 0.0075 | -0.45 | yes / yes |
| K-Means + Fisher-Rao | 0.9610 ± 0.0010 | 0.9615 ± 0.0010 | +0.36 | 0.9598 ± 0.0011 | -0.81 | yes / yes |
| K-Means + Euclidean | 0.9400 ± 0.0010 | 0.9398 ± 0.0014 | -0.13 | 0.9396 ± 0.0013 | -0.24 | yes / yes |

Paired Fisher-Rao vs Euclidean wins per replication, against Zhang (2017), p. 42 (H5):

| Method | Zhang (p. 42) | R wins/ties/losses | z_R | Python wins/ties/losses | z_Py |
|--------|---------------|--------------------|-----|-------------------------|------|
| K-Means | 98/100 | 96 / 1 / 3 | -0.83 | 96 / 2 / 2 | -0.83 |
| Hierarchical | 70/100 | 71 / 0 / 29 | +0.16 | 68 / 2 / 30 | -0.31 |

R–Python parity (M7), zhang_t8_2: max |z| = 1.15 in accuracy (K-Means + Fisher-Rao) and 0.46 in paired wins (Hierarchical); all within 2 SE.

### H7 diagnostic — Euclidean K-Means with nstart = 1

Tests the hypothesis that Zhang used R's default `nstart = 1`. Opt-in, paired on
the same data, RNG-neutral; it never replaces the baseline (`nstart = 10`).

| Diagnostic — not the baseline (zhang_t8_2, K-Means + Euclidean) | R | z_R vs Zhang | Python | z_Py vs Zhang |
|------------------------------------------------------------------|---|--------------|--------|---------------|
| K-Means + Euclidean (baseline, nstart 10) | 0.9398 ± 0.0014 | -0.13 | 0.9396 ± 0.0013 | -0.24 |
| K-Means + Euclidean (diagnostic, nstart 1) | 0.9402 ± 0.0014 | +0.14 | 0.9399 ± 0.0014 | -0.06 |
| Paired difference (diag - baseline) | 0.0005 ± 0.0003 | — | 0.0003 ± 0.0004 | — |
| Paired: baseline better / ties / diagnostic better | 1 / 94 / 5 | — | 13 / 68 / 19 | — |

In exp3, nstart has no detectable effect (the paired difference is within 2 SE
of zero in both languages), so this scenario does not discriminate the
hypothesis; it is tested in exp4.

## Results — `ext_mu123` (own extension, NOT a replication; seed 42, 100 reps)

Accuracy, mean ± SE (Python SE now uses n − 1, as R):

| Algorithm | R | Python |
|-----------|---|--------|
| K-Means + Fisher-Rao | 0.9785 ± 0.0008 | 0.9788 ± 0.0009 |
| K-Means + Euclidean | 0.9653 ± 0.0014 | 0.9678 ± 0.0012 |
| Hierarchical + Fisher-Rao | 0.9407 ± 0.0051 | 0.9317 ± 0.0062 |
| Hierarchical + Euclidean | 0.8893 ± 0.0118 | 0.9008 ± 0.0098 |

Paired Fisher-Rao vs Euclidean wins, ties and losses per replication:

| Method | R wins/ties/losses | Python wins/ties/losses |
|--------|--------------------|-------------------------|
| K-Means | 85 / 10 / 5 (n = 100) | 88 / 7 / 5 (n = 100) |
| Hierarchical | 58 / 8 / 34 (n = 100) | 61 / 4 / 35 (n = 100) |

## Decisions applied

- **H4** — SE = standard deviation with n − 1 / sqrt(n_rep), identical in R and Python (`summarize_accuracy`, `experiments/common`).
- **H5** — paired wins: strict wins, ties (|difference| ≤ tol) and losses per replication; win rate vs Zhang p. 42 with a binomial SE (`paired_wins`, `compare_wins_with_zhang`, `experiments/common`).
- **H6** — comparison with Zhang Table 8.2: z = Diff / SE_comb, match when |z| ≤ 2, inclusive (`compare_with_zhang`, `experiments/common`).
- **H7** — Python Euclidean K-Means uses random starts (`init="random"`, `n_init=10`), mirroring R `kmeans(nstart = 10)`; the `nstart = 1` diagnostic is opt-in and reported with `experiments/common`.

## Running

```bash
# R (from repo root); scenario defaults to zhang_t8_2.
# If pandoc is not on PATH, prefix with:
#   RSTUDIO_PANDOC="/c/Program Files/RStudio/resources/app/bin/quarto/bin/tools"
Rscript -e "rmarkdown::render('experiments/exp3_clustering_univariate_k3/notebooks/exp3_clustering_k3.Rmd', params = list(scenario = 'zhang_t8_2'))"
Rscript -e "rmarkdown::render('experiments/exp3_clustering_univariate_k3/notebooks/exp3_clustering_k3.Rmd', params = list(scenario = 'ext_mu123'))"

# Python
python experiments/exp3_clustering_univariate_k3/python/clustering_k3.py --scenario zhang_t8_2
python experiments/exp3_clustering_univariate_k3/python/clustering_k3.py --scenario ext_mu123

# H7 diagnostic (opt-in; baseline outputs are unchanged)
Rscript -e "rmarkdown::render('experiments/exp3_clustering_univariate_k3/notebooks/exp3_clustering_k3.Rmd', params = list(scenario = 'zhang_t8_2', diag_km_eu_nstart = 1))"
python experiments/exp3_clustering_univariate_k3/python/clustering_k3.py --scenario zhang_t8_2 --diag-km-eu-nstart 1
```

## Files

- `R/scenarios.R` / `python/scenarios.py` — named scenarios (`zhang_t8_2` with `zhang_reference`, `ext_mu123`)
- `R/data_generation.R` — Zhang Ch.7 pipeline (same as exp2)
- `R/clustering_k3.R`   — clustering functions with k=3 label matching; `run_replications(..., seed, km_eu_nstart_diag)`
- `python/data_generation.py` — mirrors R implementation (requires a seeded `rng`)
- `python/clustering_k3.py`   — mirrors R implementation; `--scenario`, `--diag-km-eu-nstart`
- `notebooks/exp3_clustering_k3.Rmd` — entry point (`params$scenario`, `params$diag_km_eu_nstart`)
- `../common/` — shared reporting functions (H4, H5, H6)
- `results/tables/<scenario>/`:
  - `replication_results_{R,py}.csv` — per-replication accuracy
  - `accuracy_summary_{R,py}.csv` — mean, SE, formatted
  - `paired_wins_{R,py}.csv` — wins / ties / losses per method
  - `comparison_zhang_{R,py}.csv`, `wins_zhang_{R,py}.csv` — only for scenarios with a Zhang reference
- `results/tables/zhang_t8_2/diagnostics/` (H7, not the baseline):
  - `h7_km_eu_nstart1_{R,py}.csv`, `h7_km_eu_nstart1_vs_zhang_{R,py}.csv`, `h7_km_eu_nstart1_paired_{R,py}.csv`

## Extension (phase 1b, not a replication of Zhang 2017): q-Gaussian data

**Question.** Does the Fisher-Rao advantage over Euclidean (Table 8.2 setting) hold when the data are not
Gaussian but keep the same mean and variance: lighter tails with compact support (q = 0.3, 0.7) or heavy
tails (q = 1.5)? This is a misspecification study: the Gaussian Fisher-Rao distance on
(`mu_hat`, `sigma_hat`) is kept.

**Design.** `zhang_t8_2` parameters, k = 3, t = 100, n = 30, 100 replications, seed 42 per scenario.
Data from `qGaussian::rqgauss` (`meth = "Box-Muller"`, `qGaussian 0.1.8`) in R and a port of the same
algorithm in Python, with the variance-matched scale `sig = sd*sqrt((5-3q)/(3-q))`, so `sigma_list` stays
the true standard deviation. Estimators, distances and reporting are unchanged. Scenarios
`ext_qgauss_q03` / `ext_qgauss_q07` / `ext_qgauss_q15`, run by the loop `run_ext_qgauss()`. The reference
q = 1 is read from the existing `zhang_t8_2` CSVs (independent samples, `rnorm` / `rng.normal` generator).

**Reading criterion (fixed before running).** For each q and method, z of the paired Fisher-Rao − Euclidean
difference (`z_diff`, the `.z_score` rule) gives the category: `maintained` if `z_diff > 2 + 1e-9`,
`reversed` if `z_diff < -2 - 1e-9`, `no_difference` otherwise (the inclusive slack of `.within_2se`). The
verdict requires the same category in R and in Python; otherwise it is `inconclusive`. Wins and the
comparisons with q = 1 are descriptive.

**Table 1 — accuracy and paired difference** (`results/tables/ext_qgauss_summary_{R,py}.csv`):

| q | Scenario | Method | Fisher-Rao acc ± SE (R / Py) | Euclidean acc ± SE (R / Py) | FR − Eu ± SE (R / Py) | z_diff (R / Py) | Category (R / Py) | Verdict |
|---|----------|--------|------------------------------|-----------------------------|-----------------------|-----------------|-------------------|---------|
| 0.3 | `ext_qgauss_q03` | K-Means | 0.976 ± 0.001 / 0.978 ± 0.001 | 0.949 ± 0.001 / 0.951 ± 0.001 | 0.028 ± 0.001 / 0.028 ± 0.001 | +26.95 / +26.56 | maintained / maintained | maintained |
| 0.3 | `ext_qgauss_q03` | Hierarchical | 0.925 ± 0.008 / 0.930 ± 0.006 | 0.860 ± 0.009 / 0.860 ± 0.010 | 0.065 ± 0.011 / 0.070 ± 0.010 | +6.05 / +6.72 | maintained / maintained | maintained |
| 0.7 | `ext_qgauss_q07` | K-Means | 0.971 ± 0.001 / 0.973 ± 0.001 | 0.946 ± 0.001 / 0.947 ± 0.001 | 0.025 ± 0.001 / 0.026 ± 0.001 | +22.59 / +23.74 | maintained / maintained | maintained |
| 0.7 | `ext_qgauss_q07` | Hierarchical | 0.920 ± 0.005 / 0.914 ± 0.007 | 0.865 ± 0.008 / 0.855 ± 0.009 | 0.055 ± 0.010 / 0.059 ± 0.009 | +5.76 / +6.32 | maintained / maintained | maintained |
| 1 | `zhang_t8_2` | K-Means | 0.962 ± 0.001 / 0.960 ± 0.001 | 0.940 ± 0.001 / 0.940 ± 0.001 | 0.022 ± 0.001 / 0.020 ± 0.001 | +18.72 / +17.51 | maintained / maintained | maintained |
| 1 | `zhang_t8_2` | Hierarchical | 0.897 ± 0.007 / 0.891 ± 0.007 | 0.846 ± 0.008 / 0.853 ± 0.008 | 0.051 ± 0.010 / 0.038 ± 0.010 | +5.25 / +3.61 | maintained / maintained | maintained |
| 1.5 | `ext_qgauss_q15` | K-Means | 0.820 ± 0.003 / 0.825 ± 0.003 | 0.760 ± 0.005 / 0.766 ± 0.006 | 0.060 ± 0.005 / 0.060 ± 0.005 | +12.74 / +12.24 | maintained / maintained | maintained |
| 1.5 | `ext_qgauss_q15` | Hierarchical | 0.672 ± 0.011 / 0.671 ± 0.012 | 0.464 ± 0.014 / 0.467 ± 0.014 | 0.208 ± 0.013 / 0.204 ± 0.013 | +15.58 / +15.36 | maintained / maintained | maintained |

**Table 2 — paired wins per replication** (descriptive):

| q | Method | FR wins / ties / Eu wins (R) | FR wins / ties / Eu wins (Py) |
|---|--------|------------------------------|-------------------------------|
| 0.3 | K-Means | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.3 | Hierarchical | 75 / 2 / 23 | 81 / 0 / 19 |
| 0.7 | K-Means | 100 / 0 / 0 | 98 / 2 / 0 |
| 0.7 | Hierarchical | 72 / 4 / 24 | 74 / 1 / 25 |
| 1 | K-Means | 96 / 1 / 3 | 96 / 2 / 2 |
| 1 | Hierarchical | 71 / 0 / 29 | 68 / 2 / 30 |
| 1.5 | K-Means | 90 / 2 / 8 | 94 / 0 / 6 |
| 1.5 | Hierarchical | 94 / 0 / 6 | 97 / 0 / 3 |

**Table 3 — change vs the reference q = 1, same method** (descriptive; independent SEs):

| q | Method | ddiff_vs_ref (R / Py) | z_diff_vs_ref (R / Py) | dfr_vs_ref (R / Py) | z_fr_vs_ref (R / Py) | deu_vs_ref (R / Py) | z_eu_vs_ref (R / Py) |
|---|--------|-----------------------|------------------------|---------------------|----------------------|---------------------|----------------------|
| 0.3 | K-Means | +0.006 / +0.007 | +3.89 / +4.80 | +0.015 / +0.018 | +11.21 / +13.94 | +0.009 / +0.011 | +4.69 / +5.93 |
| 0.3 | Hierarchical | +0.014 / +0.033 | +0.98 / +2.21 | +0.028 / +0.039 | +2.71 / +4.00 | +0.014 / +0.006 | +1.18 / +0.51 |
| 0.7 | K-Means | +0.004 / +0.006 | +2.25 / +3.72 | +0.009 / +0.013 | +6.76 / +9.30 | +0.006 / +0.007 | +2.88 / +3.77 |
| 0.7 | Hierarchical | +0.004 / +0.021 | +0.28 / +1.51 | +0.023 / +0.023 | +2.68 / +2.19 | +0.019 / +0.001 | +1.74 / +0.12 |
| 1.5 | K-Means | +0.038 / +0.039 | +7.86 / +7.87 | -0.142 / -0.135 | -42.72 / -41.68 | -0.180 / -0.174 | -31.95 / -29.72 |
| 1.5 | Hierarchical | +0.157 / +0.166 | +9.49 / +9.83 | -0.225 / -0.220 | -17.09 / -15.41 | -0.382 / -0.386 | -24.54 / -24.52 |

R–Python parity (M7): max |z| = 1.55 over acc_fr, acc_eu and diff_mean (q = 0.7, K-Means, acc_fr); same category in R and Python in 8 of 8 rows.

Result: under the reading criterion, the Fisher-Rao advantage over Euclidean is maintained in R and in Python for every q tested (0.3, 0.7, 1.5) and for both methods, as at the reference q = 1.

**Descriptive notes** (no causal reading):

- q = 1.5: accuracy is lower than at q = 1 for both distances (Table 3, R / Py): dfr_vs_ref = -0.142 / -0.135 (K-Means) and -0.225 / -0.220 (Hierarchical); deu_vs_ref = -0.180 / -0.174 and -0.382 / -0.386. The paired difference is larger than at q = 1: ddiff_vs_ref = +0.038 / +0.039 (z +7.86 / +7.87) and +0.157 / +0.166 (z +9.49 / +9.83).
- q = 0.3 and 0.7: dfr_vs_ref, deu_vs_ref and ddiff_vs_ref are positive for both methods in R and in Python (Table 3).

**How to reproduce.**

```bash
# R: loop over the ext_qgauss_* scenarios, then the summary (prefix RSTUDIO_PANDOC=... if pandoc is not on PATH)
Rscript -e 'exp <- normalizePath("experiments/exp3_clustering_univariate_k3"); source(file.path(exp, "..", "common", "R", "reporting.R")); source(file.path(exp, "R", "scenarios.R")); source(file.path(exp, "R", "ext_qgauss.R")); run_ext_qgauss(exp)'

# Python: same loop and summary (--scenarios for a subset, --summarize-only to rebuild the summary)
python experiments/exp3_clustering_univariate_k3/python/ext_qgauss.py

# Tests
Rscript experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.R
python -I experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.py
Rscript experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_summary.R
python -I experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_summary.py
```
