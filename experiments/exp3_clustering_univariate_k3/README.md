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
