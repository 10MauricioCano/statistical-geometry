# Exp 2 — Clustering Univariate Gaussians, k=2

**Status: Replicated — matches Zhang (2017) Table 8.1 within 2 SE (R and Python)**

## Objective

Base verification experiment: K-Means and hierarchical clustering of univariate
Gaussian parameter estimates (μ̂, σ̂), comparing Fisher-Rao and Euclidean
distance on two Gaussian families (Zhang 2017, Sec. 8.1).

## Parameters

| Parameter | Value |
|-----------|-------|
| k         | 2     |
| t         | 100 distributions / cluster |
| n         | 30 samples / distribution  |
| replications | 100 Monte Carlo |
| seed      | 42 (argument of `run_replications`) |

One scenario (`R/scenarios.R`, `python/scenarios.py`):

| Scenario | (μ₁, σ₁) | (μ₂, σ₂) | Source |
|----------|----------|----------|--------|
| `zhang_t8_1` (default) | (1, 1.5) | (2, 1.5) | Zhang (2017), Sec. 8.1, p. 39 — replication |

Zhang's reference values (Table 8.1, p. 39) live only in the `zhang_reference`
field of `zhang_t8_1`, as printed (see H9).

## Results — `zhang_t8_1` (Zhang 2017, Table 8.1; seed 42, 100 reps)

Accuracy, mean ± SE; z = (replicated − Zhang) / sqrt(SE² + SE_Zhang²) (H6):

| Algorithm | Zhang (Table 8.1) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.9040 ± 0.0060 | 0.9162 ± 0.0059 | +1.45 | 0.9115 ± 0.0069 | +0.82 | yes / yes |
| Hierarchical + Euclidean | 0.9220 ± 0.0060 | 0.9160 ± 0.0073 | -0.64 | 0.9205 ± 0.0062 | -0.17 | yes / yes |
| K-Means + Fisher-Rao | 0.9650 ± 0.0010 | 0.9657 ± 0.0014 | +0.38 | 0.9651 ± 0.0012 | +0.06 | yes / yes |
| K-Means + Euclidean | 0.9650 ± 0.0100 | 0.9658 ± 0.0014 | +0.08 | 0.9652 ± 0.0013 | +0.02 | yes / yes |

R–Python parity (M7), zhang_t8_1: max |z| = 0.52 in accuracy (Hierarchical + Fisher-Rao); all within 2 SE.

Zhang does not report paired wins for Table 8.1, so none are compared (H5).

H9 (sensitivity): Table 8.1 prints K-Means + Euclidean as 0.965 ± 0.01, likely a typo for 0.001; with Zhang_SE = 0.001 (sensitivity, not the official comparison) z_R = +0.49, z_Py = +0.12, still within 2 SE.

H2 (single-linkage diagnostic): not triggered: hierarchical rows within 2 SE.

## Decisions applied

- **H4** — SE = standard deviation with n − 1 / sqrt(n_rep), identical in R and Python (`summarize_accuracy`, `experiments/common`).
- **H6** — comparison with Zhang Table 8.1: z = Diff / SE_comb, match when |z| ≤ 2, inclusive (`compare_with_zhang`, `experiments/common`).
- **H7** — Python Euclidean K-Means uses random starts (`init="random"`, `n_init=10`), mirroring R `kmeans(nstart = 10)`; Python km_eu changed in 3 of 100 replications.
- **H9** — Zhang's values are used as printed in the official comparison; the SE sensitivity for K-Means + Euclidean is written only to `diagnostics/`.

## Running

```bash
# R (from repo root); scenario defaults to zhang_t8_1.
# If pandoc is not on PATH, prefix with:
#   RSTUDIO_PANDOC="/c/Program Files/RStudio/resources/app/bin/quarto/bin/tools"
Rscript -e "rmarkdown::render('experiments/exp2_clustering_univariate_k2/notebooks/exp2_clustering_k2.Rmd', params = list(scenario = 'zhang_t8_1'))"

# Python
python experiments/exp2_clustering_univariate_k2/python/clustering_k2.py --scenario zhang_t8_1
```

## Files

- `R/scenarios.R` / `python/scenarios.py` — named scenario `zhang_t8_1` with `zhang_reference`
- `R/data_generation.R` — Zhang Ch.7 pipeline
- `R/clustering_k2.R` — clustering functions with k=2 label matching; `run_replications(..., seed)`
- `python/data_generation.py` — mirrors R implementation (requires a seeded `rng`)
- `python/clustering_k2.py` — mirrors R implementation; `--scenario`
- `notebooks/exp2_clustering_k2.Rmd` — entry point (`params$scenario`)
- `../common/` — shared reporting functions (H4, H6)
- `results/tables/zhang_t8_1/`:
  - `replication_results_{R,py}.csv` — per-replication accuracy
  - `accuracy_summary_{R,py}.csv` — mean, SE, formatted
  - `comparison_zhang_{R,py}.csv` — comparison with Zhang Table 8.1
- `results/tables/zhang_t8_1/diagnostics/` (H9 sensitivity, not the official comparison):
  - `h9_km_eu_se_0p001_{R,py}.csv`
