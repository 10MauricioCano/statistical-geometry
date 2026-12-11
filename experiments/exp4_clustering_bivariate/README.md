# Exp 4 — Clustering Bivariate Gaussians, k=3

**Status: Partially replicated — hierarchical rows match Zhang (2017) Table 8.3 within 2 SE; both K-Means rows are outside 2 SE in R and Python (open discrepancy)**

## Objective

Extends exp3 to bivariate Gaussians with diagonal covariance (Zhang 2017, Sec. 8.3).
The parameter space is 3D: (μ, σ₁, σ₂). The bivariate Fisher-Rao distance
(eq. 8.2) is a sum of two hyperbolic geodesic terms, one per dimension.

## Parameters

| Parameter | Value |
|-----------|-------|
| k         | 3     |
| t         | 100 distributions / cluster |
| n         | 30 samples / distribution  |
| replications | 100 Monte Carlo |
| seed      | 42 (argument of `run_replications`) |

One scenario (`R/scenarios.R`, `python/scenarios.py`):

| Scenario | Cluster parameters (μ, σ₁, σ₂) | Source |
|----------|--------------------------------|--------|
| `zhang_t8_3` (default) | (1.0, 1.0, 2.0), (1.5, 1.5, 2.5), (2.0, 2.0, 3.0) | Zhang (2017), Sec. 8.3, p. 43 — replication |

Covariance: Σ = diag(σ₁², σ₂²); same μ for both dimensions. Zhang's reference
values (Table 8.3, p. 45) live only in the `zhang_reference` field of `zhang_t8_3`.

## Results — `zhang_t8_3` (Zhang 2017, Table 8.3; seed 42, 100 reps)

Accuracy, mean ± SE; z = (replicated − Zhang) / sqrt(SE² + SE_Zhang²) (H6):

| Algorithm | Zhang (Table 8.3) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.8600 ± 0.0080 | 0.8487 ± 0.0090 | -0.94 | 0.8572 ± 0.0091 | -0.23 | yes / yes |
| Hierarchical + Euclidean | 0.7160 ± 0.0120 | 0.7329 ± 0.0128 | +0.96 | 0.7176 ± 0.0125 | +0.09 | yes / yes |
| K-Means + Fisher-Rao | 0.9370 ± 0.0010 | 0.9413 ± 0.0014 | +2.50 | 0.9431 ± 0.0014 | +3.53 | no / no |
| K-Means + Euclidean | 0.8770 ± 0.0030 | 0.9110 ± 0.0020 | +9.40 | 0.9112 ± 0.0022 | +9.15 | no / no |

R–Python parity (M7), zhang_t8_3: max |z| = 0.94 in accuracy (K-Means + Fisher-Rao); all within 2 SE.

Zhang does not report paired wins for Table 8.3, so none are compared (H5).

## Open discrepancy (K-Means)

Both K-Means rows are above Zhang and outside 2 SE, in R and in Python; the
hierarchical rows match.

### D-A diagnostic — single start in both k-means

Tests the hypothesis that Zhang used a single start in both k-means (Fisher-Rao
and Euclidean). Opt-in, paired on the same data, RNG-neutral; it never replaces
the baseline. z is against Zhang (Table 8.3) for accuracy rows and against 0 for
paired-difference rows.

| Diagnostic — not the baseline (zhang_t8_3) | R | z_R | Python | z_Py |
|--------------------------------------------|---|-----|--------|------|
| K-Means + Fisher-Rao (baseline, 10 starts) | 0.9413 ± 0.0014 | +2.50 | 0.9431 ± 0.0014 | +3.53 |
| K-Means + Fisher-Rao (diagnostic, 1 start) | 0.9407 ± 0.0014 | +2.17 | 0.9398 ± 0.0033 | +0.79 |
| Paired difference FR (diag - baseline) | -0.0005 ± 0.0004 | -1.46 | -0.0034 ± 0.0032 | -1.07 |
| K-Means + Euclidean (baseline, 10 starts) | 0.9110 ± 0.0020 | +9.40 | 0.9112 ± 0.0022 | +9.15 |
| K-Means + Euclidean (diagnostic, 1 start) | 0.9107 ± 0.0021 | +9.15 | 0.9111 ± 0.0024 | +8.92 |
| Paired difference Euclidean (diag - baseline) | -0.0004 ± 0.0006 | -0.57 | -0.0001 ± 0.0013 | -0.08 |
| Paired, K-Means + Fisher-Rao: baseline better / ties / diagnostic better | 17 / 73 / 10 | — | 17 / 70 / 13 | — |
| Paired, K-Means + Euclidean: baseline better / ties / diagnostic better | 6 / 85 / 9 | — | 30 / 45 / 25 | — |

Verdict: discarded. A single start does not close the gap: K-Means + Euclidean
stays outside 2 SE of Zhang in both languages, and no paired difference is
distinguishable from zero. The single-start Fisher-Rao row falls within 2 SE of
Zhang in Python but not in R.

### Causes ruled out

- **knitr cache** — with the cache removed, the R CSVs are reproduced bit for bit.
- **Monte Carlo variance** — K-Means + Euclidean is at z ≈ 9 from Zhang in both R and Python.
- **A single language** — R and Python agree within 2 SE on every row (M7).
- **Python bugs** — full 3! label matching and a required seeded RNG changed 0 of 400 per-replication values.
- **Number of starts** — the D-A diagnostic above.

H8 (not tested): the estimator of μ, (x̄₁ + x̄₂)/2, is not fixed by Zhang
(eq. 8.1, p. 43); it was not tested because the natural alternatives do not
produce a gap of this size, and a noisier one would also lower the hierarchical rows.

## Decisions applied

- **H4** — SE = standard deviation with n − 1 / sqrt(n_rep), identical in R and Python (`summarize_accuracy`, `experiments/common`).
- **H6** — comparison with Zhang Table 8.3: z = Diff / SE_comb, match when |z| ≤ 2, inclusive (`compare_with_zhang`, `experiments/common`).
- **H7** — Python Euclidean K-Means uses random starts (`init="random"`, `n_init=10`), mirroring R `kmeans(nstart = 10)`; Python km_eu changed in 11 of 100 replications.
- **D-A** — opt-in single-start diagnostic for both k-means, paired on the same data and RNG-neutral; written only to `diagnostics/`.
- **H8** — the μ estimator is not fixed by Zhang; kept as is and not tested (see above).

## Running

```bash
# R (from repo root); scenario defaults to zhang_t8_3.
# If pandoc is not on PATH, prefix with:
#   RSTUDIO_PANDOC="/c/Program Files/RStudio/resources/app/bin/quarto/bin/tools"
Rscript -e "rmarkdown::render('experiments/exp4_clustering_bivariate/notebooks/exp4_clustering_bivariate.Rmd', params = list(scenario = 'zhang_t8_3'))"

# Python
python experiments/exp4_clustering_bivariate/python/clustering_bivariate.py --scenario zhang_t8_3

# D-A diagnostic (opt-in; baseline outputs are unchanged)
Rscript -e "rmarkdown::render('experiments/exp4_clustering_bivariate/notebooks/exp4_clustering_bivariate.Rmd', params = list(scenario = 'zhang_t8_3', diag_km_nstart = 1))"
python experiments/exp4_clustering_bivariate/python/clustering_bivariate.py --scenario zhang_t8_3 --diag-km-nstart 1
```

## Files

- `R/scenarios.R` / `python/scenarios.py` — named scenario `zhang_t8_3` with `zhang_reference`
- `R/data_generation_bivariate.R` — bivariate Gaussian pipeline (diagonal covariance)
- `R/clustering_bivariate.R` — vectorised bivariate FR + Euclidean clustering; `run_replications(..., seed, km_nstart_diag)`
- `python/data_generation_bivariate.py` — mirrors R (requires a seeded `rng`)
- `python/clustering_bivariate.py` — mirrors R; `--scenario`, `--diag-km-nstart`
- `notebooks/exp4_clustering_bivariate.Rmd` — entry point (`params$scenario`, `params$diag_km_nstart`)
- `../common/` — shared reporting functions (H4, H6)
- `results/tables/zhang_t8_3/`:
  - `replication_results_{R,py}.csv` — per-replication accuracy
  - `accuracy_summary_{R,py}.csv` — mean, SE, formatted
  - `comparison_zhang_{R,py}.csv` — comparison with Zhang Table 8.3
- `results/tables/zhang_t8_3/diagnostics/` (D-A, not the baseline):
  - `h7_kmeans_nstart1_{R,py}.csv`, `h7_kmeans_nstart1_vs_zhang_{R,py}.csv`, `h7_kmeans_nstart1_paired_{R,py}.csv`
