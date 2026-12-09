# Exp 3 — Clustering Univariate Gaussians, k=3

**Status: in revision** — the Zhang (2017) Table 8.2 replication is pending.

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
| seed      | 42    |

Two scenarios run through the same code (`R/scenarios.R`, `python/scenarios.py`):

| Scenario | (μ₁, σ₁) | (μ₂, σ₂) | (μ₃, σ₃) | Source |
|----------|----------|----------|----------|--------|
| `zhang_t8_2` (default) | (1, 1) | (1.5, 1.5) | (2, 1) | Zhang (2017), Ch. 8.2, p. 41, Table 8.2 — replication pending |
| `ext_mu123` | (1, 1.0) | (2, 1.5) | (3, 2.0) | Own extension — NOT a replication of Zhang |

In `ext_mu123`, varying σ values (1.0, 1.5, 2.0) make Fisher-Rao non-trivially
different from Euclidean distance — the metric accounts for the geometry of the
Gaussian statistical manifold, not just parameter-space proximity.

## Results — `ext_mu123` (own extension; seed=42, 100 reps)

| Algorithm | R | Python |
|-----------|---|--------|
| K-Means + Fisher-Rao      | 0.978 ± 0.001 | 0.979 ± 0.001 |
| K-Means + Euclidean       | 0.965 ± 0.001 | 0.968 ± 0.001 |
| Hierarchical + Fisher-Rao | 0.941 ± 0.005 | 0.932 ± 0.006 |
| Hierarchical + Euclidean  | 0.889 ± 0.012 | 0.901 ± 0.010 |

Fisher-Rao > Euclidean in all four conditions. Win rates (R): K-Means 85/100,
Hierarchical 58/100.

## Running

```bash
# R (from repo root); scenario defaults to zhang_t8_2
Rscript -e "rmarkdown::render('experiments/exp3_clustering_univariate_k3/notebooks/exp3_clustering_k3.Rmd', params = list(scenario = 'ext_mu123'))"

# Python
python experiments/exp3_clustering_univariate_k3/python/clustering_k3.py --scenario ext_mu123
```

## Files

- `R/scenarios.R` / `python/scenarios.py` — named scenarios (`zhang_t8_2`, `ext_mu123`)
- `R/data_generation.R` — Zhang Ch.7 pipeline (same as exp2)
- `R/clustering_k3.R`   — clustering functions with k=3 label-matching
- `python/data_generation.py` — mirrors R implementation
- `python/clustering_k3.py`   — mirrors R implementation; `--scenario` flag
- `notebooks/exp3_clustering_k3.Rmd` — entry point (`params$scenario`), renders accuracy table
- `results/tables/<scenario>/` — `replication_results_{R,py}.csv`, `accuracy_summary_{R,py}.csv`
