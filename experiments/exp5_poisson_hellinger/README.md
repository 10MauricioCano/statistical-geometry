# Exp 5 — Clustering Poisson Distributions with Hellinger, k=3

**Status: Partially replicated — Zhang (2017) Table 9.1: K-Means + Hellinger is above Zhang and outside 2 SE in R and Python (open discrepancy); other rows mostly within 2 SE**

## Objective

Clusters empirical Poisson distributions with K-Means and hierarchical
clustering, comparing the Hellinger distance (Zhang 2017, eq. 4.2 / 10.4) with
the Euclidean distance between probability vectors (Zhang 2017, Sec. 9.1).

## Parameters

| Parameter | Value |
|-----------|-------|
| k         | 3     |
| t         | 100 distributions / cluster |
| n         | 30 samples / distribution  |
| replications | 100 Monte Carlo |
| seed      | 42 (argument of `run_replications`) |

One scenario (`R/scenarios.R`, `python/scenarios.py`):

| Scenario | λ₁ | λ₂ | λ₃ | Source |
|----------|----|----|----|--------|
| `zhang_t9_1` (default) | 6 | 8 | 10 | Zhang (2017), Sec. 9.1, p. 49 — replication |

Zhang's reference values (Table 9.1, p. 49; wins, pp. 49–50) live only in the
`zhang_reference` field of `zhang_t9_1`.

### Representation (H3)

Each distribution (n draws from a Poisson) is represented by its empirical pmf
over the integers `0..M`, where `M` is the maximum value observed in the
replication (value = count / n, so every row sums to 1); appending zero columns
changes neither distance. Check against Zhang's example (p. 48), with counts
read from Figs. 9.2(b) and 9.3: Hellinger 0.152 and Euclidean 0.0970, as in the
thesis (`tests/test_poisson_distances.{R,py}`).

## Results — `zhang_t9_1` (Zhang 2017, Table 9.1; seed 42, 100 reps)

Accuracy, mean ± SE; z = (replicated − Zhang) / sqrt(SE² + SE_Zhang²) (H6):

| Algorithm | Zhang (Table 9.1) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Hellinger | 0.7920 ± 0.0100 | 0.7993 ± 0.0087 | +0.55 | 0.8118 ± 0.0084 | +1.52 | yes / yes |
| Hierarchical + Euclidean | 0.6740 ± 0.0080 | 0.7016 ± 0.0087 | +2.33 | 0.6875 ± 0.0086 | +1.14 | no / yes |
| K-Means + Hellinger | 0.9220 ± 0.0040 | 0.9318 ± 0.0018 | +2.24 | 0.9348 ± 0.0015 | +2.99 | no / no |
| K-Means + Euclidean | 0.9010 ± 0.0040 | 0.9066 ± 0.0020 | +1.25 | 0.9034 ± 0.0023 | +0.52 | yes / yes |

Paired Hellinger vs Euclidean wins per replication, against Zhang (2017), pp. 49–50 (H5):

| Method | Zhang (pp. 49–50) | R wins / ties / losses | z_R | Python wins / ties / losses | z_Py | Within 2 SE (R / Py) |
|--------|-------------------|------------------------|-----|-----------------------------|------|----------------------|
| K-Means | 76/100 | 82 / 5 / 13 | +1.04 | 90 / 3 / 7 | +2.68 | yes / no |
| Hierarchical | 83/100 | 78 / 5 / 17 | -0.89 | 83 / 2 / 15 | +0.00 | yes / yes |

R–Python parity (M7), zhang_t9_1: max |z| = 1.24 in accuracy (K-Means + Hellinger) and 1.64 in paired wins (K-Means); all within 2 SE.

Multiple comparisons: of the 12 comparisons with Zhang (8 accuracy, 4 paired wins), the ones outside 2 SE in a single language (Hierarchical + Euclidean in R, z +2.33; K-Means wins in Python, z +2.68) are within 2 SE in the other language and R–Python parity holds; the only systematic discrepancy is K-Means + Hellinger.

## Open discrepancy (K-Means + Hellinger)

K-Means + Hellinger is above Zhang and outside 2 SE in both R and Python.

### H10 diagnostic — centroid of K-Means + Hellinger

The baseline centroid is the mean of the cluster's pmfs (eq. 6.2, p. 28; H10).
The diagnostic reruns K-Means + Hellinger on the same data with two other
centroids: the Hellinger-optimal centroid on the simplex, and Zhang's eq. 10.13
as printed. Opt-in, paired, RNG-neutral; it never replaces the baseline. z is
against Zhang (Table 9.1, K-Means + Hellinger); paired z is the paired
difference (diagnostic − baseline) over its SE.

| Diagnostic — not the baseline (zhang_t9_1) | R | z_R vs Zhang | paired z_R | Python | z_Py vs Zhang | paired z_Py |
|--------------------------------------------|---|--------------|------------|--------|---------------|-------------|
| K-Means + Hellinger (baseline, eq. 6.2 mean) | 0.9318 ± 0.0018 | +2.24 | — | 0.9348 ± 0.0015 | +2.99 | — |
| K-Means + Hellinger (diagnostic, optimal centroid) | 0.9428 ± 0.0013 | +4.95 | +6.69 | 0.9438 ± 0.0014 | +5.14 | +6.61 |
| K-Means + Hellinger (diagnostic, Zhang eq. 10.13 as printed) | 0.8116 ± 0.0143 | -7.41 | -8.54 | 0.9167 ± 0.0028 | -1.09 | -6.31 |

Verdicts:

- **Optimal centroid** — discarded: it moves K-Means + Hellinger further above Zhang (z_R = +4.95, z_Py = +5.14).
- **Eq. 10.13 as printed** — partial but inconclusive: within 2 SE of Zhang in Python (z = -1.09) but not in R (z = -7.41), and R–Python parity fails (z = +7.19) because the update does not minimise the objective (centroids off the simplex), so outcomes depend on implementation details; not investigated further.

Grouping integers into bins was not tested: the thesis gives no binning scheme,
and the p. 48 example is reproduced with one probability per integer.

### Note on Zhang (2017), eqs. 10.11–10.13 (pp. 56–57)

The derivation drops a factor 2 in the derivative (so z is multiplied by 4) and
omits the constraint `sum(z) = 1`. The correct Hellinger centroid is
`z_t = c_t^2 / sum_s c_s^2`, with `c_t = sum_j a_j sqrt(x_jt)`.

**Collateral result (not part of the replication):** the optimal centroid
improves K-Means + Hellinger over the eq. 6.2 mean centroid (paired z = +6.69 in R,
+6.61 in Python).

## Out of scope

- MDS (Sec. 9.2): the thesis shows only Fig. 9.6, with no numbers to compare against.

## Decisions applied

- **H3** — each distribution is its empirical pmf over `0..M`, `M` = maximum observed in the replication; no binning.
- **H4** — SE = standard deviation with n − 1 / sqrt(n_rep), identical in R and Python (`summarize_accuracy`, `experiments/common`).
- **H5** — paired wins: strict wins, ties (|difference| ≤ tol) and losses per replication; win rate vs Zhang pp. 49–50 with a binomial SE (`paired_wins`, `compare_wins_with_zhang`, `experiments/common`).
- **H6** — comparison with Zhang Table 9.1: z = Diff / SE_comb, match when |z| ≤ 2, inclusive (`compare_with_zhang`, `experiments/common`).
- **H7** — Python Euclidean K-Means uses random starts (`init="random"`, `n_init=10`), mirroring R `kmeans(nstart = 10)`.
- **H10** — K-Means + Hellinger centroid = mean of the cluster's pmfs (eq. 6.2, p. 28); the optimal and eq. 10.13 centroids exist only in the opt-in diagnostic.

## Running

```bash
# R (from repo root); scenario defaults to zhang_t9_1.
# If pandoc is not on PATH, prefix with:
#   RSTUDIO_PANDOC="/c/Program Files/RStudio/resources/app/bin/quarto/bin/tools"
Rscript -e "rmarkdown::render('experiments/exp5_poisson_hellinger/notebooks/exp5_poisson_hellinger.Rmd', params = list(scenario = 'zhang_t9_1'))"

# Python
python experiments/exp5_poisson_hellinger/python/clustering_poisson.py --scenario zhang_t9_1

# H10 diagnostic (opt-in; baseline outputs are unchanged)
Rscript -e "rmarkdown::render('experiments/exp5_poisson_hellinger/notebooks/exp5_poisson_hellinger.Rmd', params = list(scenario = 'zhang_t9_1', diag_h10 = TRUE))"
python experiments/exp5_poisson_hellinger/python/clustering_poisson.py --scenario zhang_t9_1 --diag-h10

# Tests
Rscript experiments/exp5_poisson_hellinger/tests/test_poisson_distances.R
python -I experiments/exp5_poisson_hellinger/tests/test_poisson_distances.py
```

## Files

- `R/scenarios.R` / `python/scenarios.py` — named scenario `zhang_t9_1` with `zhang_reference`
- `R/data_generation_poisson.R` / `python/data_generation_poisson.py` — Poisson draws and empirical pmf matrix (H3; Python requires a seeded `rng`)
- `R/clustering_poisson.R` / `python/clustering_poisson.py` — Hellinger and Euclidean matrices, K-Means + Hellinger, hierarchical clustering, label matching; `run_replications(..., seed, diag_h10)`; Python `--scenario`, `--diag-h10`
- `notebooks/exp5_poisson_hellinger.Rmd` — entry point (`params$scenario`, `params$diag_h10`)
- `tests/test_poisson_distances.{R,py}` — distance, p. 48 example, H3 and centroid tests
- `../common/` — shared reporting functions (H4, H5, H6)
- `results/tables/zhang_t9_1/`:
  - `replication_results_{R,py}.csv` — per-replication accuracy
  - `accuracy_summary_{R,py}.csv` — mean, SE, formatted
  - `paired_wins_{R,py}.csv` — wins / ties / losses per method
  - `comparison_zhang_{R,py}.csv`, `wins_zhang_{R,py}.csv` — comparison with Zhang Table 9.1 and pp. 49–50
- `results/tables/zhang_t9_1/diagnostics/` (H10, not the baseline):
  - `h10_centroid_{R,py}.csv`, `h10_centroid_vs_zhang_{R,py}.csv`, `h10_centroid_paired_{R,py}.csv`
