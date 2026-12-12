# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project Overview

This project has two intertwined objectives:

**1. Replicate Zhang (2017)** — implement the information-geometry experiments from:

> Bo Zhang (2017). *Machine Learning on Statistical Manifold*. Harvey Mudd College Senior Thesis.

The thesis applies information geometry to ML, replacing Euclidean distance with Fisher-Rao and Hellinger distances when clustering probability distributions.

**2. Build a production ML system** — design and implement the full system following:

> Chip Huyen (2022). *Designing Machine Learning Systems*. O'Reilly Media.

The Huyen framework covers the complete ML lifecycle: data engineering, training data, feature engineering, model development, deployment, monitoring, continual learning, and MLOps infrastructure. The geometric distances from Zhang (exp1–exp6) serve as the algorithmic core; Huyen's framework guides how that core is packaged into a reliable, scalable, maintainable, and adaptable production system.

The forked reference repo lives at `github.com/10MauricioCano/dmls-book` (upstream: `github.com/chiphuyen/dmls-book`). It contains chapter summaries, an MLOps tools catalog, and resources — consult it when making system design decisions.

**Immediate scope**: replicate experiments exp1 → exp6 in order. Stay faithful to Zhang's exact parameters unless explicitly told otherwise. System design work (Huyen) follows once the algorithmic layer is verified.

---

## Commands

### R

```bash
# Source a function file (no side effects — functions only)
Rscript -e "source('experiments/exp1_distances/R/distances.R')"

# Run an experiment notebook
Rscript -e "rmarkdown::render('experiments/exp1_distances/notebooks/exp1_sanity_checks.Rmd')"
# render requires pandoc; if it is not on PATH, prefix the command with RStudio's bundled copy:
#   RSTUDIO_PANDOC="/c/Program Files/RStudio/resources/app/bin/quarto/bin/tools" Rscript -e "rmarkdown::render(...)"

# Install required packages (run once)
Rscript -e "install.packages(c('ggplot2', 'cluster', 'MASS', 'rmarkdown'))"

# Lint a file
Rscript -e "lintr::lint('experiments/exp1_distances/R/distances.R')"

# Tests — exp3 q-Gaussian sampler (phase 1b extension, not a Zhang replication; needs qGaussian 0.1.8)
Rscript experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.R
```

### Python

```bash
# Set up venv (run once, from repo root)
python -m venv .venv
source .venv/Scripts/activate          # Git Bash on Windows
pip install -r requirements.txt        # Python 3.14.4; pinned numpy, scipy, scikit-learn
pip install numpy scipy matplotlib scikit-learn jupyter

# Run distance sanity checks (module has no __main__, import and call directly)
python -c "from experiments.exp1_distances.python.distances import fisher_rao_univariate as f; print(f(0,1,0,2))"

# Run a clustering experiment driver (prints replicated accuracy table, ~seconds)
python experiments/exp3_clustering_univariate_k3/python/clustering_k3.py
python experiments/exp4_clustering_bivariate/python/clustering_bivariate.py

# Tests — exp3 q-Gaussian sampler (phase 1b extension, not a Zhang replication)
python -I experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.py
```

There is no test runner, CI config, `.lintr`, or `requirements.txt` in the repo yet. "Tests" are the sanity checks embedded in each experiment's notebook plus the `if __name__ == "__main__"` driver in each `python/*.py` clustering script (which prints a replicated-vs-Zhang accuracy table instead of asserting). R `*.R` files have no equivalent driver — they're function-defs only per the coding standard below; run them via a notebook or `Rscript -e "source(...); <call>"`.

### Shell note
Use **Git Bash** syntax for all shell commands. Do NOT use WSL or PowerShell syntax. The user is on Windows 11.

---

## Repository Structure

Each experiment follows this layout:

```
experiments/expN_name/
├── README.md          ← objective, parameters, expected results
├── R/
│   └── *.R            ← pure functions (NO side effects at top level)
├── python/
│   └── *.py           ← mirrors the R implementation
├── notebooks/
│   └── *.Rmd or *.ipynb
└── results/
    └── figures/, tables/
```

---

## Cross-Experiment Dependencies

Experiments exp2–exp6 call functions from exp1. **knitr sets the working directory to the notebook's own folder**, so paths in `.Rmd` files are relative to `notebooks/`. R/ function files contain no `source()` calls — the notebook is the sole entry point.

**R** (from a notebook at `expN_*/notebooks/`):
```r
source("../../exp1_distances/R/distances.R")   # 2 levels up to experiments/
source("../R/data_generation.R")               # sibling R/ folder
```

**Python** (from `expN_*/python/`, uses `__file__` so path is always correct):
```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../exp1_distances/python"))
from distances import fisher_rao_univariate, fisher_rao_bivariate, hellinger_discrete
```

**exp1 function API**:
```
# R
fisher_rao_univariate(mu1, sigma1, mu2, sigma2)   # scalars → scalar
fisher_rao_bivariate(mu1, sigma1, mu2, sigma2)    # sigma = c(s1, s2) → scalar
hellinger_discrete(p, q)                          # vectors → scalar, auto-normalizes

# Python (same names; sigma1/sigma2 are np.ndarray of length 2 for bivariate)
```

---

## Architecture

Every experiment past exp1 builds on the same three-layer pipeline, duplicated in parallel `R/` and `python/` files with matching function names:

1. **Data generation** (`data_generation*.{R,py}`) — draws `n` samples per distribution from the true generating distribution, reduces each sample to an estimated parameter tuple (e.g. `(mu_hat, sigma_hat)`), and repeats `t` times per cluster. Output is the object-to-cluster: `k*t` estimated parameter points plus their ground-truth cluster label (Zhang Ch.7 pipeline).
2. **Distance matrices** (`fisher_rao_dist_matrix`, `euclidean_dist_matrix`, …) — pairwise distance over the estimated-parameter points, computed once for hierarchical clustering. K-Means recomputes distances to centroids each iteration instead of using the full matrix.
3. **Clustering + scoring** (`kmeans_fr`, `hclust_custom`, `match_accuracy_k3`, `run_replications`) — runs K-Means (custom Fisher-Rao/Hellinger variant, best-of-`n_init` restarts) and `scipy`/R `hclust`-based hierarchical clustering, scores against ground truth via best-of-`k!` label-permutation accuracy (`match_accuracy_k3` — only tractable because k ≤ 3), then loops the whole pipeline `n_rep` times (default 100) for mean ± SE.

Conventions to preserve when extending this pattern (e.g. for exp5/exp6):

- **Cluster labels are 1-indexed** in both languages (`cluster_arr = j + 1` in Python, matching R's native 1-indexing) — a deliberate cross-language convention, not an oversight.
- **Python passes parameter sets as `dict[str, np.ndarray]`** (e.g. `{"mu_hat": ..., "sigma_hat": ...}`); **R passes the equivalent as a `data.frame`** with the same column names. Function signatures mirror each other but are not literally identical in shape.
- **Centroid updates use the arithmetic mean of estimated parameters**, not a true Fréchet mean — valid for well-separated clusters (Zhang Ch.7/8; Selim & Ismail 1984). Exp6's closed-form Hellinger centroid (eq. 10.12) is the one place an exact centroid formula is required instead.
- **Cross-experiment imports use a `sys.path.insert` hack**, not a package/module install — e.g. exp3/exp4 python files insert `../../exp1_distances/python` onto `sys.path` to import `distances.py`. Follow this same relative-path pattern rather than introducing a package structure, unless asked to refactor it.
- Bivariate distance code (exp4) inlines and vectorizes the pairwise Fisher-Rao formula (`_fr_bivariate_pair_arrays`) rather than calling `fisher_rao_bivariate` in a loop, for performance over `k*t` points — follow this vectorized-over-numpy-arrays style for any new bivariate/multivariate distance work rather than the naive nested-loop form used in exp1's reference implementation.

**Shared reporting module — `experiments/common/`** (decisions H4, H5, H6). `R/reporting.R` and `python/reporting.py` hold the same pure functions (no I/O, no RNG): `summarize_accuracy` (mean, SE with n−1, H4), `compare_with_zhang` (Diff, SE_comb, z, Within_2SE vs Zhang's table, H6), `paired_wins` and `compare_wins_with_zhang` (paired FR-vs-Euclidean wins/ties, H5). Tests: `Rscript experiments/common/R/tests/test_reporting.R`, `python -I experiments/common/python/tests/test_reporting.py`.

```r
source("../../common/R/reporting.R")   # from expN_*/notebooks/
```
```python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../common/python"))   # from expN_*/python/
from reporting import summarize_accuracy, compare_with_zhang, paired_wins, compare_wins_with_zhang
```

---

## Experiment Roadmap

Work **strictly in order** — each experiment depends on the previous.

### Exp 1 — Statistical Distance Functions
**Branch**: `exp1-distances`

Implement three distance functions:

**Fisher-Rao univariate** (Costa 2015 eq.9 / Zhang eq.4.11):
```
d_F(P,Q) = sqrt(2) * ln( (F + (μ1-μ2)² + 2(σ1²+σ2²)) / (4σ1σ2) )
where F = sqrt( [(μ1-μ2)²+2(σ1-σ2)²] * [(μ1-μ2)²+2(σ1+σ2)²] )
Same-mean special case: d_F = sqrt(2)*|ln(σ2/σ1)|
```

**Fisher-Rao bivariate diagonal** (Zhang eq.4.12 / 8.2):
```
d_F(θ1,θ2) = sqrt( 2 * sum_{i=1}^{2} [ln((A_i + B_i)² / (4·σ1i·σ2i))]² )
where Δμ = (μ1 - μ2) / sqrt(2)
      A_i = sqrt( Δμ² + (σ1i + σ2i)² )
      B_i = sqrt( Δμ² + (σ1i - σ2i)² )
Numerically stable: avoids A² - B² cancellation when σ1i ≈ σ2i.
```

**Hellinger discrete** (Zhang eq.5.1):
```
d_H(p,q) = sqrt( (1/2) * sum_j (sqrt(p_j) - sqrt(q_j))² )
```

Required sanity checks:
- `d(P, P) == 0`
- `d(P, Q) == d(Q, P)`
- `d_F((0,1),(0,2)) ≈ 0.9802` (= sqrt(2)*ln2)
- Distances increase as distributions diverge
- `σ → 0` implies `d_F → ∞`

---

### Exp 2 — Clustering Univariate Gaussians, k=2
**Branch**: `exp2-alineacion`  |  Requires: exp1

**Parameters (Zhang Sec. 8.1, p. 39)**:
- k=2, t=100, n=30, 100 replications, seed 42 (argument of `run_replications`)
- True params, scenario `zhang_t8_1`: (μ1,σ1)=(1,1.5) and (μ2,σ2)=(2,1.5)

**Accuracy — `zhang_t8_1` vs Zhang Table 8.1, p. 39 (seed 42, 100 reps; H6)**:

| Algorithm | Zhang (Table 8.1) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.9040 ± 0.0060 | 0.9162 ± 0.0059 | +1.45 | 0.9115 ± 0.0069 | +0.82 | yes / yes |
| Hierarchical + Euclidean | 0.9220 ± 0.0060 | 0.9160 ± 0.0073 | -0.64 | 0.9205 ± 0.0062 | -0.17 | yes / yes |
| K-Means + Fisher-Rao | 0.9650 ± 0.0010 | 0.9657 ± 0.0014 | +0.38 | 0.9651 ± 0.0012 | +0.06 | yes / yes |
| K-Means + Euclidean | 0.9650 ± 0.0100 | 0.9658 ± 0.0014 | +0.08 | 0.9652 ± 0.0013 | +0.02 | yes / yes |

H9 (sensitivity, in `results/tables/zhang_t8_1/diagnostics/`): Table 8.1 prints K-Means + Euclidean as 0.965 ± 0.01, likely a typo for 0.001; with Zhang_SE = 0.001 (sensitivity, not the official comparison) z_R = +0.49, z_Py = +0.12, still within 2 SE.

H2 (single-linkage diagnostic): not triggered: hierarchical rows within 2 SE.

---

### Exp 3 — Clustering Univariate Gaussians, k=3
**Branch**: `exp3-replica-tabla-8-2`  |  Requires: exp2

Same setup as exp2 but k=3; t=100, n=30, 100 replications, seed 42 (argument of `run_replications`). Two scenarios share the same code (`R/scenarios.R`, `python/scenarios.py`): `zhang_t8_2` (default) = Zhang Table 8.2 (Ch. 8.2, p. 41): (μ,σ) = (1,1), (1.5,1.5), (2,1); `ext_mu123` = own extension, NOT a Zhang replication: (1,1.0), (2,1.5), (3,2.0). Zhang's reference values live in the `zhang_reference` field of `zhang_t8_2`.

**Required packages (exp3)**: those of the Coding Standards, plus R `qGaussian` (0.1.8), only for the `ext_qgauss_*` scenarios.

**Accuracy — `zhang_t8_2` vs Zhang Table 8.2 (seed 42, 100 reps; H6)**:

| Algorithm | Zhang (Table 8.2) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.9050 ± 0.0050 | 0.8973 ± 0.0068 | -0.91 | 0.8911 ± 0.0075 | -1.54 | yes / yes |
| Hierarchical + Euclidean | 0.8580 ± 0.0070 | 0.8461 ± 0.0076 | -1.15 | 0.8533 ± 0.0075 | -0.45 | yes / yes |
| K-Means + Fisher-Rao | 0.9610 ± 0.0010 | 0.9615 ± 0.0010 | +0.36 | 0.9598 ± 0.0011 | -0.81 | yes / yes |
| K-Means + Euclidean | 0.9400 ± 0.0010 | 0.9398 ± 0.0014 | -0.13 | 0.9396 ± 0.0013 | -0.24 | yes / yes |

**Paired wins — `zhang_t8_2` vs Zhang p. 42 (H5)**:

| Method | Zhang (p. 42) | R wins/ties/losses | z_R | Python wins/ties/losses | z_Py |
|--------|---------------|--------------------|-----|-------------------------|------|
| K-Means | 98/100 | 96 / 1 / 3 | -0.83 | 96 / 2 / 2 | -0.83 |
| Hierarchical | 70/100 | 71 / 0 / 29 | +0.16 | 68 / 2 / 30 | -0.31 |

R–Python parity (M7), zhang_t8_2: max |z| = 1.15 in accuracy (K-Means + Fisher-Rao) and 0.46 in paired wins (Hierarchical); all within 2 SE. H7 diagnostic (Euclidean K-Means with `nstart = 1`, opt-in, in `results/tables/zhang_t8_2/diagnostics/`): no detectable effect in exp3, so it does not discriminate the hypothesis; tested in exp4.

**Extension `ext_mu123`** (own extension, not a replication): Fisher-Rao beats Euclidean in mean accuracy for both methods in R and Python; per-replication wins/ties/losses (K-Means, Hierarchical) are in `results/tables/ext_mu123/paired_wins_{R,py}.csv` and in the exp3 README.

**Extension `ext_qgauss_q03` / `ext_qgauss_q07` / `ext_qgauss_q15`** (phase 1b, own extension, NOT a Zhang replication): q-Gaussian data (q = 0.3, 0.7, 1.5) with the `zhang_t8_2` parameters, variance-matched; estimators, distances and reporting unchanged; loop `run_ext_qgauss()`, summary `results/tables/ext_qgauss_summary_{R,py}.csv` with `zhang_t8_2` as the q = 1 reference. Reading criterion fixed before running: category of `z_diff` (paired Fisher-Rao − Euclidean) with the inclusive `1e-9` slack, same category in R and in Python. Result: the Fisher-Rao advantage is maintained for every q and both methods in R and Python. R–Python parity (M7): max |z| = 1.55 (q = 0.7, K-Means, acc_fr); same category in 8 of 8 rows. Tables in the exp3 README.

---

### Exp 4 — Clustering Bivariate Gaussians, k=3
**Branch**: `exp4-alineacion`  |  Requires: exp1 (bivariate formula)

**Parameters (Zhang Sec. 8.3, p. 43)**:
- k=3, t=100, n=30, 100 replications, seed 42 (argument of `run_replications`)
- True params, scenario `zhang_t8_3`: (μ,σ1,σ2) = (1.0, 1.0, 2.0), (1.5, 1.5, 2.5), (2.0, 2.0, 3.0)
- Diagonal covariance Σ = diag(σ1², σ2²), same μ for both components

**Accuracy — `zhang_t8_3` vs Zhang Table 8.3, p. 45 (seed 42, 100 reps; H6)**:

| Algorithm | Zhang (Table 8.3) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Fisher-Rao | 0.8600 ± 0.0080 | 0.8487 ± 0.0090 | -0.94 | 0.8572 ± 0.0091 | -0.23 | yes / yes |
| Hierarchical + Euclidean | 0.7160 ± 0.0120 | 0.7329 ± 0.0128 | +0.96 | 0.7176 ± 0.0125 | +0.09 | yes / yes |
| K-Means + Fisher-Rao | 0.9370 ± 0.0010 | 0.9413 ± 0.0014 | +2.50 | 0.9431 ± 0.0014 | +3.53 | no / no |
| K-Means + Euclidean | 0.8770 ± 0.0030 | 0.9110 ± 0.0020 | +9.40 | 0.9112 ± 0.0022 | +9.15 | no / no |

D-A diagnostic (single start in both k-means, opt-in, in `results/tables/zhang_t8_3/diagnostics/`): discarded — K-Means + Euclidean stays outside 2 SE with a single start (z_R = +9.15, z_Py = +8.92) and no paired difference is distinguishable from zero.

Open discrepancy: both K-Means rows are above Zhang and outside 2 SE in R and Python; ruled out: knitr cache, Monte Carlo variance, a single language, Python bugs, number of starts (see the exp4 README).

---

### Exp 5 — Clustering Poisson with Hellinger
**Branch**: `exp5-poisson-hellinger`  |  Requires: exp1 (Hellinger)

**Parameters (Zhang Sec. 9.1, p. 49)**:
- k=3, t=100, n=30, 100 replications, seed 42 (argument of `run_replications`)
- True params, scenario `zhang_t9_1`: λ1=6, λ2=8, λ3=10; each distribution is its empirical pmf over `0..M`, `M` = maximum observed in the replication (H3)

**Accuracy — `zhang_t9_1` vs Zhang Table 9.1, p. 49 (seed 42, 100 reps; H6)**:

| Algorithm | Zhang (Table 9.1) | R | z_R | Python | z_Py | Within 2 SE (R / Py) |
|-----------|-------------------|---|-----|--------|------|----------------------|
| Hierarchical + Hellinger | 0.7920 ± 0.0100 | 0.7993 ± 0.0087 | +0.55 | 0.8118 ± 0.0084 | +1.52 | yes / yes |
| Hierarchical + Euclidean | 0.6740 ± 0.0080 | 0.7016 ± 0.0087 | +2.33 | 0.6875 ± 0.0086 | +1.14 | no / yes |
| K-Means + Hellinger | 0.9220 ± 0.0040 | 0.9318 ± 0.0018 | +2.24 | 0.9348 ± 0.0015 | +2.99 | no / no |
| K-Means + Euclidean | 0.9010 ± 0.0040 | 0.9066 ± 0.0020 | +1.25 | 0.9034 ± 0.0023 | +0.52 | yes / yes |

**Paired wins — `zhang_t9_1` vs Zhang pp. 49–50 (H5)**:

| Method | Zhang (pp. 49–50) | R wins / ties / losses | z_R | Python wins / ties / losses | z_Py | Within 2 SE (R / Py) |
|--------|-------------------|------------------------|-----|-----------------------------|------|----------------------|
| K-Means | 76/100 | 82 / 5 / 13 | +1.04 | 90 / 3 / 7 | +2.68 | yes / no |
| Hierarchical | 83/100 | 78 / 5 / 17 | -0.89 | 83 / 2 / 15 | +0.00 | yes / yes |

R–Python parity (M7), zhang_t9_1: max |z| = 1.24 in accuracy (K-Means + Hellinger) and 1.64 in paired wins (K-Means); all within 2 SE.

H10 diagnostic (centroid of K-Means + Hellinger, opt-in, in `results/tables/zhang_t9_1/diagnostics/`): optimal centroid discarded (z_R = +4.95, z_Py = +5.14); eq. 10.13 as printed partial but inconclusive (z_R = -7.41, z_Py = -1.09; R–Python parity z = +7.19).

Open discrepancy: K-Means + Hellinger is above Zhang and outside 2 SE in R and Python (z_R = +2.24, z_Py = +2.99); see the exp5 README.

---

### Exp 6 — Convergence of K-Means with Hellinger

Out of scope: Zhang (2017) Ch. 10 is a proof without empirical results; note eq. 10.11–10.13 algebra error (see exp5 README).

---

## Data Generation Pipeline (Zhang Ch.7)

Used in exp2–exp5:

```
For each cluster k = 1..K:
  Fix true θ_k = (μ_k, σ_k)
  For each repetition i = 1..t:
    Draw n samples from N(μ_k, σ_k²)
    Estimate θ̂_k^(i) = (sample_mean, sample_sd)   ← one point in parameter space

Object to cluster = all K×t estimated points (unlabeled)
Ground truth      = which cluster each point came from
```

**Accuracy** = 1 − misclassified/total. Report mean ± SE across 100 replications.

**Centroid note**: Following Zhang (eq. 6.5), the Fisher-Rao k-means centroid is the arithmetic mean of the estimated parameters, NOT the Fréchet mean (iterative geodesic average); see the Architecture conventions above. For Hellinger, a closed form exists (eq.10.12).

---

## Coding Standards

### R
- Seeds: in exp3 the seed is an argument of `run_replications()` (`seed = 42`, applied inside via `set.seed(seed)`); exp2 and exp4 keep `set.seed(42)` at the top of the script until their alignment PRs
- `R/` files contain only function definitions — no side effects at top level
- Notebooks (`.Rmd`) are the entry points that call those functions
- `ggplot2` for all plots; save with `ggsave()` to `results/figures/`
- Return data frames, not printed output
- Required packages: `ggplot2`, `cluster`, `MASS`

Standard file header:
```r
# ============================================================
# File: R/distances.R
# Experiment: exp1_distances
# Description: Core statistical distance functions
# Reference: Zhang (2017) Ch.4; Costa et al. (2015)
# ============================================================
```

### Python
- Mirror R function signatures exactly
- Type hints on all functions
- Docstring must cite equation (e.g., `Zhang 2017, eq. 4.11`)
- Required packages: `numpy`, `scipy`, `matplotlib`, `scikit-learn`

Standard file header:
```python
# ============================================================
# File: python/distances.py
# Experiment: exp1_distances
# Description: Core statistical distance functions
# Reference: Zhang (2017) Ch.4; Costa et al. (2015)
# ============================================================
```

### Both languages
- Never hardcode parameters — pass as function arguments with Zhang defaults
- Comment every non-obvious formula with its equation number from the source
- Reproduce Zhang's tables before writing any visualization code

---

## Git Workflow

Branch flow: `expN-*` → `main` (one direction only).

```bash
# Start an experiment
git checkout main && git pull origin main
git checkout -b exp1-distances

# Commit format
git commit -m "exp1(R): implement fisher_rao_univariate() — passes sanity checks"
# scope(lang): description
# scope = exp1..exp6 | docs | infra
# lang  = R | python | omit if both

# Finish → open PR on GitHub: expN-* → main (squash merge)
git push origin exp1-distances
```

Milestones on `main`: v0.1 (exp1), v0.2 (exp2+3), v0.3 (exp4), v1.0 (exp5+6).

---

## Progress Tracker

| Exp | R impl | Python impl | Results match Zhang | Notes |
|-----|--------|-------------|---------------------|-------|
| exp1 | ✅ | ✅ | ✅ | Merged to main (v0.1) |
| exp2 | ✅ | ✅ | ✅ | Matches Zhang Table 8.1 (all 4 within 2 SE, R and Python); H9 sensitivity does not change it |
| exp3 | ✅ | ✅ | ✅ | Matches Zhang Table 8.2 (all 4 within 2 SE, R and Python); wins vs p. 42 within 2 SE |
| exp3 ext (phase 1b) | ✅ | ✅ | n/a | q-Gaussian extension, not a Zhang replication: Fisher-Rao advantage maintained for q = 0.3, 0.7, 1.5 in R and Python |
| exp4 | ✅ | ✅ | ⚠️ | Hierarchical matches Table 8.3; K-Means outside 2 SE in R and Python (open discrepancy; single-start diagnostic does not explain it) |
| exp5 | ✅ | ✅ | ⚠️ | Table 9.1: K-Means + Hellinger outside 2 SE in R and Python (open discrepancy; H10 centroid diagnostic does not explain it) |
| exp6 | — | — | — | Out of scope (Ch. 10 is theoretical) |

---

## References

| Label | Citation |
|-------|----------|
| Zhang 2017 | Zhang, B. (2017). *Machine Learning on Statistical Manifold*. HMC Senior Thesis. |
| Huyen 2022 | Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media. Fork: github.com/10MauricioCano/dmls-book |
| Costa 2015 | Costa, S.I.R., Santos, S.A., Strapasson, J.E. (2015). Fisher information distance: A geometrical reading. *Discrete Applied Mathematics*, 197, 59–69. |
| Fraiman 2023 | Fraiman, R., Moreno, L., Ransford, T. (2023). A Cramér–Wold theorem for elliptical distributions. *Journal of Multivariate Analysis*, 196, 105176. |
| Selim 1984 | Selim, S.Z., Ismail, M.A. (1984). K-means-type algorithms. *IEEE TPAMI*, 6(1), 81–87. |
