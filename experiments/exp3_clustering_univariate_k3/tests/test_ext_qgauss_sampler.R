# ============================================================
# File: tests/test_ext_qgauss_sampler.R
# Experiment: exp3_clustering_univariate_k3
# Description: Known-value tests for the q-Gaussian sampler and the family argument
#              of generate_dataset() (mirrors tests/test_ext_qgauss_sampler.py).
#              EXTENSION (phase 1b), not a replication of Zhang (2017).
# Reference: Thistleton et al. (2007) generalized Box-Muller; qGaussian 0.1.8;
#            decisions E2 (sampler), E3 (variance-matched scale), E4 (estimators unchanged)
# ============================================================
# Run from any directory: Rscript experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_sampler.R

local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  here <- if (length(file_arg) == 1) dirname(normalizePath(sub("^--file=", "", file_arg))) else "."
  source(file.path(here, "..", "R", "data_generation.R"))
  source(file.path(here, "..", "R", "scenarios.R"))
})

ok <- function(name) cat("OK:", name, "\n")
fails <- function(expr) tryCatch({ force(expr); FALSE }, error = function(e) TRUE)

cat(sprintf("  qGaussian %s\n", as.character(packageVersion("qGaussian"))))
QS     <- c(0.3, 0.7, 1.5)
MU     <- 1.5
SD     <- 1.5
mu_l   <- SCENARIOS$zhang_t8_2$mu_list
sig_l  <- SCENARIOS$zhang_t8_2$sigma_list
k      <- length(mu_l)

# Closed form of the q-Gaussian CDF with scale sig:
#   q > 1: Student t with nu = (3 - q) / (q - 1) degrees of freedom, (x - mu) / sig ~ t_nu;
#   q < 1: (x - mu) / (sig * c) = 2B - 1, B ~ Beta(a, a), c^2 = (3 - q) / (1 - q), a = (2 - q) / (1 - q).
nu_q <- function(q) (3 - q) / (q - 1)
c_q  <- function(q) sqrt((3 - q) / (1 - q))
a_q  <- function(q) (2 - q) / (1 - q)
pq_closed <- function(x, q, mu, sig) {
  if (q > 1) pt((x - mu) / sig, nu_q(q)) else pbeta(((x - mu) / (sig * c_q(q)) + 1) / 2, a_q(q), a_q(q))
}

# a) qgauss_sig_from_sd(1, q) known values; errors for q = 1, 5/3, 2 and sd = 0
sig_known <- c("0.3" = 1.2322818340, "0.7" = 1.1228844844, "1.5" = 0.5773502692)
for (q in QS) {
  got <- qgauss_sig_from_sd(1, q)
  cat(sprintf("  q = %.1f: qgauss_sig_from_sd(1, q) = %.10f (expected %.10f)\n", q, got, sig_known[[as.character(q)]]))
  stopifnot(abs(got - sig_known[[as.character(q)]]) < 1e-9)
}
errs <- c(q1 = fails(qgauss_sig_from_sd(1, 1)), q53 = fails(qgauss_sig_from_sd(1, 5 / 3)),
          q2 = fails(qgauss_sig_from_sd(1, 2)), sd0 = fails(qgauss_sig_from_sd(0, 0.7)))
print(errs)
stopifnot(all(errs))
ok("a) qgauss_sig_from_sd: known values (1e-9); errors for q = 1, q = 5/3, q = 2 and sd = 0")

# b) variance identity (deterministic), sd = 1.5
for (q in QS) {
  sig <- qgauss_sig_from_sd(SD, q)
  v <- if (q > 1) sig^2 * nu_q(q) / (nu_q(q) - 2) else sig^2 * c_q(q)^2 / (2 * a_q(q) + 1)
  cat(sprintf("  q = %.1f: variance from the closed form = %.15f (|diff| = %.3e)\n", q, v, abs(v - SD^2)))
  stopifnot(abs(v - SD^2) < 1e-12)
}
ok("b) variance identity: Var = sd^2 = 2.25 for q = 0.3, 0.7 (scaled Beta) and 1.5 (scaled t), tolerance 1e-12")

# c) CDF at known values: qGaussian::pqgauss and the closed form
x_c <- c(-0.5, 0.7, 1.5, 2.2, 3.4)
cdf_known <- list(
  "0.3" = c(0.1035576083, 0.3201307062, 0.5, 0.6582490231, 0.8822936735),
  "0.7" = c(0.0984991229, 0.3105218717, 0.5, 0.6670587056, 0.8886058863),
  "1.5" = c(0.0520440193, 0.2118715443, 0.5, 0.7609628074, 0.9420862868)
)
for (q in QS) {
  sig <- qgauss_sig_from_sd(SD, q)
  p_pkg <- qGaussian::pqgauss(x_c, q, MU, sig)
  p_cf  <- pq_closed(x_c, q, MU, sig)
  e <- cdf_known[[as.character(q)]]
  cat(sprintf("  q = %.1f: pqgauss = %s\n", q, paste(sprintf("%.10f", p_pkg), collapse = ", ")))
  cat(sprintf("           closed  = %s\n", paste(sprintf("%.10f", p_cf), collapse = ", ")))
  cat(sprintf("           max |pqgauss - known| = %.3e, max |closed - known| = %.3e\n",
              max(abs(p_pkg - e)), max(abs(p_cf - e))))
  stopifnot(max(abs(p_pkg - e)) < 1e-8, max(abs(p_cf - e)) < 1e-8)
}
ok("c) CDF at x = (-0.5, 0.7, 1.5, 2.2, 3.4): qGaussian::pqgauss and closed form match the known values (1e-8)")

# d) sampler: 200 000 draws per q, seed 2017; KS against the closed form
for (q in QS) {
  sig <- qgauss_sig_from_sd(SD, q)
  set.seed(2017)
  x  <- sample_qgauss(200000L, q, MU, SD)
  ks <- suppressWarnings(ks.test(x, pq_closed, q = q, mu = MU, sig = sig))
  cat(sprintf("  q = %.1f: n = %d, KS D = %.6f, p = %.4f, sd(x) = %.6f", q, length(x), ks$statistic, ks$p.value, sd(x)))
  stopifnot(length(x) == 200000L, ks$p.value > 0.001)
  if (q < 1) {
    cat(sprintf(", max |x - mu| = %.6f < sig*c = %.6f", max(abs(x - MU)), sig * c_q(q)))
    stopifnot(all(abs(x - MU) < sig * c_q(q)), abs(sd(x) / SD - 1) < 0.01)
  }
  cat("\n")
}
ok("d) sample_qgauss (seed 2017, 200 000 draws): KS p > 0.001 for each q; q < 1: support and |sd/1.5 - 1| < 0.01")

# e) reproducibility: same seed (42) twice
set.seed(42); d1 <- generate_dataset(mu_l, sig_l, t = 5L, n = 30L, family = "qgauss", q = 0.7)
set.seed(42); d2 <- generate_dataset(mu_l, sig_l, t = 5L, n = 30L, family = "qgauss", q = 0.7)
cat(sprintf("  identical(d1, d2) = %s (%d rows)\n", identical(d1, d2), nrow(d1)))
stopifnot(identical(d1, d2))
ok("e) generate_dataset(family = \"qgauss\", q = 0.7, t = 5, n = 30) with seed 42 twice: identical")

# f) "normal" branch: identical to the manual rnorm loop (seed 7)
set.seed(7); d_n <- generate_dataset(mu_l, sig_l, t = 3L, n = 5L)
set.seed(7)
rows <- list()
for (j in seq_len(k)) for (i in seq_len(3L)) {
  s <- rnorm(5L, mean = mu_l[[j]], sd = sig_l[[j]])
  rows[[length(rows) + 1L]] <- data.frame(mu_hat = mean(s), sigma_hat = sd(s), cluster = j)
}
d_m <- do.call(rbind, rows)
cat(sprintf("  identical(generate_dataset, manual loop) = %s (%d rows)\n", identical(d_n, d_m), nrow(d_n)))
stopifnot(identical(d_n, d_m))
ok("f) family = \"normal\" (default), seed 7, t = 3, n = 5: identical to the manual rnorm + mean + sd (n-1) loop")

# g) structure with family = "qgauss"
for (q in QS) {
  set.seed(11)
  d <- generate_dataset(mu_l, sig_l, t = 20L, n = 30L, family = "qgauss", q = q)
  cat(sprintf("  q = %.1f: rows = %d, per cluster = %s, min sigma_hat = %.4f\n",
              q, nrow(d), paste(as.integer(table(d$cluster)), collapse = "/"), min(d$sigma_hat)))
  stopifnot(nrow(d) == k * 20L, all(table(d$cluster) == 20L), sort(unique(d$cluster)) == seq_len(k),
            all(is.finite(d$sigma_hat)), all(d$sigma_hat > 0), all(is.finite(d$mu_hat)))
}
ok("g) family = \"qgauss\": k*t rows, t per cluster, sigma_hat finite and > 0")

# h) errors
errs <- c(no_q = fails(generate_dataset(mu_l, sig_l, t = 3L, n = 5L, family = "qgauss")),
          unknown = fails(generate_dataset(mu_l, sig_l, t = 3L, n = 5L, family = "student")))
print(errs)
stopifnot(all(errs))
ok("h) errors: family = \"qgauss\" without q; unknown family")

cat("ALL TESTS PASSED\n")
