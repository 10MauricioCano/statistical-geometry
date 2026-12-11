# ============================================================
# File: tests/test_poisson_distances.R
# Experiment: exp5_poisson_hellinger
# Description: Known-value tests for the exp5 distance matrices and probability matrix
#              (mirrors tests/test_poisson_distances.py)
# Reference: Zhang (2017) eq. 4.2 / 10.4, p. 48; decision H3
# ============================================================
# Run from any directory: Rscript experiments/exp5_poisson_hellinger/tests/test_poisson_distances.R

local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  here <- if (length(file_arg) == 1) dirname(normalizePath(sub("^--file=", "", file_arg))) else "."
  source(file.path(here, "..", "..", "exp1_distances", "R", "distances.R"))
  source(file.path(here, "..", "R", "data_generation_poisson.R"))
  source(file.path(here, "..", "R", "clustering_poisson.R"))
  source(file.path(here, "..", "R", "scenarios.R"))
})

ok <- function(name) cat("OK:", name, "\n")

set.seed(2017)
dat <- generate_dataset_poisson(SCENARIOS$zhang_t9_1$lambda_list, t = 20L, n = 30L)
P   <- dat$P
H   <- hellinger_dist_matrix(P)
E   <- euclidean_dist_matrix(P)

# a) 50 random pairs: matrix entries vs exp1 hellinger_discrete and the direct Euclidean formula
pairs <- t(replicate(50L, sample.int(nrow(P), 2L)))
d_he <- apply(pairs, 1L, function(ij) abs(H[ij[1], ij[2]] - hellinger_discrete(P[ij[1], ], P[ij[2], ])))
d_eu <- apply(pairs, 1L, function(ij) abs(E[ij[1], ij[2]] - sqrt(sum((P[ij[1], ] - P[ij[2], ])^2))))
cat(sprintf("  max |hellinger_dist_matrix - hellinger_discrete| over %d pairs = %.3e\n", nrow(pairs), max(d_he)))
cat(sprintf("  max |euclidean_dist_matrix - direct formula|     over %d pairs = %.3e\n", nrow(pairs), max(d_eu)))
stopifnot(nrow(pairs) == 50L, max(d_he) < 1e-12, max(d_eu) < 1e-12)
ok("a) hellinger_dist_matrix == exp1 hellinger_discrete; euclidean_dist_matrix == direct formula (50 pairs, < 1e-12)")

# b) Zhang (2017), p. 48 example. Counts READ from the figures (not printed in the text):
#    Fig. 9.2b and Fig. 9.3 (value: count).
fig_9_2b <- c("1" = 4, "2" = 6, "3" = 10, "4" = 14, "5" = 18, "6" = 16, "7" = 15, "8" = 5,
              "9" = 8, "10" = 2, "11" = 2)
fig_9_3  <- c("1" = 5, "2" = 8, "3" = 12, "4" = 15, "5" = 12, "6" = 19, "7" = 16, "8" = 8,
              "9" = 3, "10" = 2)
M_ex <- 11L
to_pmf <- function(cnt) {
  v <- numeric(M_ex + 1L)
  v[as.integer(names(cnt)) + 1L] <- cnt
  v / sum(v)
}
P_ex <- rbind(to_pmf(fig_9_2b), to_pmf(fig_9_3))
h_ex <- hellinger_dist_matrix(P_ex)[1, 2]
e_ex <- euclidean_dist_matrix(P_ex)[1, 2]
cat(sprintf("  Zhang p. 48 example: Hellinger = %.10f (round 3: %.3f), Euclidean = %.10f (round 4: %.4f)\n",
            h_ex, round(h_ex, 3), e_ex, round(e_ex, 4)))
stopifnot(sum(fig_9_2b) == 100, sum(fig_9_3) == 100,
          round(h_ex, 3) == 0.152, round(e_ex, 4) == 0.0970)
ok("b) Zhang p. 48 example: Hellinger 0.152 (3 dp), Euclidean 0.0970 (4 dp)")

# c) H3: rows sum to 1; appending zero columns changes neither distance
row_err <- max(abs(rowSums(P) - 1))
P_pad   <- cbind(P, matrix(0, nrow(P), 5L))
d_pad_he <- max(abs(hellinger_dist_matrix(P_pad) - H))
d_pad_eu <- max(abs(euclidean_dist_matrix(P_pad) - E))
cat(sprintf("  max |rowSums(P) - 1| = %.3e; padding 5 zero columns: max change Hellinger = %.3e, Euclidean = %.3e\n",
            row_err, d_pad_he, d_pad_eu))
stopifnot(row_err < 1e-12, d_pad_he == 0, d_pad_eu == 0)
ok("c) H3: rows of P sum to 1; zero columns appended leave both distance matrices unchanged")

# d) H10: centroids of a small fixed cluster
P_c <- rbind(c(0.10, 0.20, 0.30, 0.40, 0.00),
             c(0.00, 0.50, 0.25, 0.25, 0.00),
             c(0.20, 0.20, 0.20, 0.20, 0.20),
             c(0.05, 0.15, 0.40, 0.30, 0.10))
sum_h2 <- function(z) sum(hellinger_to_centers(P_c, matrix(z, nrow = 1L))^2)
z_opt  <- hellinger_centroid(P_c, "optimal")
z_mean <- hellinger_centroid(P_c, "mean")
z_1013 <- hellinger_centroid(P_c, "eq10_13")
set.seed(1013)
rand_h2 <- vapply(seq_len(1000L), function(i) { e <- rexp(ncol(P_c)); sum_h2(e / sum(e)) }, numeric(1))
cat(sprintf("  optimal: sum(z) = %.17g, sum H^2 = %.10f; eq. 6.2 mean: sum H^2 = %.10f; min over 1000 random simplex points = %.10f\n",
            sum(z_opt), sum_h2(z_opt), sum_h2(z_mean), min(rand_h2)))
cat(sprintf("  eq. 10.13: sum(z) = %.6f; identical to 4 * colMeans(sqrt(P_c))^2: %s\n",
            sum(z_1013), identical(z_1013, 4 * colMeans(sqrt(P_c))^2)))
stopifnot(abs(sum(z_opt) - 1) < 1e-12,
          sum_h2(z_opt) <= sum_h2(z_mean),
          all(sum_h2(z_opt) <= rand_h2),
          identical(z_1013, 4 * colMeans(sqrt(P_c))^2))
ok("d) H10: optimal centroid sums to 1 and minimises sum H^2 (vs eq. 6.2 mean and 1000 random simplex points); eq. 10.13 == 4 * mean(sqrt(x))^2 exactly")

cat("ALL TESTS PASSED\n")
