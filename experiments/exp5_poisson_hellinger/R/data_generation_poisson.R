# ============================================================
# File: R/data_generation_poisson.R
# Experiment: exp5_poisson_hellinger
# Description: Poisson data generation and empirical probability matrix (Zhang Ch.7, Ch.9)
# Reference: Zhang (2017) Ch.7; Sec. 9.1, p. 48-49
# ============================================================

generate_dataset_poisson <- function(lambda_list, t = 100L, n = 30L) {
  # For each cluster j and each of its t distributions, draws n values from
  # Poisson(lambda_j). Decision H3: each distribution becomes one row of the
  # probability matrix P, columns = integers 0..M with M = maximum value observed
  # in the replication, value = count / n (empirical pmf; rows sum to 1).
  # Returns list(P = (k*t) x (M+1) matrix, cluster = true labels 1..k,
  #              lambda_hat = sample means, informative only).
  k <- length(lambda_list)
  stopifnot(k >= 1L, all(unlist(lambda_list) > 0), t > 1L, n > 1L)

  samples <- matrix(0L, nrow = k * t, ncol = n)
  cluster <- integer(k * t)
  idx <- 1L
  for (j in seq_len(k)) {
    for (i in seq_len(t)) {
      samples[idx, ] <- rpois(n, lambda = lambda_list[[j]])
      cluster[idx]   <- j
      idx <- idx + 1L
    }
  }

  M <- max(samples)
  P <- t(apply(samples, 1L, function(x) tabulate(x + 1L, nbins = M + 1L) / n))
  colnames(P) <- as.character(0:M)
  list(P = P, cluster = cluster, lambda_hat = rowMeans(samples))
}
