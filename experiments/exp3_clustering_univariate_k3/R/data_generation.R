# ============================================================
# File: R/data_generation.R
# Experiment: exp3_clustering_univariate_k3
# Description: Data generation pipeline (Zhang Ch.7); q-Gaussian sampler
#              (phase 1b extension, not a replication of Zhang 2017)
# Reference: Zhang (2017) Ch.7; Thistleton et al. (2007) generalized Box-Muller
# ============================================================

# --- q-Gaussian sampler (phase 1b extension, not a replication) ---------------

qgauss_sig_from_sd <- function(sd, q) {
  # Variance-matched scale (decision E3): the q-Gaussian with scale sig has
  # Var = sig^2 (3 - q) / (5 - 3q) (finite only for q < 5/3), so the scale that
  # gives standard deviation sd is sig = sd * sqrt((5 - 3q) / (3 - q)).
  if (!(is.numeric(q) && length(q) == 1L && is.finite(q))) stop("q must be a finite scalar")
  if (q == 1) stop("q = 1 is the Gaussian: use family = \"normal\"")
  if (q >= 5 / 3) stop("q must be < 5/3 (the variance is infinite for q >= 5/3)")
  if (!(is.numeric(sd) && all(is.finite(sd)) && all(sd > 0))) stop("sd must be finite and > 0")
  sd * sqrt((5 - 3 * q) / (3 - q))
}

sample_qgauss <- function(n, q, mu, sd) {
  # n draws from the q-Gaussian with location mu and standard deviation sd
  # (decisions E2, E3):
  # - Thistleton et al. (2007), generalized Box-Muller; draws with runif, so
  #   set.seed() controls it.
  # - "Quantile" is not used: cqgauss applies || to vectors, an error in R >= 4.3.
  # - "Chaotic" is not used: it has its own seeds (v0, z0), outside set.seed().
  # - sig is a scale, not the SD: Var = sig^2 (3 - q) / (5 - 3q).
  if (!requireNamespace("qGaussian", quietly = TRUE)) {
    stop("package 'qGaussian' (0.1.8) is required for family = \"qgauss\"")
  }
  qGaussian::rqgauss(n, q = q, mu = mu, sig = qgauss_sig_from_sd(sd, q), meth = "Box-Muller")
}

# --- Dataset ----------------------------------------------------------------

generate_dataset <- function(mu_list, sigma_list, t = 100L, n = 30L,
                             family = "normal", q = NULL) {
  # For each cluster k, draws t samples of size n from N(mu_k, sigma_k^2)
  # (family = "normal", default) or from the q-Gaussian with mean mu_k and
  # standard deviation sigma_k (family = "qgauss", phase 1b extension),
  # estimates (mu_hat, sigma_hat) per sample, returns labeled K*t-row data frame.
  # sigma_list is always the true standard deviation (decision E3).
  k <- length(mu_list)
  stopifnot(
    length(sigma_list) == k,
    all(unlist(sigma_list) > 0),
    t > 1L, n > 1L
  )
  if (!(is.character(family) && length(family) == 1L && family %in% c("normal", "qgauss"))) {
    stop("family must be \"normal\" or \"qgauss\"")
  }
  if (family == "qgauss") {
    if (is.null(q)) stop("q is required when family = \"qgauss\"")
    invisible(qgauss_sig_from_sd(1, q))   # validates q before any draw (no RNG use)
  }

  rows <- vector("list", k * t)
  idx  <- 1L
  for (j in seq_len(k)) {
    for (i in seq_len(t)) {
      samp        <- if (family == "normal") {
        rnorm(n, mean = mu_list[[j]], sd = sigma_list[[j]])
      } else {
        sample_qgauss(n, q, mu_list[[j]], sigma_list[[j]])
      }
      rows[[idx]] <- data.frame(
        mu_hat    = mean(samp),
        sigma_hat = sd(samp),
        cluster   = j
      )
      idx <- idx + 1L
    }
  }
  do.call(rbind, rows)
}
