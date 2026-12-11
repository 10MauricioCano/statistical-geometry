# ============================================================
# File: R/clustering_poisson.R
# Experiment: exp5_poisson_hellinger
# Description: K-Means and hierarchical clustering of Poisson pmfs with Hellinger / Euclidean
# Reference: Zhang (2017) Ch.9, Ch.10; Selim & Ismail (1984)
# ============================================================
# Requires: generate_dataset_poisson() and R/scenarios.R already sourced.

# --- Distance matrices -------------------------------------------------------

hellinger_dist_matrix <- function(P) {
  # H(i, j) = sqrt(0.5 * sum((sqrt(p_i) - sqrt(p_j))^2))   (Zhang 2017, eq. 4.2 / 10.4)
  # Vectorised: Euclidean distance between rows of sqrt(P), divided by sqrt(2).
  as.matrix(dist(sqrt(P), method = "euclidean")) / sqrt(2)
}

euclidean_dist_matrix <- function(P) {
  # Euclidean distance between rows of the probability matrix (Zhang 2017, p. 48).
  as.matrix(dist(P, method = "euclidean"))
}

hellinger_to_centers <- function(P, centers) {
  # n x k matrix of Hellinger distances from each row of P to each centroid row.
  sq <- sqrt(P)
  vapply(seq_len(nrow(centers)), function(cl) {
    sqrt(0.5 * rowSums(sweep(sq, 2L, sqrt(centers[cl, ]))^2))
  }, numeric(nrow(P)))
}

# --- K-Means with Hellinger distance -----------------------------------------

hellinger_centroid <- function(P_cluster, centroid = c("mean", "optimal", "eq10_13")) {
  # Centroid of the rows of P_cluster (one cluster's pmfs).
  #   "mean"    : baseline, mean of the rows (decision H10; Zhang 2017, eq. 6.2, p. 28).
  #   "optimal" : H10 diagnostic, Hellinger-optimal centroid on the simplex:
  #               z_t = c_t^2 / sum_s c_s^2, c_t = mean of sqrt(p_jt) over the members.
  #   "eq10_13" : H10 diagnostic, Zhang (2017) eq. 10.13, p. 57, as printed:
  #               z_t = (2 * c_t)^2 = (2 * sum_j sqrt(x_jt) / m)^2, NOT normalised.
  centroid <- match.arg(centroid)
  if (centroid == "mean") return(colMeans(P_cluster))
  c_t <- colMeans(sqrt(P_cluster))
  if (centroid == "optimal") return(c_t^2 / sum(c_t^2))
  (2 * c_t)^2
}

kmeans_hellinger <- function(P, k, max_iter = 100L, n_init = 10L,
                             centroid = c("mean", "optimal", "eq10_13")) {
  # Assignment: nearest centroid by Hellinger distance. Centroid update: mean of
  # the rows of the cluster (decision H10; Zhang 2017, eq. 6.2, p. 28); the
  # "optimal" and "eq10_13" centroids exist only for the H10 diagnostic.
  # Best of n_init random restarts (lowest within-cluster sum of squared distances, H^2).
  centroid     <- match.arg(centroid)
  n            <- nrow(P)
  best_labels  <- NULL
  best_inertia <- Inf

  for (init in seq_len(n_init)) {
    centers <- P[sample.int(n, k), , drop = FALSE]
    labels  <- integer(n)

    for (iter in seq_len(max_iter)) {
      dists      <- hellinger_to_centers(P, centers)
      new_labels <- max.col(-dists, ties.method = "first")

      if (identical(new_labels, labels)) {
        labels <- new_labels
        break
      }
      labels <- new_labels

      for (cl in seq_len(k)) {
        mask <- labels == cl
        if (any(mask)) {
          centers[cl, ] <- hellinger_centroid(P[mask, , drop = FALSE], centroid)
        }
      }
    }

    inertia <- sum(dists[cbind(seq_len(n), labels)]^2L)
    if (inertia < best_inertia) {
      best_inertia <- inertia
      best_labels  <- labels
    }
  }

  best_labels
}

# --- Hierarchical clustering -------------------------------------------------

hclust_custom <- function(dist_matrix, k, method = "complete") {
  hc <- hclust(as.dist(dist_matrix), method = method)
  cutree(hc, k = k)
}

# --- Accuracy with optimal label matching (k=3: all 3! permutations) ---------

match_accuracy_k3 <- function(true_labels, pred_labels) {
  # Tries all 6 permutations of cluster labels {1,2,3} and returns best accuracy.
  best <- 0
  for (p1 in 1:3) {
    for (p2 in setdiff(1:3, p1)) {
      p3      <- setdiff(1:3, c(p1, p2))
      mapping <- c(p1, p2, p3)          # mapping[pred_label] → remapped label
      acc     <- mean(mapping[pred_labels] == true_labels)
      if (acc > best) best <- acc
    }
  }
  best
}

# --- Monte Carlo replication driver ------------------------------------------

# Defaults are evaluated at call time and require R/scenarios.R to be sourced.
# diag_h10 (default FALSE = off): H10 diagnostic, see below.
run_replications <- function(lambda_list = SCENARIOS[[DEFAULT_SCENARIO]]$lambda_list,
                              k = 3L, t = 100L, n = 30L, n_rep = 100L,
                              hclust_method = "complete", seed = 42L,
                              diag_h10 = FALSE) {
  stopifnot(length(lambda_list) == k, is.logical(diag_h10), length(diag_h10) == 1L)
  set.seed(seed)
  results <- vector("list", n_rep)

  for (r in seq_len(n_rep)) {
    dat         <- generate_dataset_poisson(lambda_list, t = t, n = n)
    true_labels <- dat$cluster

    he_dist <- hellinger_dist_matrix(dat$P)
    eu_dist <- euclidean_dist_matrix(dat$P)

    km_he <- kmeans_hellinger(dat$P, k = k)
    km_eu <- kmeans(dat$P, centers = k, nstart = 10L)$cluster

    # H10 diagnostic: Hellinger-optimal centroid on the simplex
    # (km_he_optc) and Zhang's printed eq. 10.13, which has an algebra error, factor 4
    # (km_he_z1013); never replaces the baseline (eq. 6.2 mean centroid).
    # Same data (same P); the RNG state is saved once before both extra calls and
    # restored right after them, so the baseline random sequence is unchanged.
    if (diag_h10) {
      saved_seed  <- get(".Random.seed", envir = .GlobalEnv)
      km_he_optc  <- kmeans_hellinger(dat$P, k = k, centroid = "optimal")
      km_he_z1013 <- kmeans_hellinger(dat$P, k = k, centroid = "eq10_13")
      assign(".Random.seed", saved_seed, envir = .GlobalEnv)
    }
    hc_he <- hclust_custom(he_dist, k = k, method = hclust_method)
    hc_eu <- hclust_custom(eu_dist, k = k, method = hclust_method)

    results[[r]] <- data.frame(
      replication = r,
      km_he       = match_accuracy_k3(true_labels, km_he),
      km_eu       = match_accuracy_k3(true_labels, km_eu),
      hc_he       = match_accuracy_k3(true_labels, hc_he),
      hc_eu       = match_accuracy_k3(true_labels, hc_eu)
    )
    if (diag_h10) {
      results[[r]]$km_he_optc  <- match_accuracy_k3(true_labels, km_he_optc)
      results[[r]]$km_he_z1013 <- match_accuracy_k3(true_labels, km_he_z1013)
    }
  }

  do.call(rbind, results)
}
