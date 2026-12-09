# ============================================================
# File: R/reporting.R
# Experiment: common (shared by exp2-exp6)
# Description: Accuracy summaries, comparison with Zhang's tables, paired win counts
# Reference: Zhang (2017) Tables 8.1-8.3, 9.1; decisions H4, H5, H6
# ============================================================
# Pure functions only: no I/O, no RNG, base R + stats only.
# Mirrored by python/reporting.py (same function names, arguments and columns).

# Internal: z-score with the SE_comb == 0 rule shared by H5 and H6.
# SE_comb == 0 -> z = 0 if Diff == 0, otherwise +Inf / -Inf (sign of Diff).
.z_score <- function(diff, se_comb) {
  ifelse(se_comb == 0,
         ifelse(diff == 0, 0, sign(diff) * Inf),
         diff / se_comb)
}

# Internal: inclusive |z| <= 2 check. The 1e-9 slack keeps the boundary
# inclusive under floating point (e.g. (0.950 - 0.940) / 0.005 evaluates to
# 2.0000000000000018); it never changes a result away from the boundary.
.within_2se <- function(z) {
  abs(z) <= 2 + 1e-9
}

summarize_accuracy <- function(results, labels) {
  # Decision H4: SE = sd(x) with n - 1 denominator / sqrt(n_rep).
  # results: data.frame, one column of per-replication accuracies per algorithm.
  # labels:  named character vector, Algorithm name -> column of `results`.
  stopifnot(is.data.frame(results), is.character(labels), !is.null(names(labels)))
  missing_cols <- setdiff(unname(labels), names(results))
  if (length(missing_cols) > 0) {
    stop("columns not found in results: ", paste(missing_cols, collapse = ", "))
  }

  acc <- numeric(length(labels))
  se  <- numeric(length(labels))
  for (i in seq_along(labels)) {
    x <- results[[labels[[i]]]]
    stopifnot(is.numeric(x), length(x) >= 2, all(is.finite(x)))
    acc[i] <- mean(x)
    se[i]  <- stats::sd(x) / sqrt(length(x))
  }

  data.frame(
    Algorithm  = names(labels),
    Accuracy   = acc,
    SE         = se,
    Replicated = sprintf("%.3f ± %.3f", acc, se),
    stringsAsFactors = FALSE
  )
}

compare_with_zhang <- function(summary, zhang) {
  # Decision H6: Diff = Accuracy - Zhang_Accuracy; SE_comb = sqrt(SE^2 + Zhang_SE^2);
  # z = Diff / SE_comb; Within_2SE = |z| <= 2 (inclusive).
  # zhang: data.frame Algorithm, Zhang_Accuracy, Zhang_SE (caller cites the table).
  stopifnot(is.data.frame(summary), is.data.frame(zhang),
            all(c("Algorithm", "Accuracy", "SE") %in% names(summary)),
            all(c("Algorithm", "Zhang_Accuracy", "Zhang_SE") %in% names(zhang)))
  missing_alg <- setdiff(zhang$Algorithm, summary$Algorithm)
  if (length(missing_alg) > 0) {
    stop("Zhang algorithms not found in summary: ", paste(missing_alg, collapse = ", "))
  }

  idx     <- match(zhang$Algorithm, summary$Algorithm)
  acc     <- summary$Accuracy[idx]
  se      <- summary$SE[idx]
  diff    <- acc - zhang$Zhang_Accuracy
  se_comb <- sqrt(se^2 + zhang$Zhang_SE^2)
  z       <- .z_score(diff, se_comb)

  data.frame(
    Algorithm      = zhang$Algorithm,
    Accuracy       = acc,
    SE             = se,
    Zhang_Accuracy = zhang$Zhang_Accuracy,
    Zhang_SE       = zhang$Zhang_SE,
    Diff           = diff,
    SE_comb        = se_comb,
    z              = z,
    Within_2SE     = .within_2se(z),
    stringsAsFactors = FALSE
  )
}

paired_wins <- function(a, b, tol = 1e-12) {
  # Decision H5: paired per-replication comparison, FR (a) vs Euclidean (b).
  # fr_wins: a - b > tol; ties: |a - b| <= tol; eu_wins: b - a > tol.
  stopifnot(is.numeric(a), is.numeric(b), length(a) == length(b),
            all(is.finite(a)), all(is.finite(b)))
  d <- a - b
  n <- length(a)
  fr_wins <- sum(d > tol)
  ties    <- sum(abs(d) <= tol)
  eu_wins <- sum(-d > tol)
  stopifnot(fr_wins + ties + eu_wins == n)
  list(n = n, fr_wins = fr_wins, ties = ties, eu_wins = eu_wins)
}

compare_wins_with_zhang <- function(fr_wins, n, zhang_wins, zhang_n = 100) {
  # Decision H5: p = fr_wins / n, p_Z = zhang_wins / zhang_n;
  # SE_comb = sqrt(p(1-p)/n + p_Z(1-p_Z)/zhang_n); same SE_comb == 0 rule as H6.
  stopifnot(n > 0, zhang_n > 0,
            fr_wins >= 0, fr_wins <= n,
            zhang_wins >= 0, zhang_wins <= zhang_n)
  p       <- fr_wins / n
  p_z     <- zhang_wins / zhang_n
  diff    <- p - p_z
  se_comb <- sqrt(p * (1 - p) / n + p_z * (1 - p_z) / zhang_n)
  z       <- .z_score(diff, se_comb)
  list(p = p, p_Z = p_z, Diff = diff, SE_comb = se_comb, z = z,
       Within_2SE = .within_2se(z))
}
