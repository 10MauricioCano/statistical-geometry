# ============================================================
# File: R/tests/test_reporting.R
# Experiment: common (shared by exp2-exp6)
# Description: Known-value tests for R/reporting.R (mirrors python/tests/test_reporting.py)
# Reference: decisions H4, H5, H6
# ============================================================
# Run from any directory: Rscript experiments/common/R/tests/test_reporting.R

local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  here <- if (length(file_arg) == 1) dirname(normalizePath(sub("^--file=", "", file_arg))) else "."
  source(file.path(here, "..", "reporting.R"))
})

approx_eq <- function(x, y, tol = 1e-12) isTRUE(abs(x - y) <= tol)
ok <- function(name) cat("OK:", name, "\n")

# 1. summarize_accuracy (H4): x = (0.90, 0.95, 1.00)
s <- summarize_accuracy(data.frame(km_fr = c(0.90, 0.95, 1.00)),
                        c("K-Means + Fisher-Rao" = "km_fr"))
stopifnot(identical(names(s), c("Algorithm", "Accuracy", "SE", "Replicated")),
          s$Algorithm == "K-Means + Fisher-Rao",
          approx_eq(s$Accuracy, 0.95),
          approx_eq(s$SE, 0.05 / sqrt(3)),
          approx_eq(s$SE, 0.028867513459481),
          s$Replicated == "0.950 ± 0.029")
ok("summarize_accuracy: mean 0.95, SE 0.05/sqrt(3)")

# 2. compare_with_zhang (H6): boundary z = 2 is inclusive
zhang <- data.frame(Algorithm = "A", Zhang_Accuracy = 0.940, Zhang_SE = 0.004)
cmp <- compare_with_zhang(data.frame(Algorithm = "A", Accuracy = 0.950, SE = 0.003), zhang)
stopifnot(identical(names(cmp), c("Algorithm", "Accuracy", "SE", "Zhang_Accuracy", "Zhang_SE",
                                  "Diff", "SE_comb", "z", "Within_2SE")),
          approx_eq(cmp$Diff, 0.010),
          approx_eq(cmp$SE_comb, 0.005),
          approx_eq(cmp$z, 2.0),
          isTRUE(cmp$Within_2SE))
ok("compare_with_zhang: z = 2.0 -> Within_2SE TRUE (inclusive boundary)")

# 3. compare_with_zhang (H6): just outside the boundary
cmp <- compare_with_zhang(data.frame(Algorithm = "A", Accuracy = 0.951, SE = 0.003), zhang)
stopifnot(approx_eq(cmp$Diff, 0.011),
          approx_eq(cmp$z, 2.2),
          isFALSE(cmp$Within_2SE))
ok("compare_with_zhang: Accuracy 0.951 -> Within_2SE FALSE")

# 4. compare_with_zhang (H6): SE_comb = 0 and Diff = 0 -> z = 0
cmp <- compare_with_zhang(data.frame(Algorithm = "A", Accuracy = 0.9, SE = 0),
                          data.frame(Algorithm = "A", Zhang_Accuracy = 0.9, Zhang_SE = 0))
stopifnot(cmp$SE_comb == 0, cmp$Diff == 0, cmp$z == 0, isTRUE(cmp$Within_2SE))
ok("compare_with_zhang: SE_comb 0, Diff 0 -> z 0")

# 5. compare_with_zhang (H6): SE_comb = 0 and Diff != 0 -> z = +/-Inf
cmp <- compare_with_zhang(data.frame(Algorithm = c("A", "B"), Accuracy = c(0.9, 0.8), SE = 0),
                          data.frame(Algorithm = c("A", "B"), Zhang_Accuracy = c(0.8, 0.9),
                                     Zhang_SE = 0))
stopifnot(cmp$z[1] == Inf, cmp$z[2] == -Inf, !any(cmp$Within_2SE))
ok("compare_with_zhang: SE_comb 0, Diff != 0 -> z +Inf / -Inf")

# 6. compare_with_zhang (H6): Zhang algorithm missing from summary -> error
err <- tryCatch(compare_with_zhang(data.frame(Algorithm = "A", Accuracy = 0.9, SE = 0.01),
                                   data.frame(Algorithm = "B", Zhang_Accuracy = 0.9,
                                              Zhang_SE = 0.01)),
                error = function(e) "error")
stopifnot(identical(err, "error"))
ok("compare_with_zhang: missing Algorithm -> error")

# 7. paired_wins (H5): one win each
w <- paired_wins(c(0.9, 0.8, 0.7), c(0.8, 0.8, 0.9))
stopifnot(w$n == 3, w$fr_wins == 1, w$ties == 1, w$eu_wins == 1)
ok("paired_wins: 1 / 1 / 1")

# 8. paired_wins (H5): floating-point tie
w <- paired_wins(0.1 + 0.2, 0.3)
stopifnot((0.1 + 0.2) != 0.3, w$n == 1, w$fr_wins == 0, w$ties == 1, w$eu_wins == 0)
ok("paired_wins: 0.1 + 0.2 vs 0.3 -> tie")

# 9. compare_wins_with_zhang (H5): 98/100 vs 98/100
cw <- compare_wins_with_zhang(98, 100, 98, 100)
stopifnot(approx_eq(cw$p, 0.98), approx_eq(cw$p_Z, 0.98), approx_eq(cw$Diff, 0),
          approx_eq(cw$z, 0), isTRUE(cw$Within_2SE))
ok("compare_wins_with_zhang: 98/100 vs 98/100 -> z 0, TRUE")

# 10. compare_wins_with_zhang (H5): 70/100 vs 98/100
cw <- compare_wins_with_zhang(70, 100, 98, 100)
stopifnot(approx_eq(cw$Diff, -0.28),
          approx_eq(cw$SE_comb, sqrt(0.7 * 0.3 / 100 + 0.98 * 0.02 / 100)),
          approx_eq(cw$z, -5.8434, tol = 1e-4),
          isFALSE(cw$Within_2SE))
ok("compare_wins_with_zhang: 70/100 vs 98/100 -> z -5.8434, FALSE")

cat("ALL TESTS PASSED (10 cases)\n")
