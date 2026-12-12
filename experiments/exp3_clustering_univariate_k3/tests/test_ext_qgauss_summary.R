# ============================================================
# File: tests/test_ext_qgauss_summary.R
# Experiment: exp3_clustering_univariate_k3
# Description: Known-value tests for the q-Gaussian extension summary (R/ext_qgauss.R)
#              (mirrors tests/test_ext_qgauss_summary.py). Values computed by hand.
#              EXTENSION (phase 1b), not a replication of Zhang (2017).
# Reference: decisions E4, E5; H4, H5 (experiments/common)
# ============================================================
# Run from any directory: Rscript experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_summary.R

local({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  here <- if (length(file_arg) == 1) dirname(normalizePath(sub("^--file=", "", file_arg))) else "."
  source(file.path(here, "..", "..", "common", "R", "reporting.R"))
  source(file.path(here, "..", "R", "scenarios.R"))
  source(file.path(here, "..", "R", "ext_qgauss.R"))
})

ok <- function(name) cat("OK:", name, "\n")

# results with km_fr = a, km_eu = b; hc_* filled with the same vectors
mk <- function(a, b) data.frame(km_fr = a, km_eu = b, hc_fr = a, hc_eu = b)

# a) summarize_fr_eu: hand-computed cases
cases <- list(
  A = list(a = c(0.9, 0.8, 0.7, 0.6),     b = c(0.8, 0.8, 0.6, 0.6),
           mean = 0.05, se = 0.0288675134595, z = 1.7320508075689, cat = "no_difference", w = c(2, 2, 0)),
  B = list(a = c(0.95, 0.90, 0.85, 0.80), b = c(0.90, 0.86, 0.80, 0.74),
           mean = 0.05, se = 0.00408248290464, z = 12.2474487139159, cat = "maintained", w = c(4, 0, 0)),
  C = list(a = c(0.7, 0.6, 0.5),          b = c(0.8, 0.7, 0.7),
           mean = -0.133333333333333, se = 0.0333333333333333, z = -4, cat = "reversed", w = c(0, 0, 3)),
  D = list(a = c(0.5, 0.6),               b = c(0.5, 0.6),
           mean = 0, se = 0, z = 0, cat = "no_difference", w = c(0, 2, 0)),
  E = list(a = c(0.6, 0.7),               b = c(0.5, 0.6),
           mean = NA, se = 0, z = Inf, cat = "maintained", w = c(2, 0, 0)),
  F = list(a = c(0.53, 0.51),             b = c(0.50, 0.50),
           mean = 0.02, se = 0.01, z = 2, cat = "no_difference", w = c(2, 0, 0))
)
for (nm in names(cases)) {
  cs <- cases[[nm]]
  s <- summarize_fr_eu(mk(cs$a, cs$b), paste0("case_", nm), 0.5, "extension")
  cat(sprintf("  %s: diff_mean = %.15g, diff_se = %.15g, z = %.13g, %s, wins %d/%d/%d\n", nm,
              s$diff_mean[1], s$diff_se[1], s$z_diff[1], s$category[1], s$fr_wins[1], s$ties[1], s$eu_wins[1]))
  stopifnot(nrow(s) == 2L, identical(s$Method, c("K-Means", "Hierarchical")),
            isTRUE(all.equal(s[1, -4], s[2, -4], check.attributes = FALSE)))   # hc_* = km_*
  if (!is.na(cs$mean)) stopifnot(abs(s$diff_mean[1] - cs$mean) < 1e-12)
  stopifnot(abs(s$diff_se[1] - cs$se) < 1e-12,
            if (is.infinite(cs$z)) identical(s$z_diff[1], cs$z) else abs(s$z_diff[1] - cs$z) < 1e-9,
            s$category[1] == cs$cat,
            s$n[1] == length(cs$a), s$fr_wins[1] == cs$w[1], s$ties[1] == cs$w[2], s$eu_wins[1] == cs$w[3],
            abs(s$acc_fr[1] - mean(cs$a)) < 1e-12, abs(s$acc_eu[1] - mean(cs$b)) < 1e-12)
}
ok("a) summarize_fr_eu: cases A-F (diff mean/se 1e-12, z 1e-9 or exact Inf, category, wins)")

# b) classify_fr_advantage at the boundaries. The 1e-9 slack (same as .within_2se) absorbs
#    2 +/- 1e-10, so the points just outside it are 2 +/- 2e-9 (decision taken on BLOQUE 4:
#    keep the rule, test 2.000000002 / -2.000000002; 2.0000000001 / -2.0000000001 stay no_difference).
b_in  <- c(2.000000002, -2.000000002, 2, -2, 2.0000000001, -2.0000000001)
b_out <- classify_fr_advantage(b_in)
print(setNames(b_out, format(b_in, digits = 11)))
stopifnot(identical(b_out, c("maintained", "reversed", "no_difference", "no_difference",
                             "no_difference", "no_difference")))
ok("b) classify_fr_advantage: 2.000000002 maintained, -2.000000002 reversed; 2, -2 and +/-2.0000000001 (inside the 1e-9 slack) no_difference")

# c) vs reference: SYNTHETIC RESULTS built to give the target means and SEs.
#    x = m + c * (1, -1, 1, -1) has mean m and SE = sd / 2 = c / sqrt(3), so c = se * sqrt(3).
synth <- function(m, se) m + se * sqrt(3) * c(1, -1, 1, -1)
res_c <- list(
  zhang_t8_2 = mk(synth(0.94, 0.0015), synth(0.90, 0.001)),
  ext_c      = mk(synth(0.95, 0.002),  synth(0.90, 0.001))
)
s_c <- ext_qgauss_summary(res_c, c(ext_c = 0.7))
row <- s_c[s_c$scenario == "ext_c" & s_c$Method == "K-Means", ]
cat(sprintf("  synthetic: acc_fr = %.12f (se %.12f) vs reference %.12f (se %.12f): dfr_vs_ref = %.12f, z_fr_vs_ref = %.12f\n",
            row$acc_fr, row$se_fr, s_c$acc_fr[s_c$role == "reference"][1], s_c$se_fr[s_c$role == "reference"][1],
            row$dfr_vs_ref, row$z_fr_vs_ref))
stopifnot(abs(row$acc_fr - 0.95) < 1e-12, abs(row$se_fr - 0.002) < 1e-12,
          abs(row$dfr_vs_ref - 0.01) < 1e-9, abs(row$z_fr_vs_ref - 4) < 1e-9)
ok("c) ext_qgauss_summary vs reference (synthetic results): 0.95/0.002 vs 0.94/0.0015 -> dfr_vs_ref 0.01, z_fr_vs_ref 4")

# d) one reference and two synthetic scenarios (q = 0.3 and 1.5), given in non-sorted order
res_d <- list(
  ext_hi     = mk(c(0.9, 0.8, 0.85), c(0.8, 0.8, 0.7)),
  zhang_t8_2 = mk(c(0.95, 0.9, 0.92), c(0.9, 0.9, 0.91)),
  ext_lo     = mk(c(0.7, 0.75, 0.8), c(0.72, 0.7, 0.6))
)
s_d <- ext_qgauss_summary(res_d, c(ext_hi = 1.5, ext_lo = 0.3))
print(s_d[, c("scenario", "q", "role", "Method", "z_diff", "category", "dfr_vs_ref", "z_diff_vs_ref")])
vs_cols <- c("dfr_vs_ref", "z_fr_vs_ref", "deu_vs_ref", "z_eu_vs_ref", "ddiff_vs_ref", "z_diff_vs_ref")
stopifnot(nrow(s_d) == 6L,
          identical(s_d$q, c(0.3, 0.3, 1, 1, 1.5, 1.5)),
          identical(s_d$Method, rep(c("K-Means", "Hierarchical"), 3)),
          identical(s_d$role, c("extension", "extension", "reference", "reference", "extension", "extension")),
          identical(s_d$scenario, rep(c("ext_lo", "zhang_t8_2", "ext_hi"), each = 2)),
          all(is.na(as.matrix(s_d[s_d$role == "reference", vs_cols]))),
          !any(is.na(as.matrix(s_d[s_d$role == "extension", vs_cols]))))
ok("d) ext_qgauss_summary: 6 rows, q 0.3 / 1 / 1.5, K-Means before Hierarchical, roles, NA vs_ref in the reference")

# e) ext_qgauss_scenarios() on the real SCENARIOS
qs <- ext_qgauss_scenarios()
print(vapply(qs, function(s) SCENARIOS[[s]]$q, numeric(1)))
stopifnot(identical(qs, c("ext_qgauss_q03", "ext_qgauss_q07", "ext_qgauss_q15")),
          identical(unname(vapply(qs, function(s) SCENARIOS[[s]]$q, numeric(1))), c(0.3, 0.7, 1.5)))
for (s in qs) {
  sc <- SCENARIOS[[s]]
  cat(sprintf("  %s: %s\n", s, sc$description))
  stopifnot(identical(sc$mu_list, SCENARIOS$zhang_t8_2$mu_list),
            identical(sc$sigma_list, SCENARIOS$zhang_t8_2$sigma_list),
            identical(sc$family, "qgauss"),
            "zhang_reference" %in% names(sc), is.null(sc$zhang_reference),
            grepl("not a replication", sc$description, fixed = TRUE))
}
stopifnot(is.null(SCENARIOS$zhang_t8_2$family), is.null(SCENARIOS$ext_mu123$family))
ok("e) ext_qgauss_scenarios(): q03 / q07 / q15 with q = 0.3 / 0.7 / 1.5; zhang_t8_2 mu/sigma; zhang_reference NULL; 'not a replication'")

cat("ALL TESTS PASSED\n")
