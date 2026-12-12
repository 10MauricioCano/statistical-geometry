# ============================================================
# File: R/ext_qgauss.R
# Experiment: exp3_clustering_univariate_k3
# Description: q-Gaussian extension (phase 1b, NOT a replication of Zhang 2017):
#              loop over the ext_qgauss_* scenarios and paired Fisher-Rao vs
#              Euclidean summary (mirrors python/ext_qgauss.py)
# Reference: decisions E1, E3, E4, E5; H4, H5 (experiments/common)
# ============================================================
# Function definitions only. Requires, sourced by the caller:
#   ../../common/R/reporting.R (summarize_accuracy, paired_wins, .z_score) and
#   R/scenarios.R (SCENARIOS). Every path is built from exp_dir.

# Paired FR-vs-Euclidean comparisons: Method -> (Fisher-Rao column, Euclidean column)
EXT_QGAUSS_PAIRS <- list("K-Means" = c("km_fr", "km_eu"), "Hierarchical" = c("hc_fr", "hc_eu"))
EXT_QGAUSS_REFERENCE <- "zhang_t8_2"   # normal data, read as q = 1

ext_qgauss_scenarios <- function(scenarios = SCENARIOS) {
  # Names of the scenarios with family == "qgauss", by ascending q.
  is_qg <- vapply(scenarios, function(s) identical(s$family, "qgauss"), logical(1))
  qg <- names(scenarios)[is_qg]
  qg[order(vapply(scenarios[qg], function(s) s$q, numeric(1)))]
}

classify_fr_advantage <- function(z) {
  # Reading criterion fixed before running: z of the paired FR - Euclidean
  # difference, with the same inclusive 1e-9 slack as .within_2se (experiments/common).
  ifelse(z > 2 + 1e-9, "maintained", ifelse(z < -2 - 1e-9, "reversed", "no_difference"))
}

summarize_fr_eu <- function(results, scenario, q, role) {
  # results: data.frame with columns km_fr, km_eu, hc_fr, hc_eu (one row per replication).
  # Two rows (K-Means, Hierarchical): accuracies and SE (summarize_accuracy, H4), paired
  # difference d = fr - eu (summarize_accuracy over d), z_diff with the .z_score rule,
  # category (classify_fr_advantage) and paired wins (paired_wins, H5).
  stopifnot(is.data.frame(results), all(unlist(EXT_QGAUSS_PAIRS) %in% names(results)))
  do.call(rbind, lapply(names(EXT_QGAUSS_PAIRS), function(m) {
    cols <- EXT_QGAUSS_PAIRS[[m]]
    fr <- results[[cols[1]]]
    eu <- results[[cols[2]]]
    acc <- summarize_accuracy(data.frame(fr = fr, eu = eu, d = fr - eu),
                              c(fr = "fr", eu = "eu", d = "d"))
    z <- .z_score(acc$Accuracy[3], acc$SE[3])
    w <- paired_wins(fr, eu)
    data.frame(scenario = scenario, q = q, role = role, Method = m,
               acc_fr = acc$Accuracy[1], se_fr = acc$SE[1],
               acc_eu = acc$Accuracy[2], se_eu = acc$SE[2],
               diff_mean = acc$Accuracy[3], diff_se = acc$SE[3],
               z_diff = z, category = classify_fr_advantage(z),
               n = w$n, fr_wins = w$fr_wins, ties = w$ties, eu_wins = w$eu_wins,
               stringsAsFactors = FALSE)
  }))
}

ext_qgauss_summary <- function(results_by_scenario, q_by_scenario, reference = EXT_QGAUSS_REFERENCE) {
  # Pure function. results_by_scenario: named list of results data.frames, including
  # the reference; q_by_scenario: named numeric with q of each extension scenario.
  # The reference row gets q = 1 and role "reference"; the others role "extension".
  # Descriptive changes vs the reference of the same Method, independent SEs:
  #   d*_vs_ref = value - value_ref, z*_vs_ref = d*_vs_ref / sqrt(se^2 + se_ref^2)
  # for acc_fr, acc_eu and diff_mean; NA in the reference rows.
  stopifnot(reference %in% names(results_by_scenario))
  ext <- setdiff(names(results_by_scenario), reference)
  stopifnot(all(ext %in% names(q_by_scenario)))
  rows <- rbind(
    summarize_fr_eu(results_by_scenario[[reference]], reference, 1, "reference"),
    do.call(rbind, lapply(ext, function(s) {
      summarize_fr_eu(results_by_scenario[[s]], s, unname(q_by_scenario[[s]]), "extension")
    }))
  )
  ref <- rows[rows$role == "reference", ]
  j <- match(rows$Method, ref$Method)
  vs_ref <- function(v, se) {
    d <- rows[[v]] - ref[[v]][j]
    z <- .z_score(d, sqrt(rows[[se]]^2 + ref[[se]][j]^2))
    is_ref <- rows$role == "reference"
    d[is_ref] <- NA_real_
    z[is_ref] <- NA_real_
    list(d = d, z = z)
  }
  fr <- vs_ref("acc_fr", "se_fr")
  eu <- vs_ref("acc_eu", "se_eu")
  df <- vs_ref("diff_mean", "diff_se")
  rows$dfr_vs_ref    <- fr$d
  rows$z_fr_vs_ref   <- fr$z
  rows$deu_vs_ref    <- eu$d
  rows$z_eu_vs_ref   <- eu$z
  rows$ddiff_vs_ref  <- df$d
  rows$z_diff_vs_ref <- df$z
  rows <- rows[order(rows$q, match(rows$Method, names(EXT_QGAUSS_PAIRS))), ]
  rownames(rows) <- NULL
  rows
}

consolidate_ext_qgauss <- function(exp_dir, lang = c("R", "py"), scenarios = ext_qgauss_scenarios(),
                                   reference = EXT_QGAUSS_REFERENCE) {
  # Reads results/tables/<s>/replication_results_<lang>.csv for the reference (existing
  # CSVs, not re-run) and the q-Gaussian scenarios; writes
  # results/tables/ext_qgauss_summary_<lang>.csv (NA written as "NA").
  lang <- match.arg(lang)
  tables <- file.path(exp_dir, "results", "tables")
  all_s <- c(reference, scenarios)
  results <- setNames(lapply(all_s, function(s) {
    read.csv(file.path(tables, s, sprintf("replication_results_%s.csv", lang)))
  }), all_s)
  q_by <- vapply(scenarios, function(s) SCENARIOS[[s]]$q, numeric(1))
  summary <- ext_qgauss_summary(results, q_by, reference = reference)
  out <- file.path(tables, sprintf("ext_qgauss_summary_%s.csv", lang))
  write.csv(summary, out, row.names = FALSE, na = "NA")
  invisible(summary)
}

run_ext_qgauss <- function(exp_dir, scenarios = ext_qgauss_scenarios()) {
  # The loop (decision E5): one render of the exp3 notebook per named scenario.
  # Each scenario resets the RNG with set.seed(seed = 42) inside run_replications(),
  # so each q is reproducible on its own, independent of loop order.
  exp_dir <- normalizePath(exp_dir)
  rmd <- file.path(exp_dir, "notebooks", "exp3_clustering_k3.Rmd")
  lapply(scenarios, function(s) {
    rmarkdown::render(rmd, params = list(scenario = s),
                      output_file = paste0("exp3_clustering_k3_", s, ".html"),
                      envir = new.env(), quiet = TRUE)
  })
  consolidate_ext_qgauss(exp_dir, "R", scenarios = scenarios)
}
