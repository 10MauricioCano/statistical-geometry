# ============================================================
# File: R/scenarios.R
# Experiment: exp2_clustering_univariate_k2
# Description: Named parameter scenarios for exp2 (mirrors python/scenarios.py)
# Reference: Zhang (2017) Sec. 8.1, p. 39; Table 8.1, p. 39
# ============================================================
# Data definitions only — no I/O, no RNG. mu_list / sigma_list are lists, the
# type run_replications() and generate_dataset() expect.

SCENARIOS <- list(
  # Zhang 2017, Sec. 8.1, p. 39 — replication target (Table 8.1).
  zhang_t8_1 = list(
    mu_list     = list(1, 2),
    sigma_list  = list(1.5, 1.5),
    description = "Zhang (2017) Table 8.1 replication",
    zhang_reference = list(
      # Zhang 2017, Table 8.1, p. 39 — accuracy (mean, SE) over 100 replications,
      # figures as printed.
      accuracy = data.frame(
        Algorithm      = c("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                           "K-Means + Fisher-Rao", "K-Means + Euclidean"),
        Zhang_Accuracy = c(0.904, 0.922, 0.965, 0.965),
        Zhang_SE       = c(0.006, 0.006, 0.001,
                           0.01),   # K-Means + Euclidean: printed as 0.965 ± 0.01 in Table 8.1 (likely a typo for 0.001); used as printed (H9)
        stringsAsFactors = FALSE
      )
      # No `wins` entry (H5): Zhang does not report paired wins for Table 8.1.
    )
  )
)

DEFAULT_SCENARIO <- "zhang_t8_1"

get_scenario <- function(name = DEFAULT_SCENARIO) {
  if (!name %in% names(SCENARIOS)) {
    stop(sprintf("Unknown scenario '%s'. Available: %s",
                 name, paste(names(SCENARIOS), collapse = ", ")))
  }
  SCENARIOS[[name]]
}
