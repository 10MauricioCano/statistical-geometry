# ============================================================
# File: R/scenarios.R
# Experiment: exp4_clustering_bivariate
# Description: Named parameter scenarios for exp4 (mirrors python/scenarios.py)
# Reference: Zhang (2017) Sec. 8.3, p. 43; Table 8.3, p. 45
# ============================================================
# Data definitions only — no I/O, no RNG. mu_list / sigma_list are lists, the
# type run_replications() and generate_dataset_bivariate() expect; each
# sigma_list element is c(sigma1, sigma2) (diagonal covariance, same mu).

SCENARIOS <- list(
  # Zhang 2017, Sec. 8.3, p. 43 — replication target (Table 8.3).
  zhang_t8_3 = list(
    mu_list     = list(1.0, 1.5, 2.0),
    sigma_list  = list(c(1.0, 2.0), c(1.5, 2.5), c(2.0, 3.0)),
    description = "Zhang (2017) Table 8.3 replication",
    zhang_reference = list(
      # Zhang 2017, Table 8.3, p. 45 — accuracy (mean, SE) over 100 replications.
      accuracy = data.frame(
        Algorithm      = c("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                           "K-Means + Fisher-Rao", "K-Means + Euclidean"),
        Zhang_Accuracy = c(0.860, 0.716, 0.937, 0.877),
        Zhang_SE       = c(0.008, 0.012, 0.001, 0.003),
        stringsAsFactors = FALSE
      )
      # No `wins` entry (H5): Zhang does not report paired wins for Table 8.3.
    )
  )
)

DEFAULT_SCENARIO <- "zhang_t8_3"

get_scenario <- function(name = DEFAULT_SCENARIO) {
  if (!name %in% names(SCENARIOS)) {
    stop(sprintf("Unknown scenario '%s'. Available: %s",
                 name, paste(names(SCENARIOS), collapse = ", ")))
  }
  SCENARIOS[[name]]
}
