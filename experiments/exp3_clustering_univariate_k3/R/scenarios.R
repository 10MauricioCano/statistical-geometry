# ============================================================
# File: R/scenarios.R
# Experiment: exp3_clustering_univariate_k3
# Description: Named parameter scenarios for exp3 (mirrors python/scenarios.py)
# Reference: Zhang (2017) Ch.8.2, p.41, Table 8.2
# ============================================================
# Data definitions only — no I/O, no RNG. mu_list / sigma_list are lists, the
# type run_replications() and generate_dataset() expect.

SCENARIOS <- list(
  # Zhang 2017, Ch. 8.2, p. 41, Table 8.2 — replication target.
  zhang_t8_2 = list(
    mu_list     = list(1, 1.5, 2),
    sigma_list  = list(1, 1.5, 1),
    description = "Zhang (2017) Table 8.2 replication",
    zhang_reference = list(
      # Zhang 2017, Table 8.2, p. 41 — accuracy (mean, SE) over 100 replications.
      accuracy = data.frame(
        Algorithm      = c("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                           "K-Means + Fisher-Rao", "K-Means + Euclidean"),
        Zhang_Accuracy = c(0.905, 0.858, 0.961, 0.940),
        Zhang_SE       = c(0.005, 0.007, 0.001, 0.001),
        stringsAsFactors = FALSE
      ),
      # Zhang 2017, p. 42 — paired wins of Fisher-Rao over Euclidean, out of 100.
      wins = data.frame(
        Method     = c("Hierarchical", "K-Means"),
        zhang_wins = c(70, 98),
        zhang_n    = c(100, 100),
        stringsAsFactors = FALSE
      )
    )
  ),
  # Own extension — NOT a replication of Zhang.
  ext_mu123 = list(
    mu_list     = list(1, 2, 3),
    sigma_list  = list(1.0, 1.5, 2.0),
    description = "own extension, not a replication of Zhang (2017)",
    zhang_reference = NULL   # not a replication: no Zhang values to compare against
  )
)

DEFAULT_SCENARIO <- "zhang_t8_2"

get_scenario <- function(name = DEFAULT_SCENARIO) {
  if (!name %in% names(SCENARIOS)) {
    stop(sprintf("Unknown scenario '%s'. Available: %s",
                 name, paste(names(SCENARIOS), collapse = ", ")))
  }
  SCENARIOS[[name]]
}
