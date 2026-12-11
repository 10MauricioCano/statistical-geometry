# ============================================================
# File: R/scenarios.R
# Experiment: exp5_poisson_hellinger
# Description: Named parameter scenarios for exp5 (mirrors python/scenarios.py)
# Reference: Zhang (2017) Sec. 9.1, p. 49; Table 9.1, p. 49
# ============================================================
# Data definitions only — no I/O, no RNG. lambda_list is a list, the type
# run_replications() and generate_dataset_poisson() expect.

SCENARIOS <- list(
  # Zhang 2017, Sec. 9.1, p. 49 — replication target (Table 9.1).
  zhang_t9_1 = list(
    lambda_list = list(6, 8, 10),
    description = "Zhang (2017) Table 9.1 replication",
    zhang_reference = list(
      # Zhang 2017, Table 9.1, p. 49 — accuracy (mean, SE) over 100 replications.
      accuracy = data.frame(
        Algorithm      = c("Hierarchical + Hellinger", "Hierarchical + Euclidean",
                           "K-Means + Hellinger", "K-Means + Euclidean"),
        Zhang_Accuracy = c(0.792, 0.674, 0.922, 0.901),
        Zhang_SE       = c(0.010, 0.008, 0.004, 0.004),
        stringsAsFactors = FALSE
      ),
      # Paired wins of Hellinger over Euclidean, out of 100:
      # Hierarchical, Zhang 2017, p. 49; K-Means, Zhang 2017, p. 50.
      wins = data.frame(
        Method     = c("Hierarchical", "K-Means"),
        zhang_wins = c(83, 76),
        zhang_n    = c(100, 100),
        stringsAsFactors = FALSE
      )
    )
  )
)

DEFAULT_SCENARIO <- "zhang_t9_1"

get_scenario <- function(name = DEFAULT_SCENARIO) {
  if (!name %in% names(SCENARIOS)) {
    stop(sprintf("Unknown scenario '%s'. Available: %s",
                 name, paste(names(SCENARIOS), collapse = ", ")))
  }
  SCENARIOS[[name]]
}
