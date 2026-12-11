# ============================================================
# File: python/scenarios.py
# Experiment: exp4_clustering_bivariate
# Description: Named parameter scenarios for exp4 (mirrors R/scenarios.R)
# Reference: Zhang (2017) Sec. 8.3, p. 43; Table 8.3, p. 45
# ============================================================
# Data definitions only — no I/O, no RNG. Tuples so they are safe as defaults.
# Each sigma_list element is (sigma1, sigma2): diagonal covariance, same mu.

SCENARIOS: dict[str, dict] = {
    # Zhang 2017, Sec. 8.3, p. 43 — replication target (Table 8.3).
    "zhang_t8_3": {
        "mu_list":     (1.0, 1.5, 2.0),
        "sigma_list":  ((1.0, 2.0), (1.5, 2.5), (2.0, 3.0)),
        "description": "Zhang (2017) Table 8.3 replication",
        "zhang_reference": {
            # Zhang 2017, Table 8.3, p. 45 — accuracy (mean, SE) over 100 replications.
            "accuracy": {
                "Algorithm": ("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                              "K-Means + Fisher-Rao", "K-Means + Euclidean"),
                "Zhang_Accuracy": (0.860, 0.716, 0.937, 0.877),
                "Zhang_SE": (0.008, 0.012, 0.001, 0.003),
            },
            # No "wins" entry (H5): Zhang does not report paired wins for Table 8.3.
        },
    },
}

DEFAULT_SCENARIO: str = "zhang_t8_3"


def get_scenario(name: str = DEFAULT_SCENARIO) -> dict:
    """Return the scenario dict for `name`; raise KeyError listing valid names."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]
