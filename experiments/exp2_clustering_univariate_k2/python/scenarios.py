# ============================================================
# File: python/scenarios.py
# Experiment: exp2_clustering_univariate_k2
# Description: Named parameter scenarios for exp2 (mirrors R/scenarios.R)
# Reference: Zhang (2017) Sec. 8.1, p. 39; Table 8.1, p. 39
# ============================================================
# Data definitions only — no I/O, no RNG. Tuples so they are safe as defaults.

SCENARIOS: dict[str, dict] = {
    # Zhang 2017, Sec. 8.1, p. 39 — replication target (Table 8.1).
    "zhang_t8_1": {
        "mu_list":     (1.0, 2.0),
        "sigma_list":  (1.5, 1.5),
        "description": "Zhang (2017) Table 8.1 replication",
        "zhang_reference": {
            # Zhang 2017, Table 8.1, p. 39 — accuracy (mean, SE) over 100 replications,
            # figures as printed.
            "accuracy": {
                "Algorithm": ("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                              "K-Means + Fisher-Rao", "K-Means + Euclidean"),
                "Zhang_Accuracy": (0.904, 0.922, 0.965, 0.965),
                "Zhang_SE": (0.006, 0.006, 0.001,
                             0.01),  # K-Means + Euclidean: printed as 0.965 ± 0.01 in Table 8.1 (likely a typo for 0.001); used as printed (H9)
            },
            # No "wins" entry (H5): Zhang does not report paired wins for Table 8.1.
        },
    },
}

DEFAULT_SCENARIO: str = "zhang_t8_1"


def get_scenario(name: str = DEFAULT_SCENARIO) -> dict:
    """Return the scenario dict for `name`; raise KeyError listing valid names."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]
