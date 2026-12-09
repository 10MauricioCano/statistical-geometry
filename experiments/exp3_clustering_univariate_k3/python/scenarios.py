# ============================================================
# File: python/scenarios.py
# Experiment: exp3_clustering_univariate_k3
# Description: Named parameter scenarios for exp3 (mirrors R/scenarios.R)
# Reference: Zhang (2017) Ch.8.2, p.41, Table 8.2
# ============================================================
# Data definitions only — no I/O, no RNG. Tuples so they are safe as defaults.

SCENARIOS: dict[str, dict] = {
    # Zhang 2017, Ch. 8.2, p. 41, Table 8.2 — replication target.
    "zhang_t8_2": {
        "mu_list":     (1.0, 1.5, 2.0),
        "sigma_list":  (1.0, 1.5, 1.0),
        "description": "Zhang (2017) Table 8.2 replication",
        "zhang_reference": {
            # Zhang 2017, Table 8.2, p. 41 — accuracy (mean, SE) over 100 replications.
            "accuracy": {
                "Algorithm": ("Hierarchical + Fisher-Rao", "Hierarchical + Euclidean",
                              "K-Means + Fisher-Rao", "K-Means + Euclidean"),
                "Zhang_Accuracy": (0.905, 0.858, 0.961, 0.940),
                "Zhang_SE": (0.005, 0.007, 0.001, 0.001),
            },
            # Zhang 2017, p. 42 — paired wins of Fisher-Rao over Euclidean, out of 100.
            "wins": {
                "Method": ("Hierarchical", "K-Means"),
                "zhang_wins": (70, 98),
                "zhang_n": (100, 100),
            },
        },
    },
    # Own extension — NOT a replication of Zhang.
    "ext_mu123": {
        "mu_list":     (1.0, 2.0, 3.0),
        "sigma_list":  (1.0, 1.5, 2.0),
        "description": "own extension, not a replication of Zhang (2017)",
        "zhang_reference": None,  # not a replication: no Zhang values to compare against
    },
}

DEFAULT_SCENARIO: str = "zhang_t8_2"


def get_scenario(name: str = DEFAULT_SCENARIO) -> dict:
    """Return the scenario dict for `name`; raise KeyError listing valid names."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]
