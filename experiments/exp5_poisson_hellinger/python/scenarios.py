# ============================================================
# File: python/scenarios.py
# Experiment: exp5_poisson_hellinger
# Description: Named parameter scenarios for exp5 (mirrors R/scenarios.R)
# Reference: Zhang (2017) Sec. 9.1, p. 49; Table 9.1, p. 49
# ============================================================
# Data definitions only — no I/O, no RNG. Tuples so they are safe as defaults.

SCENARIOS: dict[str, dict] = {
    # Zhang 2017, Sec. 9.1, p. 49 — replication target (Table 9.1).
    "zhang_t9_1": {
        "lambda_list": (6.0, 8.0, 10.0),
        "description": "Zhang (2017) Table 9.1 replication",
        "zhang_reference": {
            # Zhang 2017, Table 9.1, p. 49 — accuracy (mean, SE) over 100 replications.
            "accuracy": {
                "Algorithm": ("Hierarchical + Hellinger", "Hierarchical + Euclidean",
                              "K-Means + Hellinger", "K-Means + Euclidean"),
                "Zhang_Accuracy": (0.792, 0.674, 0.922, 0.901),
                "Zhang_SE": (0.010, 0.008, 0.004, 0.004),
            },
            # Paired wins of Hellinger over Euclidean, out of 100:
            # Hierarchical, Zhang 2017, p. 49; K-Means, Zhang 2017, p. 50.
            "wins": {
                "Method": ("Hierarchical", "K-Means"),
                "zhang_wins": (83, 76),
                "zhang_n": (100, 100),
            },
        },
    },
}

DEFAULT_SCENARIO: str = "zhang_t9_1"


def get_scenario(name: str = DEFAULT_SCENARIO) -> dict:
    """Return the scenario dict for `name`; raise KeyError listing valid names."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]
