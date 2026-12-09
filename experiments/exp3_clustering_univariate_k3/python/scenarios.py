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
    },
    # Own extension — NOT a replication of Zhang.
    "ext_mu123": {
        "mu_list":     (1.0, 2.0, 3.0),
        "sigma_list":  (1.0, 1.5, 2.0),
        "description": "own extension, not a replication of Zhang (2017)",
    },
}

DEFAULT_SCENARIO: str = "zhang_t8_2"


def get_scenario(name: str = DEFAULT_SCENARIO) -> dict:
    """Return the scenario dict for `name`; raise KeyError listing valid names."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {', '.join(SCENARIOS)}")
    return SCENARIOS[name]
