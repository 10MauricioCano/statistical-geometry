# ============================================================
# File: python/tests/test_reporting.py
# Experiment: common (shared by exp2-exp6)
# Description: Known-value tests for python/reporting.py (mirrors R/tests/test_reporting.R)
# Reference: decisions H4, H5, H6
# ============================================================
# Run from any directory: python -I experiments/common/python/tests/test_reporting.py

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reporting import (  # noqa: E402
    compare_wins_with_zhang,
    compare_with_zhang,
    paired_wins,
    summarize_accuracy,
)


def approx_eq(x: float, y: float, tol: float = 1e-12) -> bool:
    return abs(float(x) - float(y)) <= tol


def ok(name: str) -> None:
    print("OK:", name)


def main() -> None:
    # 1. summarize_accuracy (H4): x = (0.90, 0.95, 1.00)
    s = summarize_accuracy({"km_fr": [0.90, 0.95, 1.00]}, {"K-Means + Fisher-Rao": "km_fr"})
    assert list(s) == ["Algorithm", "Accuracy", "SE", "Replicated"]
    assert s["Algorithm"] == ["K-Means + Fisher-Rao"]
    assert approx_eq(s["Accuracy"][0], 0.95)
    assert approx_eq(s["SE"][0], 0.05 / math.sqrt(3))
    assert approx_eq(s["SE"][0], 0.028867513459481)
    assert s["Replicated"] == ["0.950 ± 0.029"]
    ok("summarize_accuracy: mean 0.95, SE 0.05/sqrt(3)")

    # 2. compare_with_zhang (H6): boundary z = 2 is inclusive
    zhang = {"Algorithm": ["A"], "Zhang_Accuracy": [0.940], "Zhang_SE": [0.004]}
    cmp = compare_with_zhang({"Algorithm": ["A"], "Accuracy": [0.950], "SE": [0.003]}, zhang)
    assert list(cmp) == ["Algorithm", "Accuracy", "SE", "Zhang_Accuracy", "Zhang_SE",
                         "Diff", "SE_comb", "z", "Within_2SE"]
    assert approx_eq(cmp["Diff"][0], 0.010)
    assert approx_eq(cmp["SE_comb"][0], 0.005)
    assert approx_eq(cmp["z"][0], 2.0)
    assert bool(cmp["Within_2SE"][0]) is True
    ok("compare_with_zhang: z = 2.0 -> Within_2SE TRUE (inclusive boundary)")

    # 3. compare_with_zhang (H6): just outside the boundary
    cmp = compare_with_zhang({"Algorithm": ["A"], "Accuracy": [0.951], "SE": [0.003]}, zhang)
    assert approx_eq(cmp["Diff"][0], 0.011)
    assert approx_eq(cmp["z"][0], 2.2)
    assert bool(cmp["Within_2SE"][0]) is False
    ok("compare_with_zhang: Accuracy 0.951 -> Within_2SE FALSE")

    # 4. compare_with_zhang (H6): SE_comb = 0 and Diff = 0 -> z = 0
    cmp = compare_with_zhang(
        {"Algorithm": ["A"], "Accuracy": [0.9], "SE": [0.0]},
        {"Algorithm": ["A"], "Zhang_Accuracy": [0.9], "Zhang_SE": [0.0]},
    )
    assert cmp["SE_comb"][0] == 0 and cmp["Diff"][0] == 0 and cmp["z"][0] == 0
    assert bool(cmp["Within_2SE"][0]) is True
    ok("compare_with_zhang: SE_comb 0, Diff 0 -> z 0")

    # 5. compare_with_zhang (H6): SE_comb = 0 and Diff != 0 -> z = +/-inf
    cmp = compare_with_zhang(
        {"Algorithm": ["A", "B"], "Accuracy": [0.9, 0.8], "SE": [0.0, 0.0]},
        {"Algorithm": ["A", "B"], "Zhang_Accuracy": [0.8, 0.9], "Zhang_SE": [0.0, 0.0]},
    )
    assert cmp["z"][0] == math.inf and cmp["z"][1] == -math.inf
    assert not any(cmp["Within_2SE"])
    ok("compare_with_zhang: SE_comb 0, Diff != 0 -> z +Inf / -Inf")

    # 6. compare_with_zhang (H6): Zhang algorithm missing from summary -> error
    try:
        compare_with_zhang(
            {"Algorithm": ["A"], "Accuracy": [0.9], "SE": [0.01]},
            {"Algorithm": ["B"], "Zhang_Accuracy": [0.9], "Zhang_SE": [0.01]},
        )
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for missing Algorithm")
    ok("compare_with_zhang: missing Algorithm -> error")

    # 7. paired_wins (H5): one win each
    w = paired_wins([0.9, 0.8, 0.7], [0.8, 0.8, 0.9])
    assert w == {"n": 3, "fr_wins": 1, "ties": 1, "eu_wins": 1}
    ok("paired_wins: 1 / 1 / 1")

    # 8. paired_wins (H5): floating-point tie
    assert (0.1 + 0.2) != 0.3
    w = paired_wins([0.1 + 0.2], [0.3])
    assert w == {"n": 1, "fr_wins": 0, "ties": 1, "eu_wins": 0}
    ok("paired_wins: 0.1 + 0.2 vs 0.3 -> tie")

    # 9. compare_wins_with_zhang (H5): 98/100 vs 98/100
    cw = compare_wins_with_zhang(98, 100, 98, 100)
    assert approx_eq(cw["p"], 0.98) and approx_eq(cw["p_Z"], 0.98)
    assert approx_eq(cw["Diff"], 0) and approx_eq(cw["z"], 0)
    assert cw["Within_2SE"] is True
    ok("compare_wins_with_zhang: 98/100 vs 98/100 -> z 0, TRUE")

    # 10. compare_wins_with_zhang (H5): 70/100 vs 98/100
    cw = compare_wins_with_zhang(70, 100, 98, 100)
    assert approx_eq(cw["Diff"], -0.28)
    assert approx_eq(cw["SE_comb"], math.sqrt(0.7 * 0.3 / 100 + 0.98 * 0.02 / 100))
    assert approx_eq(cw["z"], -5.8434, tol=1e-4)
    assert cw["Within_2SE"] is False
    ok("compare_wins_with_zhang: 70/100 vs 98/100 -> z -5.8434, FALSE")

    print("ALL TESTS PASSED (10 cases)")


if __name__ == "__main__":
    main()
