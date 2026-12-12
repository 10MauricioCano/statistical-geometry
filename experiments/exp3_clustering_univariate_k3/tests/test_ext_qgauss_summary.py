# ============================================================
# File: tests/test_ext_qgauss_summary.py
# Experiment: exp3_clustering_univariate_k3
# Description: Known-value tests for the q-Gaussian extension summary (python/ext_qgauss.py)
#              (mirrors tests/test_ext_qgauss_summary.R). Values computed by hand.
#              EXTENSION (phase 1b), not a replication of Zhang (2017).
# Reference: decisions E4, E5; H4, H5 (experiments/common)
# ============================================================
# Run from any directory: python -I experiments/exp3_clustering_univariate_k3/tests/test_ext_qgauss_summary.py

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from ext_qgauss import (  # noqa: E402
    VS_REF_COLS,
    classify_fr_advantage,
    ext_qgauss_scenarios,
    ext_qgauss_summary,
    summarize_fr_eu,
)
from scenarios import SCENARIOS  # noqa: E402


def ok(name: str) -> None:
    print("OK:", name)


def mk(a: list[float], b: list[float]) -> dict[str, np.ndarray]:
    """results with km_fr = a, km_eu = b; hc_* filled with the same vectors."""
    a_arr, b_arr = np.array(a), np.array(b)
    return {"km_fr": a_arr, "km_eu": b_arr, "hc_fr": a_arr, "hc_eu": b_arr}


def main() -> None:
    # a) summarize_fr_eu: hand-computed cases
    cases = {
        "A": ([0.9, 0.8, 0.7, 0.6], [0.8, 0.8, 0.6, 0.6], 0.05, 0.0288675134595, 1.7320508075689, "no_difference", (2, 2, 0)),
        "B": ([0.95, 0.90, 0.85, 0.80], [0.90, 0.86, 0.80, 0.74], 0.05, 0.00408248290464, 12.2474487139159, "maintained", (4, 0, 0)),
        "C": ([0.7, 0.6, 0.5], [0.8, 0.7, 0.7], -0.133333333333333, 0.0333333333333333, -4.0, "reversed", (0, 0, 3)),
        "D": ([0.5, 0.6], [0.5, 0.6], 0.0, 0.0, 0.0, "no_difference", (0, 2, 0)),
        "E": ([0.6, 0.7], [0.5, 0.6], None, 0.0, math.inf, "maintained", (2, 0, 0)),
        "F": ([0.53, 0.51], [0.50, 0.50], 0.02, 0.01, 2.0, "no_difference", (2, 0, 0)),
    }
    for nm, (a, b, mean, se, z, cat, w) in cases.items():
        s = summarize_fr_eu(mk(a, b), f"case_{nm}", 0.5, "extension")
        print(f"  {nm}: diff_mean = {s['diff_mean'][0]:.15g}, diff_se = {s['diff_se'][0]:.15g}, "
              f"z = {s['z_diff'][0]:.13g}, {s['category'][0]}, wins {s['fr_wins'][0]}/{s['ties'][0]}/{s['eu_wins'][0]}")
        assert s["Method"] == ["K-Means", "Hierarchical"]
        assert all(s[c][0] == s[c][1] for c in s if c != "Method")   # hc_* = km_*
        if mean is not None:
            assert abs(s["diff_mean"][0] - mean) < 1e-12
        assert abs(s["diff_se"][0] - se) < 1e-12
        assert s["z_diff"][0] == z if math.isinf(z) else abs(s["z_diff"][0] - z) < 1e-9
        assert s["category"][0] == cat
        assert (s["n"][0], s["fr_wins"][0], s["ties"][0], s["eu_wins"][0]) == (len(a), *w)
        assert abs(s["acc_fr"][0] - np.mean(a)) < 1e-12 and abs(s["acc_eu"][0] - np.mean(b)) < 1e-12
    ok("a) summarize_fr_eu: cases A-F (diff mean/se 1e-12, z 1e-9 or exact Inf, category, wins)")

    # b) classify_fr_advantage at the boundaries. The 1e-9 slack (same as _within_2se) absorbs
    #    2 +/- 1e-10, so the points just outside it are 2 +/- 2e-9 (decision taken on BLOQUE 4:
    #    keep the rule, test 2.000000002 / -2.000000002; 2.0000000001 / -2.0000000001 stay no_difference).
    b_in = [2.000000002, -2.000000002, 2.0, -2.0, 2.0000000001, -2.0000000001]
    b_out = [classify_fr_advantage(z) for z in b_in]
    print(f"  {dict(zip(map(repr, b_in), b_out))}")
    assert b_out == ["maintained", "reversed", "no_difference", "no_difference", "no_difference", "no_difference"]
    ok("b) classify_fr_advantage: 2.000000002 maintained, -2.000000002 reversed; 2, -2 and +/-2.0000000001 "
       "(inside the 1e-9 slack) no_difference")

    # c) vs reference: SYNTHETIC RESULTS built to give the target means and SEs.
    #    x = m + c * (1, -1, 1, -1) has mean m and SE = sd / 2 = c / sqrt(3), so c = se * sqrt(3).
    def synth(m: float, se: float) -> list[float]:
        return list(m + se * math.sqrt(3) * np.array([1, -1, 1, -1]))

    res_c = {"zhang_t8_2": mk(synth(0.94, 0.0015), synth(0.90, 0.001)),
             "ext_c": mk(synth(0.95, 0.002), synth(0.90, 0.001))}
    s_c = ext_qgauss_summary(res_c, {"ext_c": 0.7})
    i = next(j for j in range(len(s_c["Method"])) if s_c["scenario"][j] == "ext_c" and s_c["Method"][j] == "K-Means")
    r = s_c["role"].index("reference")
    print(f"  synthetic: acc_fr = {s_c['acc_fr'][i]:.12f} (se {s_c['se_fr'][i]:.12f}) vs reference "
          f"{s_c['acc_fr'][r]:.12f} (se {s_c['se_fr'][r]:.12f}): dfr_vs_ref = {s_c['dfr_vs_ref'][i]:.12f}, "
          f"z_fr_vs_ref = {s_c['z_fr_vs_ref'][i]:.12f}")
    assert abs(s_c["acc_fr"][i] - 0.95) < 1e-12 and abs(s_c["se_fr"][i] - 0.002) < 1e-12
    assert abs(s_c["dfr_vs_ref"][i] - 0.01) < 1e-9 and abs(s_c["z_fr_vs_ref"][i] - 4) < 1e-9
    ok("c) ext_qgauss_summary vs reference (synthetic results): 0.95/0.002 vs 0.94/0.0015 -> dfr_vs_ref 0.01, z_fr_vs_ref 4")

    # d) one reference and two synthetic scenarios (q = 0.3 and 1.5), given in non-sorted order
    res_d = {"ext_hi": mk([0.9, 0.8, 0.85], [0.8, 0.8, 0.7]),
             "zhang_t8_2": mk([0.95, 0.9, 0.92], [0.9, 0.9, 0.91]),
             "ext_lo": mk([0.7, 0.75, 0.8], [0.72, 0.7, 0.6])}
    s_d = ext_qgauss_summary(res_d, {"ext_hi": 1.5, "ext_lo": 0.3})
    for j in range(len(s_d["Method"])):
        print(f"  {s_d['scenario'][j]:<11} q={s_d['q'][j]:<4} {s_d['role'][j]:<9} {s_d['Method'][j]:<12} "
              f"z_diff={s_d['z_diff'][j]:+.4f} {s_d['category'][j]:<13} dfr_vs_ref={s_d['dfr_vs_ref'][j]:+.4f} "
              f"z_diff_vs_ref={s_d['z_diff_vs_ref'][j]:+.4f}")
    assert len(s_d["Method"]) == 6
    assert s_d["q"] == [0.3, 0.3, 1.0, 1.0, 1.5, 1.5]
    assert s_d["Method"] == ["K-Means", "Hierarchical"] * 3
    assert s_d["role"] == ["extension", "extension", "reference", "reference", "extension", "extension"]
    assert s_d["scenario"] == ["ext_lo"] * 2 + ["zhang_t8_2"] * 2 + ["ext_hi"] * 2
    for j in range(6):
        vals = [s_d[c][j] for c in VS_REF_COLS]
        if s_d["role"][j] == "reference":
            assert all(math.isnan(v) for v in vals)
        else:
            assert not any(math.isnan(v) for v in vals)
    ok("d) ext_qgauss_summary: 6 rows, q 0.3 / 1 / 1.5, K-Means before Hierarchical, roles, NaN vs_ref in the reference")

    # e) ext_qgauss_scenarios() on the real SCENARIOS
    qs = ext_qgauss_scenarios()
    print(f"  {[(s, SCENARIOS[s]['q']) for s in qs]}")
    assert qs == ["ext_qgauss_q03", "ext_qgauss_q07", "ext_qgauss_q15"]
    assert [SCENARIOS[s]["q"] for s in qs] == [0.3, 0.7, 1.5]
    for s in qs:
        sc = SCENARIOS[s]
        print(f"  {s}: {sc['description']}")
        assert sc["mu_list"] == SCENARIOS["zhang_t8_2"]["mu_list"]
        assert sc["sigma_list"] == SCENARIOS["zhang_t8_2"]["sigma_list"]
        assert sc["family"] == "qgauss"
        assert "zhang_reference" in sc and sc["zhang_reference"] is None
        assert "not a replication" in sc["description"]
    assert "family" not in SCENARIOS["zhang_t8_2"] and "family" not in SCENARIOS["ext_mu123"]
    ok("e) ext_qgauss_scenarios(): q03 / q07 / q15 with q = 0.3 / 0.7 / 1.5; zhang_t8_2 mu/sigma; zhang_reference None; 'not a replication'")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
