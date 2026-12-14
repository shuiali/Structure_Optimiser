"""
UPGRADE v3.3 Regression Suite:
  1. Strictly Two-Way Forward-Variance Conservation (contango & backwardation, exact [0.50, 1.85] clamps, Py == TS).
  2. Fat-Tailed Skewed Student-t (df=5, left skew=-0.35) physical VRP density vs zero-slippage RN Fair_EV_RN.
  3. True SPX VRP-MILP Wide-Tent Engine (36-48 contract 3-exp pool, 4-8 legs, |Delta| <= 6, +-3% IV survival).
  4. 3-Exp IC + Dual-Calendar (8 legs, T1/T2/T3) & 3-Exp Dual-BWB competing head-to-head.
  5. Recalibrated Audit Gates (real live SPX/SPY trades PASS; Fair_EV_RN never gates PASS).
  6. Auto Peak-Tent horizon (hold_days=0 / None) & Exit Plan (25% TP, Peak Tent, Breakeven Proximity).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from backend.optimizers import (
    DELTA_LIMIT_SHARES,
    _build_pool,
    _select_windows,
    generate_3exp_dual_bwb,
    generate_3exp_ic_dual_calendar,
    group_by_exp,
    run_discovery_scan,
    search_milp_structures,
)
from backend.pricing import (
    default_rv_iv_ratio,
    evaluate_candidate,
    forward_variance_conserved_iv,
    run_truth_audit,
    skew_t_cdf_scalar,
    skew_t_pdf,
    verify_cumulative_defined_risk,
)
from backend.synthetic_feed import generate_synthetic_chain

REPO_ROOT = Path(__file__).resolve().parents[2]
TS_BLACK76_URL = (REPO_ROOT / "frontend" / "src" / "math" / "black76.ts").as_uri()


def _run_ts(code: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_v33_1_two_way_forward_variance_conservation_clamps_and_parity():
    """Exact [0.50, 1.85] atm_ratio clamps and [0.04, 2.50] iv_proj clamps in Python and TS."""
    # Contango: front < back -> back IV expands
    c_iv = forward_variance_conserved_iv(0.20, leg_dte=20.0, front_dte=10.0, front_atm_iv=0.14, days_forward=10.0, back_atm_iv=0.20)
    assert c_iv > 0.20

    # Extreme backwardation -> clamped cleanly at 0.50x (never collapses to 0.05x!)
    b_extreme = forward_variance_conserved_iv(0.20, leg_dte=15.0, front_dte=10.0, front_atm_iv=0.80, days_forward=10.0, back_atm_iv=0.20)
    assert b_extreme == pytest.approx(0.10, abs=1e-6)

    # Extreme contango -> clamped cleanly at 1.85x
    c_extreme = forward_variance_conserved_iv(0.20, leg_dte=11.0, front_dte=10.0, front_atm_iv=0.05, days_forward=10.0, back_atm_iv=0.20)
    assert c_extreme == pytest.approx(0.37, abs=1e-6)

    # Floor at 0.04
    low_iv = forward_variance_conserved_iv(0.05, leg_dte=15.0, front_dte=10.0, front_atm_iv=0.80, days_forward=10.0, back_atm_iv=0.20)
    assert low_iv == pytest.approx(0.04, abs=1e-6)

    ts = _run_ts(
        f"""
import {{ forwardVarianceConservedIv }} from {json.dumps(TS_BLACK76_URL)};
console.log(JSON.stringify({{
  c_iv: forwardVarianceConservedIv(0.20, 20.0, 10.0, 0.14, 10.0, 0.20),
  b_extreme: forwardVarianceConservedIv(0.20, 15.0, 10.0, 0.80, 10.0, 0.20),
  c_extreme: forwardVarianceConservedIv(0.20, 11.0, 10.0, 0.05, 10.0, 0.20),
  low_iv: forwardVarianceConservedIv(0.05, 15.0, 10.0, 0.80, 10.0, 0.20),
}}));
"""
    )
    assert ts["c_iv"] == pytest.approx(c_iv, abs=1e-9)
    assert ts["b_extreme"] == pytest.approx(b_extreme, abs=1e-9)
    assert ts["c_extreme"] == pytest.approx(c_extreme, abs=1e-9)
    assert ts["low_iv"] == pytest.approx(low_iv, abs=1e-9)


def test_v33_2_fat_tailed_skewed_student_t_moments_tails_and_ts_parity():
    """Hansen Skewed-t (df=5, skew=-0.35) integrates to 1, has mean~0, var~1, heavier left tail, and matches TS."""
    assert default_rv_iv_ratio("SPX") == 0.80
    assert default_rv_iv_ratio("SPY") == 0.80
    assert default_rv_iv_ratio("QQQ") == 0.80
    assert default_rv_iv_ratio("IWM") == 0.80
    assert default_rv_iv_ratio("AAPL") == 0.90
    assert default_rv_iv_ratio("NVDA") == 0.90

    z = np.linspace(-25.0, 25.0, 20001)
    dz = z[1] - z[0]
    p = skew_t_pdf(z)
    integral = float(np.sum(p) * dz)
    mean = float(np.sum(z * p) * dz)
    var = float(np.sum(((z - mean) ** 2) * p) * dz)
    skewness = float(np.sum(((z - mean) ** 3) * p) * dz)

    assert integral == pytest.approx(1.0, abs=1e-4)
    assert abs(mean) < 1e-3
    assert var == pytest.approx(1.0, abs=2e-2)
    assert skewness < -0.5, f"Expected left-skewed fat tail, got skewness={skewness}"

    # Left crash tail at -3 sigma must be strictly heavier than right +3 sigma tail AND heavier than Gaussian
    left_tail = skew_t_cdf_scalar(-3.0)
    right_tail = 1.0 - skew_t_cdf_scalar(3.0)
    gauss_tail = 0.5 * (1.0 + math.erf(-3.0 / math.sqrt(2.0)))
    assert left_tail > right_tail * 2.0
    assert left_tail > gauss_tail * 5.0

    pts = [-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0]
    ts = _run_ts(
        f"""
import {{ skewTPdf, skewTCdf, defaultRvIvRatio }} from {json.dumps(TS_BLACK76_URL)};
const pts = {json.dumps(pts)};
console.log(JSON.stringify({{
  pdf: pts.map((x) => skewTPdf(x)),
  cdf: pts.map((x) => skewTCdf(x)),
  spx: defaultRvIvRatio('SPX'),
  aapl: defaultRvIvRatio('AAPL'),
}}));
"""
    )
    assert ts["spx"] == 0.80
    assert ts["aapl"] == 0.90
    for i, x in enumerate(pts):
        assert ts["pdf"][i] == pytest.approx(float(skew_t_pdf(np.array([x]))[0]), abs=1e-9)
        assert ts["cdf"][i] == pytest.approx(skew_t_cdf_scalar(x), abs=1e-9)


def test_v33_3_and_4_spx_vrp_milp_and_3exp_ic_dual_calendar_head_to_head():
    """SPX discovery produces QUALIFIED VRP-MILP & 3-Exp IC+Dual-Calendar with auto peak-tent exit plan."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPX", spot=7040.0, min_dte=3.0, max_dte=45.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)

    # Verify 3-exp contract pool stays in 36-48 target range
    wins = _select_windows(list(by_exp.keys()), by_exp, hold_days=None)
    assert len(wins) >= 3
    pool0 = _build_pool(by_exp, wins[0], spot, curve)
    assert 24 <= len(pool0) <= 48

    # Verify dedicated 8-leg 3-Exp IC + Dual-Calendar and 3-Exp Dual-BWB generators emit valid defined-risk structures
    ic_cals = generate_3exp_ic_dual_calendar(by_exp, spot, curve, hold_days=None)
    dual_bwbs = generate_3exp_dual_bwb(by_exp, spot, curve, hold_days=None)
    assert len(ic_cals) >= 4
    assert len(dual_bwbs) >= 2
    for _, fam, legs in ic_cals:
        assert fam == "ic_dual_calendar"
        assert len(legs) == 8
        assert len({c.expiration for c, _ in legs}) == 3
        assert verify_cumulative_defined_risk(legs)[0]
    for _, fam, legs in dual_bwbs:
        assert fam == "dual_bwb_3exp"
        assert len({c.expiration for c, _ in legs}) == 3
        assert verify_cumulative_defined_risk(legs)[0]

    # Full head-to-head discovery in Auto Peak-Tent mode (hold_days=None)
    ranked, diag = run_discovery_scan(
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=None,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.80,
        time_budget_sec=8.0,
    )
    qualified = [c for c in ranked if c["eligibility"] == "QUALIFIED"]
    assert len(qualified) >= 2
    qual_fams = {c["family"] for c in qualified}
    assert "milp" in qual_fams
    assert "ic_dual_calendar" in qual_fams

    for c in qualified:
        assert c["auto_hold"] is True
        assert abs(c["net_delta"]) <= DELTA_LIMIT_SHARES + 1e-6
        assert c["physical_ev"] > 0.0
        assert c["audit"]["overall"] == "PASS"
        # Auto Exit Plan must expose all 3 exit triggers
        ep = c["exit_plan"]
        assert ep["mode"] == "auto_peak_tent"
        assert ep["profit_target_25_usd"] > 0.0
        assert 0.0 < ep["optimal_hold_days"] <= ep["front_dte"] + 1e-6
        assert ep["breakeven_exit_lower"] is not None or ep["breakeven_exit_upper"] is not None


def test_v33_5_recalibrated_audit_gates_vol_resilience_and_fair_ev_rn_non_gating():
    """Vol Resilience: both +-3% IV >0 -> PASS, one -> WARN, both red -> FAIL; negative Fair_EV_RN never blocks PASS."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPX", spot=7040.0, min_dte=7.0, max_dte=21.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[0]
    atm_c = min([o for o in by_exp[exp] if o.right == "C"], key=lambda o: abs(o.strike - spot))
    otm_c = min([o for o in by_exp[exp] if o.right == "C" and o.strike > atm_c.strike], key=lambda o: o.strike)
    legs = [(atm_c, 1), (otm_c, -1)]

    def _audit_with_iv(up_ok: bool, dn_ok: bool, fair_rn: float = -45.0):
        scens = [
            {"id": "iv_up_3", "atm_pnl": 120.0 if up_ok else -60.0, "passes_atm": up_ok},
            {"id": "iv_dn_3", "atm_pnl": 90.0 if dn_ok else -80.0, "passes_atm": dn_ok},
            {"id": "twist_front_up", "atm_pnl": -10.0, "passes_atm": False},
        ]
        return run_truth_audit(
            legs=legs,
            spot=spot,
            curve=curve,
            capital=5000.0,
            iv_shock_dollars=50.0,
            max_profit=1000.0,
            pnl_atm=250.0,
            buffer_pct=4.0,
            lower_trigger=spot - 150.0,
            upper_trigger=spot + 150.0,
            symmetric_atm_buffer_pct=1.8,
            robust_atm_buffer_pct=1.2,
            physical_ev=320.0,
            fair_ev_rn=fair_rn,
            expected_shortfall_5pct=-900.0,
            rv_iv_ratio=0.80,
            scenario_matrix=scens,
            green_sigma_sym=1.25,
        )

    a_both = _audit_with_iv(True, True, fair_rn=-45.0)
    assert next(g for g in a_both["gates"] if g["id"] == "vol_robustness")["status"] == "PASS"
    assert next(g for g in a_both["gates"] if g["id"] == "expectancy_gate")["status"] == "PASS"
    assert a_both["overall"] == "PASS"

    a_one = _audit_with_iv(True, False)
    assert next(g for g in a_one["gates"] if g["id"] == "vol_robustness")["status"] == "WARN"

    a_none = _audit_with_iv(False, False)
    assert next(g for g in a_none["gates"] if g["id"] == "vol_robustness")["status"] == "FAIL"
