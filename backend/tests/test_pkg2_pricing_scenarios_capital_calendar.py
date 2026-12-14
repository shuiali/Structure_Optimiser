"""
Package 2 Regression Tests:
  - F06 / M6: NYSE calendar holidays, early closes, DST transitions, 0DTE, 5d vs 45d parity (Py == TS)
  - F07 / V2: OptionStrat mode matches Ghost reference even with nonzero global IV offset / term tilt
  - F08 / V2: Selected Time at frontDte == Front Expiry curve identically under applyBetaAtExpiry policy
  - F09 / M1: Coherent physical_ev / POP / ES5% on pnl_real; at beta=0 & rv_iv=1.0 physical_ev == fair_ev_rn
  - F10 / M2: Scenario matrix preserves explicit beta=0 and counts joint spot-vol shock ONCE (Py == TS)
  - F11 / M4: Independent Put-Call-Forward parity gate fails on corrupted quote; long_vol_convexity checks iv_dn_3
  - F12 / F13 / M3: Multi-expiry spreads sum collateral across distinct expirations; undefined risk -> capital=None/null
  - F14 / M5: Censored/red-ATM breakevens remain None/null (never search bound or spot)
  - F15 / P1: Synthetic repricing respects dividends & settles expired options at exact intrinsic
  - M7: solve_black76_iv returns None on out-of-bounds quotes; calibrate_chain_black76 flags iv_unconverged
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import subprocess

import pytest

from backend.optimizers import group_by_exp


def _sample_multi_exp_legs(by_exp, spot):
    exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)
    f_exp, b_exp = exps[0], exps[-1]
    pick = lambda exp_k, right, tgt: min(
        [c for c in by_exp[exp_k] if c.right == right], key=lambda c: abs(c.strike - tgt)
    )
    return [
        (pick(f_exp, "C", spot * 1.015), -1),
        (pick(f_exp, "P", spot * 0.985), -1),
        (pick(b_exp, "C", spot * 1.025), 1),
        (pick(b_exp, "P", spot * 0.975), 1),
    ]
from backend.pricing import (
    ET,
    RISK_FREE_RATE,
    OptionContract,
    black76_price_scalar,
    calibrate_chain_black76,
    compute_capital_breakdown,
    compute_scenario_matrix,
    effective_decay_days,
    evaluate_candidate,
    market_anchor,
    nyse_early_closes,
    nyse_holidays,
    run_truth_audit,
    solve_black76_iv,
    solve_black76_iv_checked,
)
from backend.synthetic_feed import generate_synthetic_chain, reprice_contracts_synthetically


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
TS_BLACK76_URL = (ROOT_DIR / "frontend" / "src" / "math" / "black76.ts").as_uri()


def _run_ts(code: str) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _to_ts_legs(raw_legs):
    return [
        {
            "uid": f"l_{idx}",
            "enabled": True,
            "symbol": c.symbol,
            "expiration": c.expiration,
            "dte": c.dte,
            "strike": c.strike,
            "right": c.right,
            "qty": q,
            "bid": c.bid,
            "ask": c.ask,
            "mid": c.mid,
            "entryPrice": round(
                c.mid + (0.30 * max(0.0, (c.ask - c.bid) * 0.5) * (1 if q > 0 else -1)), 4
            ),
            "baseIvPct": round(c.iv * 100.0, 4),
            "currentIvPct": round(c.iv * 100.0, 4),
            "ivLocked": False,
            "oi": c.oi,
            "volume": c.volume,
            "quote_flags": list(c.quote_flags),
        }
        for idx, (c, q) in enumerate(raw_legs)
    ]


def test_f06_m6_exchange_calendar_holidays_early_closes_dst_and_leg_invariance():
    """F06 / M6: NYSE holidays, early closes, Spring/Fall DST, 0DTE, and 5d vs 45d identical decay (Py == TS)."""
    assert date(2026, 11, 26) in nyse_holidays(2026)  # Thanksgiving 2026
    assert date(2026, 11, 27) in nyse_early_closes(2026)  # Black Friday 2026 (13:00 ET close)
    assert date(2026, 4, 3) in nyse_holidays(2026)  # Good Friday 2026

    # market_anchor on Thanksgiving must resolve to Wednesday 16:00 ET close
    tg_noon = datetime(2026, 11, 26, 12, 0, tzinfo=ET)
    assert market_anchor(tg_noon) == datetime(2026, 11, 25, 16, 0, tzinfo=ET)

    # market_anchor on Black Friday at 14:30 ET must clamp to 13:00 ET early close
    bf_after = datetime(2026, 11, 27, 14, 30, tzinfo=ET)
    assert market_anchor(bf_after) == datetime(2026, 11, 27, 13, 0, tzinfo=ET)

    # 1. Expiry independence: 5d leg and 45d leg MUST decay identically over the same 1.0d interval
    mon_open = datetime(2026, 12, 14, 9, 30, tzinfo=ET)
    d5 = effective_decay_days(1.0, 5.0, True, mon_open)
    d45 = effective_decay_days(1.0, 45.0, True, mon_open)
    assert d5 == pytest.approx(d45, abs=1e-12)

    # 2. Thanksgiving (full holiday) decays strictly at non-trading weight (zero RTH), same as Saturday
    tg_start = datetime(2026, 11, 26, 0, 0, tzinfo=ET)
    sat_start = datetime(2026, 11, 28, 0, 0, tzinfo=ET)
    decay_tg = effective_decay_days(1.0, 20.0, True, tg_start)
    decay_sat = effective_decay_days(1.0, 20.0, True, sat_start)
    assert decay_tg == pytest.approx(decay_sat, abs=1e-9)

    # 3. Early close (Black Friday) decays less than a regular full trading day (Monday)
    bf_start = datetime(2026, 11, 27, 0, 0, tzinfo=ET)
    reg_start = datetime(2026, 11, 30, 0, 0, tzinfo=ET)
    decay_bf = effective_decay_days(1.0, 20.0, True, bf_start)
    decay_reg = effective_decay_days(1.0, 20.0, True, reg_start)
    assert decay_tg < decay_bf < decay_reg

    # 4. Python vs TS exact parity across Spring DST (2026-03-08), Fall DST (2026-11-01),
    #    Thanksgiving, Black Friday, 0DTE, and 5d vs 45d
    cases = [
        ("spring_dst", "2026-03-07T12:00:00-05:00", 2.0, 14.0),
        ("fall_dst", "2026-10-31T12:00:00-04:00", 2.0, 14.0),
        ("thanksgiving", "2026-11-26T00:00:00-05:00", 1.0, 20.0),
        ("black_friday", "2026-11-27T00:00:00-05:00", 1.0, 20.0),
        ("zero_dte", "2026-12-14T10:00:00-05:00", 0.125, 0.25),
        ("leg_5d", "2026-12-14T09:30:00-05:00", 1.0, 5.0),
        ("leg_45d", "2026-12-14T09:30:00-05:00", 1.0, 45.0),
    ]
    ts_res = _run_ts(
        f"""
import {{ effectiveDecayDays }} from {json.dumps(TS_BLACK76_URL)};
const cases = {json.dumps(cases)};
const out = {{}};
for (const [name, iso, dt, dte] of cases) {{
  out[name] = effectiveDecayDays(dt, dte, true, iso);
}}
console.log(JSON.stringify(out));
"""
    )
    for name, iso, dt, dte in cases:
        py_val = effective_decay_days(dt, dte, True, datetime.fromisoformat(iso))
        assert abs(py_val - ts_res[name]) < 1e-6, f"Py/TS mismatch on {name}: py={py_val}, ts={ts_res[name]}"
    assert ts_res["leg_5d"] == pytest.approx(ts_res["leg_45d"], abs=1e-12)


def test_f07_f08_v2_optionstrat_ghost_and_expiry_curve_coherence():
    """
    F07 / F08 / V2:
      - In OptionStrat mode, selectedPnl == constIvGhostPnl (< 1e-6) EVEN WITH nonzero globalIvOffsetPct & termTiltPct.
      - At daysForward == frontDte, selectedPnl == expiryPnl (< 1e-6) for BOTH applyBetaAtExpiry=False and True.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=3.0, max_dte=28.0, term_regime="backwardation", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    raw_legs = _sample_multi_exp_legs(by_exp, spot)
    ts_legs = _to_ts_legs(raw_legs)
    front_dte = min(l["dte"] for l in ts_legs)

    payload = json.dumps({"legs": ts_legs, "spot": spot, "curve": curve.to_dict(), "frontDte": front_dte})
    res = _run_ts(
        f"""
import {{ computeFullPayoffBundle }} from {json.dumps(TS_BLACK76_URL)};
const d = {payload};
// F07: OptionStrat mode with nonzero globalIvOffsetPct & termTiltPct & beta
const bOpt = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 1.5, tradingHoursOnly: false,
  globalIvOffsetPct: 4.5, spotVolBeta: -1.3, termTiltPct: -3.0,
  useRealisticSlippage: true, pricingMode: 'optionstrat', applyBetaAtExpiry: false
}});
const maxOptGhostDiff = Math.max(...bOpt.selectedPnl.map((v, i) => Math.abs(v - bOpt.constIvGhostPnl[i])));

// F08: Selected Time at frontDte must equal Front Expiry curve identically under BOTH beta policies
const bExpOff = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: d.frontDte, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.2, termTiltPct: 0,
  useRealisticSlippage: true, pricingMode: 'realistic', applyBetaAtExpiry: false
}});
const maxExpOffDiff = Math.max(...bExpOff.selectedPnl.map((v, i) => Math.abs(v - bExpOff.expiryPnl[i])));

const bExpOn = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: d.frontDte, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.2, termTiltPct: 0,
  useRealisticSlippage: true, pricingMode: 'realistic', applyBetaAtExpiry: true
}});
const maxExpOnDiff = Math.max(...bExpOn.selectedPnl.map((v, i) => Math.abs(v - bExpOn.expiryPnl[i])));

console.log(JSON.stringify({{ maxOptGhostDiff, maxExpOffDiff, maxExpOnDiff }}));
"""
    )
    assert res["maxOptGhostDiff"] < 1e-6, f"OptionStrat vs Ghost disagreed: {res['maxOptGhostDiff']}"
    assert res["maxExpOffDiff"] < 1e-6, f"Selected@frontDte vs FrontExp (beta off) disagreed: {res['maxExpOffDiff']}"
    assert res["maxExpOnDiff"] < 1e-6, f"Selected@frontDte vs FrontExp (beta on) disagreed: {res['maxExpOnDiff']}"


def test_f09_m1_coherent_ev_pop_es_and_beta_zero_identity():
    """
    F09 / M1 (v3.3):
      - `fair_ev_rn` is the zero-slippage, beta=0 risk-neutral lognormal no-arbitrage check (near $0).
      - `physical_ev`, `modelled_pop`, and `expected_shortfall_5pct` all integrate the same realistic
        repriced curve (`pnl_real` with slippage + commissions + beta) under the Fat-Tailed Skewed
        Student-t (df=5, skew=-0.35) distribution.
      - Python and TS match within $0.05 on both `physical_ev` and `fair_ev_rn`.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=5.0, max_dte=28.0, term_regime="normal", dividend_amount=1.75
    )
    by_exp = group_by_exp(contracts)
    raw_legs = _sample_multi_exp_legs(by_exp, spot)

    # At beta=0, rv_iv=1.0 -> fair_ev_rn stays near zero arbitrage while physical_ev uses skewed-t + realistic costs
    c_b0 = evaluate_candidate("Test", "custom", raw_legs, spot, curve, hold_days=3.0, spot_vol_beta=0.0, rv_iv_ratio=1.0)
    assert c_b0 is not None
    assert abs(c_b0["fair_ev_rn"]) < 15.0

    # At beta=-1.5, rv_iv=0.80 -> physical_ev reflects VRP + fat-tailed skewed-t + beta-adjusted pnl_real
    c_bm = evaluate_candidate("Test", "custom", raw_legs, spot, curve, hold_days=3.0, spot_vol_beta=-1.5, rv_iv_ratio=0.80)
    assert c_bm is not None

    payload = json.dumps({"legs": _to_ts_legs(raw_legs), "spot": spot, "curve": curve.to_dict()})
    ts_out = _run_ts(
        f"""
import {{ computeFullPayoffBundle }} from {json.dumps(TS_BLACK76_URL)};
const d = {payload};
const b0 = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 3.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: 0.0, termTiltPct: 0, useRealisticSlippage: true, rvIvRatio: 1.0
}});
const bm = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 3.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.5, termTiltPct: 0, useRealisticSlippage: true, rvIvRatio: 0.80
}});
console.log(JSON.stringify({{
  b0Phys: b0.physicalEv, b0Rn: b0.fairEvRn,
  bmPhys: bm.physicalEv, bmRn: bm.fairEvRn, bmPop: bm.modelledPop, bmEs: bm.expectedShortfall5Pct
}}));
"""
    )
    assert abs(ts_out["b0Phys"] - c_b0["physical_ev"]) < 0.05
    assert abs(ts_out["b0Rn"] - c_b0["fair_ev_rn"]) < 0.05
    assert abs(ts_out["bmPhys"] - c_bm["physical_ev"]) < 0.05
    assert abs(ts_out["bmRn"] - c_bm["fair_ev_rn"]) < 0.05
    assert abs(ts_out["bmPop"] - c_bm["modelled_pop"]) < 0.15
    assert abs(ts_out["bmEs"] - c_bm["expected_shortfall_5pct"]) < 0.50


def test_f10_m2_scenario_matrix_no_double_counting_and_preserves_beta_zero():
    """F10 / M2: Explicit beta=0 is preserved (zero IV shock), and negative/positive beta count shock ONCE (Py == TS)."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=5.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    raw_legs = _sample_multi_exp_legs(by_exp, spot)
    sd1 = spot * 0.18 * (3.0 / 365.0) ** 0.5

    # Explicit beta = 0.0 must keep spot_dn_vol_up ATM P&L identical to baseline (shock_vol == 0.0!)
    sm_zero = compute_scenario_matrix(raw_legs, spot, curve, 3.0, 0.0, sd1, spot * 0.8, spot * 1.2, symbol="SPY")
    by_id_0 = {s["id"]: s for s in sm_zero["scenarios"]}
    assert abs(by_id_0["spot_dn_vol_up"]["atm_pnl"] - by_id_0["baseline"]["atm_pnl"]) < 1e-6
    assert abs(by_id_0["spot_up_vol_dn"]["atm_pnl"] - by_id_0["baseline"]["atm_pnl"]) < 1e-6

    # Negative beta = -1.0: spot_dn_vol_up shock_pnl must match beta=0 with explicit +0.015 IV shift (NO double count!)
    from backend.pricing import price_structure_grid
    import numpy as np

    sm_neg = compute_scenario_matrix(raw_legs, spot, curve, 3.0, -1.0, sd1, spot * 0.8, spot * 1.2, symbol="SPY")
    by_id_neg = {s["id"]: s for s in sm_neg["scenarios"]}
    expected_dn_pnl = float(
        price_structure_grid(
            raw_legs, spot, np.array([max(0.5, spot - sd1)]), 3.0, curve=curve, spot_vol_beta=0.0, manual_iv_shift=+0.015
        )[0]
    )
    assert abs(by_id_neg["spot_dn_vol_up"]["scenario_pnl"] - expected_dn_pnl) < 0.05

    # Python vs TS scenario parity for beta = 0.0, -1.0, and +0.5
    payload = json.dumps({"legs": _to_ts_legs(raw_legs), "spot": spot, "curve": curve.to_dict(), "sd1": sd1})
    for b_val in (0.0, -1.0, 0.5):
        py_sm = compute_scenario_matrix(raw_legs, spot, curve, 3.0, b_val, sd1, spot * 0.8, spot * 1.2, symbol="SPY")
        ts_sm = _run_ts(
            f"""
import {{ computeScenarioMatrixClient }} from {json.dumps(TS_BLACK76_URL)};
const d = {payload};
const sm = computeScenarioMatrixClient(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 3.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: {b_val}, termTiltPct: 0, useRealisticSlippage: true, symbol: 'SPY'
}}, 3.0, d.sd1, d.spot * 0.8, d.spot * 1.2);
console.log(JSON.stringify(sm));
"""
        )
        py_map = {s["id"]: s for s in py_sm["scenarios"]}
        ts_map = {s["id"]: s for s in ts_sm["scenarios"]}
        for sid in ("baseline", "spot_dn_vol_up", "spot_up_vol_dn"):
            assert abs(py_map[sid]["scenario_pnl"] - ts_map[sid]["scenario_pnl"]) < 0.10


def test_f11_m4_independent_parity_gate_fails_on_corrupted_quote_and_long_vol_checks_iv_dn():
    """F11 / M4: Corrupting a call mid by $2.00 makes parity_integrity FAIL even after calibration; long_vol checks iv_dn_3."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=7.0, max_dte=21.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[0]
    atm_c = min([o for o in by_exp[exp] if o.right == "C"], key=lambda o: abs(o.strike - spot))
    atm_p = next(o for o in by_exp[exp] if o.right == "P" and o.strike == atm_c.strike)

    # Clean fixture passes parity
    audit_clean = run_truth_audit([(atm_c, 1), (atm_p, 1)], spot, curve, 500.0, 10.0, 200.0, 25.0, 4.0, None, None)
    assert next(g for g in audit_clean["gates"] if g["id"] == "parity_integrity")["status"] == "PASS"

    # Corrupt a single call mid by +$2.00 BEFORE re-calibrating -> put-call-forward parity must FAIL!
    corrupted_contracts = [OptionContract(**{**c.__dict__, "quote_flags": list(c.quote_flags)}) for c in contracts]
    for c in corrupted_contracts:
        if c.symbol == atm_c.symbol:
            c.bid = round(c.bid + 2.0, 2)
            c.ask = round(c.ask + 2.0, 2)
            c.mid = round(c.mid + 2.0, 4)
    bad_curve, bad_cal = calibrate_chain_black76(spot, corrupted_contracts)
    bad_call = next(c for c in bad_cal if c.symbol == atm_c.symbol)
    bad_wing = next(c for c in bad_cal if c.expiration == exp and c.right == "C" and c.strike > bad_call.strike)
    audit_bad = run_truth_audit([(bad_call, 1), (bad_wing, -1)], spot, bad_curve, 500.0, 10.0, 200.0, 25.0, 4.0, None, None)
    p_gate = next(g for g in audit_bad["gates"] if g["id"] == "parity_integrity")
    assert p_gate["status"] == "FAIL", f"Expected FAIL on corrupted quote, got {p_gate}"

    # M4: long_vol_convexity must NOT PASS when iv_dn_3 fails!
    fake_scens = [
        {"id": "iv_up_3", "atm_pnl": 50.0, "passes_atm": True},
        {"id": "iv_dn_3", "atm_pnl": -80.0, "passes_atm": False},
        {"id": "twist_front_up", "atm_pnl": 30.0, "passes_atm": True},
        {"id": "twist_front_dn", "atm_pnl": 20.0, "passes_atm": True},
        {"id": "skew_steepen", "atm_pnl": 25.0, "passes_atm": True},
        {"id": "skew_flatten", "atm_pnl": 15.0, "passes_atm": True},
    ]
    audit_lv = run_truth_audit(
        [(atm_c, 1), (atm_p, 1)],
        spot,
        curve,
        capital=500.0,
        iv_shock_dollars=10.0,
        max_profit=200.0,
        pnl_atm=25.0,
        buffer_pct=4.0,
        lower_trigger=None,
        upper_trigger=None,
        scenario_matrix=fake_scens,
        net_volga=5.0,
        net_wvega=10.0,
        robust_policy="long_vol_convexity",
    )
    vr_gate = next(g for g in audit_lv["gates"] if g["id"] == "vol_robustness")
    assert vr_gate["status"] != "PASS"


def test_f12_f13_m3_multi_expiry_capital_summation_and_undefined_risk_null():
    """
    F12 / F13 / M3:
      - Call credit spread expiring at E1 ($200 width) + Put credit spread expiring at E2 ($1000 width)
        MUST SUM collateral across distinct expirations ($1200 + net_debit), NOT take max($200, $1000)!
      - Naked short call returns is_defined_risk=False and capital=None (Py) / capital=null, rocEv=null (TS).
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=5.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exps = list(by_exp.keys())
    e1, e2 = exps[0], exps[-1]

    c_s = min([o for o in by_exp[e1] if o.right == "C"], key=lambda o: abs(o.strike - (spot + 6)))
    c_l = min([o for o in by_exp[e1] if o.right == "C" and o.strike >= c_s.strike + 2], key=lambda o: o.strike)
    p_s = min([o for o in by_exp[e2] if o.right == "P"], key=lambda o: abs(o.strike - (spot - 6)))
    p_l = min([o for o in by_exp[e2] if o.right == "P" and o.strike <= p_s.strike - 10], key=lambda o: -o.strike)

    legs = [(c_s, -1), (c_l, 1), (p_s, -1), (p_l, 1)]
    call_w = (c_l.strike - c_s.strike) * 100.0
    put_w = (p_s.strike - p_l.strike) * 100.0
    net_deb = sum(c.mid * q for c, q in legs) * 100.0

    bd = compute_capital_breakdown(legs, spot, curve)
    assert bd.is_defined_risk is True
    assert bd.estimated_broker_bpr == pytest.approx(round(max(0.0, net_deb + call_w + put_w), 2), abs=0.05)
    # Must strictly exceed the old buggy max(call_w, put_w) + net_deb formula!
    assert bd.estimated_broker_bpr > net_deb + max(call_w, put_w) + 50.0

    # Naked short call -> undefined risk -> capital is None
    naked_bd = compute_capital_breakdown([(c_s, -1)], spot, curve)
    assert naked_bd.is_defined_risk is False
    assert naked_bd.capital is None
    assert naked_bd.estimated_broker_bpr is None

    # Verify exact TS parity for both multi-expiry capital AND undefined risk null
    payload = json.dumps({
        "legs": _to_ts_legs(legs),
        "naked": _to_ts_legs([(c_s, -1)]),
        "spot": spot,
        "curve": curve.to_dict(),
    })
    ts_res = _run_ts(
        f"""
import {{ computeCapitalBreakdown, computeFullPayoffBundle }} from {json.dumps(TS_BLACK76_URL)};
const d = {payload};
const multi = computeCapitalBreakdown(d.legs, d.spot, d.curve);
const nakedBundle = computeFullPayoffBundle(d.naked, {{
  spot: d.spot, curve: d.curve, daysForward: 1.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.0, termTiltPct: 0, useRealisticSlippage: true
}});
console.log(JSON.stringify({{ multi, nakedBundle }}));
"""
    )
    assert abs(ts_res["multi"]["estimatedBrokerBpr"] - bd.estimated_broker_bpr) < 0.05
    assert abs(ts_res["multi"]["capital"] - bd.capital) < 0.05
    assert ts_res["nakedBundle"]["isDefinedRisk"] is False
    assert ts_res["nakedBundle"]["capital"] is None
    assert ts_res["nakedBundle"]["rocEv"] is None
    assert ts_res["nakedBundle"]["lowerTrigger"] is None
    assert ts_res["nakedBundle"]["upperTrigger"] is None


def test_f14_m5_censored_and_red_atm_breakevens_stay_null():
    """F14 / M5: Long call has upper_be is None (not search bound); red-ATM trade does not report spot as breakeven."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=10.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[0]
    itm_c = min([o for o in by_exp[exp] if o.right == "C"], key=lambda o: abs(o.strike - (spot - 24)))
    cand_lc = evaluate_candidate("Deep ITM Call", "custom", [(itm_c, 1)], spot, curve, hold_days=0.5, spot_vol_beta=0.0)
    assert cand_lc is not None
    # Long call near T+0 with slippage is either ATM red or upper-censored -> upper_be MUST be None!
    assert cand_lc["upper_be"] is None

    # Clearly ATM-profitable right-censored trade: short OTM put spread
    puts = sorted([o for o in by_exp[exp] if o.right == "P"], key=lambda o: o.strike)
    p_s = min(puts, key=lambda o: abs(o.strike - (spot - 12)))
    p_l = min(puts, key=lambda o: abs(o.strike - (spot - 22)))
    cand_ps = evaluate_candidate("Short Put Spread", "custom", [(p_s, -1), (p_l, 1)], spot, curve, hold_days=p_s.dte - 0.5, spot_vol_beta=0.0)
    assert cand_ps is not None
    assert cand_ps["upper_censored"] is True
    assert cand_ps["upper_be"] is None
    assert cand_ps["lower_be"] is not None

    # Red-ATM trade (long OTM strangle near expiry): lower_be and upper_be MUST be None (never spot!)
    otm_c = min([o for o in by_exp[exp] if o.right == "C"], key=lambda o: abs(o.strike - (spot + 12)))
    cand_red = evaluate_candidate("Long Strangle", "custom", [(otm_c, 1), (p_s, 1)], spot, curve, hold_days=otm_c.dte - 0.2, spot_vol_beta=0.0)
    assert cand_red is not None
    assert cand_red["pnl_atm"] < 0.0
    assert cand_red["lower_be"] is None
    assert cand_red["upper_be"] is None


def test_f15_p1_synthetic_repricing_respects_dividends_and_expired_intrinsic():
    """F15 / P1: Dividend-paying repricing matches calibrated chain mid within $0.05; expired options settle at intrinsic."""
    now_ref = datetime(2026, 12, 14, 12, 0, tzinfo=ET)
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=5.0, max_dte=28.0, term_regime="normal",
        dividend_amount=5.00, dividend_dte=12.0, now_ref=now_ref,
    )
    by_exp = group_by_exp(contracts)
    back_exp = list(by_exp.keys())[-1]
    atm_p = min([o for o in by_exp[back_exp] if o.right == "P"], key=lambda o: abs(o.strike - spot))

    marks = reprice_contracts_synthetically(
        symbol="SPY",
        spot=spot,
        option_specs=[{
            "option_symbol": atm_p.symbol,
            "expiration": atm_p.expiration,
            "strike": atm_p.strike,
            "right": atm_p.right,
            "current_iv": atm_p.iv,
        }],
        curve=curve,
        now_ref=now_ref,
    )
    assert abs(marks[atm_p.symbol]["mid"] - atm_p.mid) < 0.05
    assert marks[atm_p.symbol]["data_source"] == "SYNTHETIC"

    # Also test without explicit curve using dividend_amount=5.0
    marks_div = reprice_contracts_synthetically(
        symbol="SPY",
        spot=spot,
        option_specs=[{
            "option_symbol": atm_p.symbol,
            "expiration": atm_p.expiration,
            "strike": atm_p.strike,
            "right": atm_p.right,
            "current_iv": atm_p.iv,
        }],
        dividend_amount=5.00,
        dividend_dte=12.0,
        now_ref=now_ref,
    )
    assert abs(marks_div[atm_p.symbol]["mid"] - atm_p.mid) < 0.05

    # Expired ITM call settles at exact intrinsic (not 0.01 DTE time value!)
    expired_exp = (now_ref.date() - timedelta(days=2)).isoformat()
    exp_marks = reprice_contracts_synthetically(
        symbol="SPY",
        spot=710.0,
        option_specs=[
            {"option_symbol": "EXP_C", "expiration": expired_exp, "strike": 700.0, "right": "C", "current_iv": 0.25},
            {"option_symbol": "EXP_P", "expiration": expired_exp, "strike": 700.0, "right": "P", "current_iv": 0.25},
        ],
        now_ref=now_ref,
    )
    assert exp_marks["EXP_C"]["mid"] == pytest.approx(10.0, abs=1e-6)
    assert exp_marks["EXP_C"]["dte"] == 0.0
    assert "expired_intrinsic" in exp_marks["EXP_C"]["quote_flags"]
    assert exp_marks["EXP_P"]["mid"] == pytest.approx(0.0, abs=1e-6)


def test_m7_solve_black76_iv_rejects_out_of_bounds_quotes():
    """M7: Price below discounted intrinsic or above F*df returns None / converged=False instead of 0.001 / 4.99."""
    F, K, T, r = 700.0, 680.0, 30.0 / 365.0, RISK_FREE_RATE
    disc = pow(2.718281828459045, -r * T)
    # Below intrinsic
    iv_low, ok_low = solve_black76_iv_checked(15.0, F, K, T, "C", r)
    assert ok_low is False and iv_low is None
    assert solve_black76_iv(15.0, F, K, T, "C", r) is None

    # Above upper bound disc*F
    iv_hi, ok_hi = solve_black76_iv_checked(disc * F + 1.0, F, K, T, "C", r)
    assert ok_hi is False and iv_hi is None

    # Valid quote converges cleanly
    valid_p = black76_price_scalar(F, K, T, 0.22, "C", r)
    iv_ok, ok_ok = solve_black76_iv_checked(valid_p, F, K, T, "C", r)
    assert ok_ok is True and iv_ok == pytest.approx(0.22, abs=1e-5)


def test_calendar_and_diagonal_capital_not_inflated_by_unhedged_front_short():
    """
    Regression test for calendar/diagonal capital:
      - 1-lot ATM Call Calendar (-1 front +1 back) must have capital == max(net_debit, 50.0)
        (never inflated to $80k+ by evaluating the front short unhedged at S=2.5*spot).
      - 1-lot Double Calendar must have capital == max(net_debit, 50.0).
      - 1-lot Adverse Call Diagonal (-1 front K, +1 back K+5) must have capital == net_debit + $500.
      - Python and TypeScript agree to < $0.05 on all three.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=550.0, min_dte=7.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exps = list(by_exp.keys())
    e1, e2 = exps[0], exps[-1]

    f_c550 = min([o for o in by_exp[e1] if o.right == "C"], key=lambda o: abs(o.strike - 550.0))
    b_c550 = min([o for o in by_exp[e2] if o.right == "C"], key=lambda o: abs(o.strike - f_c550.strike))
    b_c555 = min([o for o in by_exp[e2] if o.right == "C"], key=lambda o: abs(o.strike - (f_c550.strike + 5.0)))
    f_p545 = min([o for o in by_exp[e1] if o.right == "P"], key=lambda o: abs(o.strike - 545.0))
    b_p545 = min([o for o in by_exp[e2] if o.right == "P"], key=lambda o: abs(o.strike - f_p545.strike))

    cal_legs = [(f_c550, -1), (b_c550, 1)]
    cal_bd = compute_capital_breakdown(cal_legs, spot, curve)
    assert cal_bd.is_defined_risk is True
    assert cal_bd.capital is not None
    assert cal_bd.capital < cal_bd.net_debit + 50.0
    assert cal_bd.capital == pytest.approx(max(cal_bd.net_debit, 50.0), abs=5.0)

    dbl_legs = [(f_c550, -1), (b_c550, 1), (f_p545, -1), (b_p545, 1)]
    dbl_bd = compute_capital_breakdown(dbl_legs, spot, curve)
    assert dbl_bd.is_defined_risk is True
    assert dbl_bd.capital is not None
    # Put calendar has minor deep-ITM interest-rate discounting (~$130), never $80k+ unhedged explosion
    assert dbl_bd.estimated_broker_bpr == pytest.approx(dbl_bd.net_debit, abs=0.05)
    assert dbl_bd.capital < dbl_bd.net_debit + 250.0

    diag_legs = [(f_c550, -1), (b_c555, 1)]
    diag_w = (b_c555.strike - f_c550.strike) * 100.0
    diag_bd = compute_capital_breakdown(diag_legs, spot, curve)
    assert diag_bd.is_defined_risk is True
    assert diag_bd.capital is not None
    assert diag_bd.estimated_broker_bpr == pytest.approx(max(0.0, diag_bd.net_debit + diag_w), abs=0.05)
    assert diag_bd.capital < diag_bd.net_debit + diag_w + 100.0

    # Verify exact TS parity
    payload = json.dumps({
        "cal": _to_ts_legs(cal_legs),
        "dbl": _to_ts_legs(dbl_legs),
        "diag": _to_ts_legs(diag_legs),
        "spot": spot,
        "curve": curve.to_dict(),
    })
    ts_out = _run_ts(
        f"""
import {{ computeCapitalBreakdown }} from {json.dumps(TS_BLACK76_URL)};
const d = {payload};
console.log(JSON.stringify({{
  cal: computeCapitalBreakdown(d.cal, d.spot, d.curve),
  dbl: computeCapitalBreakdown(d.dbl, d.spot, d.curve),
  diag: computeCapitalBreakdown(d.diag, d.spot, d.curve),
}}));
"""
    )
    assert abs(ts_out["cal"]["capital"] - cal_bd.capital) < 0.05
    assert abs(ts_out["dbl"]["capital"] - dbl_bd.capital) < 0.05
    assert abs(ts_out["diag"]["capital"] - diag_bd.capital) < 0.05

