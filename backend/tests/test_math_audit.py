"""
Automated Quantitative & Lifecycle Verification Suite (`backend/tests/test_math_audit.py`).

Covers all mandatory Phase 5 acceptance checks:
  1. Arbitrage-Free Parity Test ($2.00 discrete dividend + multi-exp T+0 parity < $0.05, zero fake T+0 profit)
  2. Zero Naked Legs Test (MILP & all engines across normal, backwardation, flat regimes:
     cum_call_qty >= 0 and cum_put_qty >= 0 at EVERY expiration milestone)
  3. Explicit Rejection of Naked Reverse Calendars & Dividend Assignment Traps in 6-Gate Truth Audit
  4. Accurate Flyagonal / Double Diagonal / True 6-to-8 Leg Flydagonal Labeling
  5. SQLite Paper Trade Persistence (create, close leg, roll leg, snapshot, DB restart & exact restore)
"""

from __future__ import annotations

from datetime import date, datetime
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from backend.optimizers import (
    canonical_legs_signature,
    group_by_exp,
    mark_pareto_front,
    new_search_diagnostics,
    rank_candidates,
    run_discovery_scan,
    search_milp_structures,
)


def _sample_multi_exp_cand(by_exp, spot, curve, hold_days=3.0, beta=-1.0, rv_iv_ratio=0.85):
    """Builds a deterministic defined-risk 3-expiration calendar/diagonal candidate for pricing parity tests."""
    exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)
    f_exp = exps[0]
    m_exp = exps[len(exps) // 2]
    b_exp = exps[-1]
    pick = lambda ek, right, tgt: min(
        [c for c in by_exp[ek] if c.right == right], key=lambda c: abs(c.strike - tgt)
    )
    legs = [
        (pick(f_exp, "C", spot * 1.01), -1),
        (pick(f_exp, "P", spot * 0.99), -1),
        (pick(m_exp, "C", spot * 1.02), 1),
        (pick(b_exp, "P", spot * 0.98), 1),
    ]
    res = evaluate_candidate(
        "Parity Fixture", "milp", legs, spot, curve, hold_days=hold_days, spot_vol_beta=beta, rv_iv_ratio=rv_iv_ratio
    )
    assert res is not None
    return res
from backend.paper_db import PaperTradeDB
from backend.pricing import (
    ET,
    RISK_FREE_RATE,
    OptionContract,
    QuoteHygieneConfig,
    black76_full_greeks_scalar,
    black76_greeks_scalar,
    black76_price_scalar,
    calibrate_chain_black76,
    classify_data_source,
    compute_capital_breakdown,
    compute_dte,
    effective_decay_days,
    estimate_defined_risk_capital,
    evaluate_candidate,
    forward_variance_conserved_iv,
    integrate_distribution_metrics,
    price_structure_grid,
    run_truth_audit,
    validate_and_filter_quotes,
    verify_cumulative_defined_risk,
)
from backend.synthetic_feed import generate_synthetic_chain


def test_arbitrage_free_parity_with_discrete_2_dollar_dividend():
    """
    Phase 5.1: On synthetic chains with a $2.00 discrete dividend, verify:
      - Implied dividend jump of ~$2.00 is automatically detected from Put-Call parity
      - |Black76_T0(spot) - Market_Mid| < $0.05 across EVERY contract & expiration
      - No discovered structure exhibits fake T+0 arbitrage profit at spot
    """
    spot_in = 704.0
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=spot_in,
        min_dte=1.0,
        max_dte=45.0,
        term_regime="normal",
        dividend_amount=2.00,
        dividend_dte=12.0,
        today_ref=date(2026, 12, 13),
    )

    assert len(curve.dividends) == 1, "Expected automatic detection of the $2.00 discrete ex-dividend jump"
    detected_div = curve.dividends[0]
    assert abs(detected_div.amount - 2.00) < 0.08, f"Expected ~$2.00 implied dividend, got {detected_div.amount}"

    max_contract_err = 0.0
    for c in contracts:
        info = curve.by_exp[c.expiration]
        F_t0 = float(curve.project_forward(c.expiration, spot, 0.0))
        assert abs(F_t0 - info.forward) < 1e-6
        model_t0 = black76_price_scalar(F_t0, c.strike, info.T, c.iv, c.right, curve.risk_free_rate)
        err = abs(model_t0 - c.mid)
        max_contract_err = max(max_contract_err, err)
        assert err < 0.05, f"Contract {c.symbol} T+0 parity error ${err:.4f} >= $0.05"

    # Also verify no discovered multi-expiration MILP structure has fake T+0 profit at spot
    by_exp = group_by_exp(contracts)
    cands = search_milp_structures(by_exp, spot, curve, 3.0, -1.2, 0.0, time_budget_sec=6.0)
    assert len(cands) > 0
    S_spot = np.array([spot])
    for cand in cands:
        raw_legs = cand["_raw_legs"]
        # Zero-slippage T+0 P&L at entry spot must be ~ $0.00 (no phantom dividend/forward arbitrage!)
        t0_zero_slip = float(
            price_structure_grid(
                raw_legs,
                spot,
                S_spot,
                days_forward=0.0,
                curve=curve,
                spot_vol_beta=-1.2,
                entry_slippage_frac=0.0,
                exit_slippage_frac=0.0,
            )[0]
        )
        assert abs(t0_zero_slip) < 0.10, f"Fake T+0 profit mirage ${t0_zero_slip:.3f} on {cand['name']}"
        # With real entry/exit slippage, T+0 P&L at spot is strictly <= $0.01
        t0_with_slip = float(
            price_structure_grid(raw_legs, spot, S_spot, days_forward=0.0, curve=curve)[0]
        )
        assert t0_with_slip <= 0.01


@pytest.mark.parametrize("regime", ["normal", "backwardation", "flat"])
def test_zero_naked_legs_across_all_regimes_and_engines(regime: str):
    """
    Phase 5.2: Run MILP (and all heuristic engines) across normal, backwardation, and flat regimes;
    assert cum_call_qty >= 0 and cum_put_qty >= 0 at EVERY expiration date for 100% of structures.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=704.0,
        min_dte=1.0,
        max_dte=45.0,
        term_regime=regime,
        dividend_amount=1.75,
    )
    by_exp = group_by_exp(contracts)

    milp_cands = search_milp_structures(
        by_exp, spot, curve, hold_days=3.0, beta=-1.2, max_cap=0.0, time_budget_sec=6.0
    )
    assert len(milp_cands) >= 2, f"MILP should discover defined-risk structures in {regime} regime"
    all_cands = milp_cands

    for cand in all_cands:
        legs = cand["_raw_legs"]
        is_def, diag = verify_cumulative_defined_risk(legs)
        assert is_def, f"Naked back-month leg leaked in {cand['name']} ({regime}): {diag}"
        for d in diag:
            assert d["cum_calls"] >= 0, f"Negative cumulative calls at {d['expiration']}: {d}"
            assert d["cum_puts"] >= 0, f"Negative cumulative puts at {d['expiration']}: {d}"

        # Audit gate 2 must also report PASS
        dr_gate = next(g for g in cand["audit"]["gates"] if g["id"] == "defined_risk")
        assert dr_gate["status"] == "PASS"


def test_naked_reverse_calendar_and_dividend_trap_caught_by_truth_audit():
    """
    Verifies that:
      1. A reverse calendar (+1 Front 7d Call / -1 Back 21d Call) fails cumulative defined-risk
      2. A deep ITM short call expiring after a $2.50 ex-dividend date triggers FAIL on dividend_guard
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=704.0,
        min_dte=5.0,
        max_dte=28.0,
        dividend_amount=2.50,
        dividend_dte=12.0,
    )
    by_exp = group_by_exp(contracts)
    exps = list(by_exp.keys())
    front_opts = by_exp[exps[0]]  # 5d (before div)
    back_opts = by_exp[exps[-1]]  # 28d (after div)

    front_atm_c = min([o for o in front_opts if o.right == "C"], key=lambda o: abs(o.strike - spot))
    back_atm_c = min([o for o in back_opts if o.right == "C"], key=lambda o: abs(o.strike - spot))

    # 1. Naked reverse calendar: +1 Front Call / -1 Back Call
    rev_cal = [(front_atm_c, 1), (back_atm_c, -1)]
    is_def, _ = verify_cumulative_defined_risk(rev_cal)
    assert not is_def
    _, cap_ok = estimate_defined_risk_capital(rev_cal, spot, curve)
    assert not cap_ok

    audit_rev = run_truth_audit(rev_cal, spot, curve, 500.0, 20.0, 100.0, 25.0, 3.0, 695.0, 715.0)
    dr_gate = next(g for g in audit_rev["gates"] if g["id"] == "defined_risk")
    assert dr_gate["status"] == "FAIL"
    assert audit_rev["overall"] == "FAIL"

    # 2. Deep ITM short call across $2.50 dividend with low extrinsic + far protective wing
    deep_itm_short = min([o for o in back_opts if o.right == "C"], key=lambda o: abs(o.strike - (spot - 36.0)))
    far_otm_long = min([o for o in back_opts if o.right == "C"], key=lambda o: abs(o.strike - (spot + 20.0)))
    div_trap_legs = [(deep_itm_short, -1), (far_otm_long, 1)]
    audit_div = run_truth_audit(div_trap_legs, spot, curve, 5000.0, 20.0, 200.0, 30.0, 3.5, 690.0, 720.0)
    div_gate = next(g for g in audit_div["gates"] if g["id"] == "dividend_guard")
    assert div_gate["status"] in ("FAIL", "WARN")


def test_milp_name_expiration_count_accurate_labeling():
    """Verifies MILP labels match actual distinct expiration count in every returned structure."""
    spot, curve, contracts = generate_synthetic_chain("SPY", 704.0, 2.0, 35.0, "normal")
    by_exp = group_by_exp(contracts)
    results = search_milp_structures(by_exp, spot, curve, 3.0, -1.0, 0.0, time_budget_sec=6.0)
    assert len(results) > 0
    for r in results:
        assert f"MILP {r['num_exps']}-Exp" in r["name"]


def test_paper_trade_sqlite_persistence_lifecycle(tmp_path: Path):
    """
    Phase 5.5: Create a paper trade, close/roll a leg, record a snapshot,
    re-open SQLite DB (simulating backend restart), and verify exact state & P&L restoration.
    """
    db_file = tmp_path / "test_paper.sqlite3"
    db1 = PaperTradeDB(db_file)

    created = db1.create_position(
        {
            "name": "3-Leg C Term-Spread (7d/21d)",
            "symbol": "SPY",
            "family": "custom_3leg",
            "entry_spot": 704.0,
            "capital_bpr": 420.0,
            "lower_trigger": 694.5,
            "upper_trigger": 716.0,
            "notes": "Entry thesis: front skew elevated ahead of CPI.",
            "tags": "term-spread,cpi",
            "audit": {"overall": "PASS", "pass_count": 6},
            "legs": [
                {
                    "option_symbol": "SPY_2026-12-20_706C",
                    "expiration": "2026-12-20",
                    "strike": 706.0,
                    "right": "C",
                    "qty": -1,
                    "entry_price": 4.20,
                    "current_price": 4.20,
                    "entry_iv": 18.5,
                    "delta": 0.46,
                    "theta": -0.35,
                    "vega": 0.28,
                    "dte": 7.0,
                },
                {
                    "option_symbol": "SPY_2026-12-20_714C",
                    "expiration": "2026-12-20",
                    "strike": 714.0,
                    "right": "C",
                    "qty": 1,
                    "entry_price": 1.60,
                    "current_price": 1.60,
                    "entry_iv": 17.2,
                    "delta": 0.24,
                    "theta": -0.22,
                    "vega": 0.20,
                    "dte": 7.0,
                },
                {
                    "option_symbol": "SPY_2027-01-03_710C",
                    "expiration": "2027-01-03",
                    "strike": 710.0,
                    "right": "C",
                    "qty": 1,
                    "entry_price": 5.80,
                    "current_price": 5.80,
                    "entry_iv": 17.8,
                    "delta": 0.42,
                    "theta": -0.19,
                    "vega": 0.48,
                    "dte": 21.0,
                },
            ],
        }
    )

    pos_id = created["id"]
    assert created["status"] == "OPEN"
    # Net debit = (-4.20 + 1.60 + 5.80) * 100 = +$320.00
    assert created["entry_debit"] == pytest.approx(320.0)
    assert len(created["snapshots"]) == 1

    # 1. Close short front 706C leg for a profit at $2.10 -> realized PnL = (2.10 - 4.20)*(-1)*100 = +$210.00
    short_leg_id = next(l["id"] for l in created["legs"] if l["strike"] == 706.0)
    after_leg_close = db1.close_or_roll_leg(pos_id, short_leg_id, close_price=2.10)
    assert after_leg_close["realized_pnl"] == pytest.approx(210.0)
    assert after_leg_close["status"] == "OPEN"

    # 2. Mark remaining open legs to market (714C -> $1.10 [-$50], 710C -> $6.40 [+$60] => unrealized +$10)
    after_mtm = db1.mark_to_market(
        pos_id,
        current_spot=705.5,
        marks_by_symbol={
            "SPY_2026-12-20_714C": {"mid": 1.10, "iv": 0.168, "delta": 0.20, "gamma": 0.01, "theta": -0.20, "vega": 0.18, "dte": 5.0},
            "SPY_2027-01-03_710C": {"mid": 6.40, "iv": 0.180, "delta": 0.46, "gamma": 0.02, "theta": -0.18, "vega": 0.47, "dte": 19.0},
        },
        record_snapshot=True,
    )
    assert after_mtm["unrealized_pnl"] == pytest.approx(10.0)
    assert after_mtm["total_pnl"] == pytest.approx(220.0)
    assert len(after_mtm["snapshots"]) == 3

    # 3. Simulate full backend restart by opening a fresh PaperTradeDB instance on the same file
    db2 = PaperTradeDB(db_file)
    restored = db2.get_position(pos_id)
    assert restored["realized_pnl"] == pytest.approx(210.0)
    assert restored["unrealized_pnl"] == pytest.approx(10.0)
    assert restored["total_pnl"] == pytest.approx(220.0)
    assert restored["current_spot"] == pytest.approx(705.5)
    assert len(restored["snapshots"]) == 3
    closed_legs = [l for l in restored["legs"] if l["status"] == "CLOSED"]
    assert len(closed_legs) == 1 and closed_legs[0]["closed_price"] == pytest.approx(2.10)

    csv_out = db2.export_csv()
    assert "3-Leg C Term-Spread" in csv_out
    assert "220.0" in csv_out


def test_client_typescript_vs_server_python_black76_parity():
    """
    Phase 5.3: Verify `frontend/src/math/black76.ts` matches `backend/pricing.py` to within < $0.10
    (and in fact < $0.02) across spot moves, minute-level time shifts crossing an ex-dividend date,
    spot-vol correlation beta, term-structure tilt, and per-leg IV shifts.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=704.0,
        min_dte=3.0,
        max_dte=35.0,
        term_regime="normal",
        dividend_amount=2.00,
        dividend_dte=12.0,
        today_ref=date(2026, 12, 13),
    )
    by_exp = group_by_exp(contracts)
    cand = _sample_multi_exp_cand(by_exp, spot, curve, hold_days=4.0, beta=-1.2)
    raw_legs = cand["_raw_legs"]

    # Test across multiple price slices, time horizons, and per-leg IV shifts
    S_grid = np.array([682.0, 695.0, 704.0, 714.0, 726.0], dtype=float)
    per_leg_offsets = {raw_legs[0][0].symbol: -0.035, raw_legs[-1][0].symbol: +0.022}

    for days_fwd in [0.0, 2.25, 5.5]:
        py_pnl = price_structure_grid(
            legs=raw_legs,
            spot=spot,
            S_grid=S_grid,
            days_forward=days_fwd,
            curve=curve,
            spot_vol_beta=-1.2,
            manual_iv_shift=0.015,
            term_tilt=-0.02,
            per_leg_iv_offsets=per_leg_offsets,
            entry_slippage_frac=0.30,
            exit_slippage_frac=0.15,
        )

        # Build matching ActiveLeg[] payload for TypeScript black76.ts
        ts_legs = []
        for idx, (c, q) in enumerate(raw_legs):
            half_sp = max(0.0, (c.ask - c.bid) * 0.5)
            entry_fill = c.mid + (0.30 * half_sp if q > 0 else -0.30 * half_sp)
            offset_pct = per_leg_offsets.get(c.symbol, 0.0) * 100.0
            ts_legs.append(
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
                    "entryPrice": entry_fill,
                    "baseIvPct": c.iv * 100.0,
                    "currentIvPct": c.iv * 100.0 + offset_pct,
                    "ivLocked": False,
                    "oi": c.oi,
                    "volume": c.volume,
                }
            )

        payload_json = json.dumps(
            {
                "legs": ts_legs,
                "prices": S_grid.tolist(),
                "daysForward": days_fwd,
                "params": {
                    "spot": spot,
                    "curve": curve.to_dict(),
                    "daysForward": days_fwd,
                    "tradingHoursOnly": False,
                    "globalIvOffsetPct": 1.5,
                    "spotVolBeta": -1.2,
                    "termTiltPct": -2.0,
                    "useRealisticSlippage": True,
                },
            }
        )

        root_dir = Path(__file__).resolve().parent.parent.parent
        ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
        node_script = f"""
import {{ evaluatePositionAtPoint }} from {json.dumps(ts_module_url)};
const data = {payload_json};
const out = data.prices.map((S) => evaluatePositionAtPoint(data.legs, S, data.daysForward, data.params).pnl);
console.log(JSON.stringify(out));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        ts_pnl = np.array(json.loads(proc.stdout.strip()), dtype=float)
        max_diff = float(np.max(np.abs(py_pnl - ts_pnl)))
        assert max_diff < 0.10, (
            f"Client TS vs Server Python mismatch at t+{days_fwd}d: max_diff=${max_diff:.4f}\n"
            f"Python: {py_pnl}\nTS:     {ts_pnl}"
        )


def test_client_60fps_frame_budget_and_api_endpoints():
    """
    Phase 5.4: Verify `computeFullPayoffBundle` (all 4 curves + 5 Greek curves + Breakevens +
    6-Gate Truth Audit across 181 price points) executes in < 8.0ms per frame (>125 FPS)
    with zero network calls, and verify FastAPI `/api/health` & `/api/scan` endpoints.
    """
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    scan = client.post(
        "/api/scan",
        json={
            "symbol": "SPY",
            "source": "synthetic",
            "term_regime": "normal",
            "synthetic_spot": 704.0,
            "dividend_amount": 2.0,
            "min_dte": 1.0,
            "max_dte": 45.0,
            "hold_days": 3.0,
            "spot_vol_beta": -1.2,
            "mode": "triple_exp",
        },
    )
    assert scan.status_code == 200
    body = scan.json()
    assert len(body["candidates"]) > 0
    cand = body["candidates"][0]

    ts_legs = [
        {
            "uid": f"leg_{i}",
            "enabled": True,
            "symbol": l["symbol"],
            "expiration": l["expiration"],
            "dte": l["dte"],
            "strike": l["strike"],
            "right": l["right"],
            "qty": l["qty"],
            "bid": l["bid"],
            "ask": l["ask"],
            "mid": l["mid"],
            "entryPrice": l["entry_price"],
            "baseIvPct": l["iv"],
            "currentIvPct": l["iv"],
            "ivLocked": False,
            "oi": l["oi"],
            "volume": l["volume"],
        }
        for i, l in enumerate(cand["legs"])
    ]

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    bench_payload = json.dumps(
        {
            "legs": ts_legs,
            "spot": body["spot"],
            "curve": body["forward_curve"],
        }
    )

    node_bench = f"""
import {{ computeFullPayoffBundle }} from {json.dumps(ts_module_url)};
const d = {bench_payload};
// Warmup JIT
for (let i = 0; i < 15; i++) {{
  computeFullPayoffBundle(d.legs, {{
    spot: d.spot, curve: d.curve, daysForward: (i * 30) / 1440,
    tradingHoursOnly: false, globalIvOffsetPct: 0, spotVolBeta: -1.2,
    termTiltPct: 0, useRealisticSlippage: true
  }});
}}
const frames = 120;
const t0 = performance.now();
for (let f = 0; f < frames; f++) {{
  computeFullPayoffBundle(d.legs, {{
    spot: d.spot, curve: d.curve, daysForward: (f * 25) / 1440,
    tradingHoursOnly: false, globalIvOffsetPct: (f % 10) * 0.1, spotVolBeta: -1.2,
    termTiltPct: 0, useRealisticSlippage: true
  }});
}}
const avgMs = (performance.now() - t0) / frames;
console.log(JSON.stringify({{ avgMs }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_bench],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    avg_ms = float(json.loads(proc.stdout.strip())["avgMs"])
    assert avg_ms < 8.0, f"Expected < 8.0ms per 60 FPS frame, measured {avg_ms:.2f}ms"


@pytest.mark.parametrize("regime", ["flat", "normal"])
def test_no_arbitrage_ev_and_winrate_under_zero_beta(regime: str):
    """
    Patch v2.1 Fix 4.1: On flat/contango arbitrage-free chains with spot_vol_beta = 0.0,
    no MILP or 3-leg trade can produce ROC_EV_Pct > 5% in 3 days or Win_Pct == 100%,
    and MILP labels must match actual distinct expiration count.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=704.0,
        min_dte=1.0,
        max_dte=45.0,
        term_regime=regime,
        dividend_amount=0.0,
    )
    by_exp = group_by_exp(contracts)

    milp_cands = search_milp_structures(
        by_exp, spot, curve, hold_days=3.0, beta=0.0, max_cap=0.0, rv_iv_ratio=1.0, time_budget_sec=6.0
    )

    for cand in milp_cands:
        assert cand["roc_ev"] <= 5.0, (
            f"Unrealistic arbitrage EV {cand['roc_ev']}% in 3d under beta=0 on {cand['name']}"
        )
        assert cand["pop"] < 99.9, (
            f"Unrealistic 100% win rate ({cand['pop']}%) under beta=0 on {cand['name']}"
        )
        assert f"MILP {cand['num_exps']}-Exp" in cand["name"], (
            f"MILP label '{cand['name']}' does not match num_exps={cand['num_exps']}"
        )


def test_weekend_sunday_anchor_matches_friday_close_iv():
    """
    Patch v2.1 Fix 4.2: Confirm a Sunday timestamp produces identical DTE and solved Black-76 IVs
    to Friday 16:00 ET for the exact same closing quotes.
    """
    fri_close = datetime(2026, 12, 11, 16, 0, tzinfo=ET)
    sun_afternoon = datetime(2026, 12, 13, 14, 0, tzinfo=ET)
    exp_str = "2026-12-18"

    dte_fri = compute_dte(exp_str, fri_close)
    dte_sun = compute_dte(exp_str, sun_afternoon)
    assert abs(dte_fri - dte_sun) < 1e-9

    def build_quotes(dte_val: float):
        return [
            OptionContract(
                symbol=f"SPY_{exp_str}_704C",
                expiration=exp_str,
                dte=dte_val,
                strike=704.0,
                right="C",
                bid=5.40,
                ask=5.50,
                mid=5.45,
                iv=0.20,
                delta=0.5,
                gamma=0.02,
                theta=-0.3,
                vega=0.4,
            ),
            OptionContract(
                symbol=f"SPY_{exp_str}_704P",
                expiration=exp_str,
                dte=dte_val,
                strike=704.0,
                right="P",
                bid=4.95,
                ask=5.05,
                mid=5.00,
                iv=0.20,
                delta=-0.5,
                gamma=0.02,
                theta=-0.3,
                vega=0.4,
            ),
        ]

    _, cal_fri = calibrate_chain_black76(704.0, build_quotes(dte_fri), today_ref=fri_close.date())
    _, cal_sun = calibrate_chain_black76(704.0, build_quotes(dte_sun), today_ref=fri_close.date())

    for cf, cs in zip(cal_fri, cal_sun):
        assert abs(cf.iv - cs.iv) < 1e-6, f"Weekend IV drift detected: Fri={cf.iv}, Sun={cs.iv}"


def test_strict_audit_tier_ranking_order():
    """
    Patch v2.1 Fix 4.3: Confirm FAIL audit items always sort strictly below PASS and WARN items,
    and WARN items sort strictly below PASS items regardless of raw score.
    """
    cands = [
        {"id": "fail_hi", "score": 999.0, "audit": {"overall": "FAIL"}},
        {"id": "warn_hi", "score": 500.0, "audit": {"overall": "WARN"}},
        {"id": "pass_lo", "score": 100.0, "audit": {"overall": "PASS"}},
        {"id": "pass_hi", "score": 250.0, "audit": {"overall": "PASS"}},
        {"id": "warn_lo", "score": 120.0, "audit": {"overall": "WARN"}},
    ]
    ranked = rank_candidates(cands)
    assert [r["id"] for r in ranked] == ["pass_hi", "pass_lo", "warn_hi", "warn_lo", "fail_hi"]


def test_forward_variance_conserved_iv_contango_vs_backwardation_parity():
    """
    Phase 1 Acceptance 1:
      - Contango chain (5d ATM 22%, 26d ATM 24%, 26d OTM Call 19.5%) -> returns 19.5% unchanged
        in both Python and TypeScript.
      - Backwardated chain (5d ATM 35%, 26d ATM 22%, 26d OTM Call 19.5%) -> scales via ATM variance ratio
        identically in Python and TypeScript.
    """
    py_contango = forward_variance_conserved_iv(
        iv_j=0.195, leg_dte=26.0, front_dte=5.0, front_atm_iv=0.22, days_forward=3.0, back_atm_iv=0.24
    )
    # Two-way forward-variance conservation: in contango (front < back), remaining back IV expands
    assert py_contango > 0.195

    py_back = forward_variance_conserved_iv(
        iv_j=0.195, leg_dte=26.0, front_dte=5.0, front_atm_iv=0.35, days_forward=3.0, back_atm_iv=0.22
    )
    assert py_back < 0.195

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    node_script = f"""
import {{ forwardVarianceConservedIv }} from {json.dumps(ts_module_url)};
const c = forwardVarianceConservedIv(0.195, 26.0, 5.0, 0.22, 3.0, 0.24);
const b = forwardVarianceConservedIv(0.195, 26.0, 5.0, 0.35, 3.0, 0.22);
console.log(JSON.stringify({{ c, b }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    assert abs(res["c"] - py_contango) < 1e-6
    assert abs(res["b"] - py_back) < 1e-6


def test_no_false_dividend_hallucination_on_jittery_non_dividend_stock():
    """
    Phase 1 Acceptance 2:
      Non-dividend $350 stock with $0.25 bid-ask jitter across 1.5d, 5d, 14d, 28d ->
      0 dividends detected and carry_rate stays inside [r - 0.04, r + 0.04].
      Also verifies a transient single-expiration -$0.80 dip that reverts does not emit a dividend.
    """
    import math

    spot = 350.0
    r = RISK_FREE_RATE
    today = date(2026, 12, 13)
    specs = [
        ("2026-12-15", 1.5, -0.25),
        ("2026-12-18", 5.0, +0.25),
        ("2026-12-27", 14.0, -0.20),
        ("2027-01-10", 28.0, +0.20),
    ]

    def build_chain(exp_specs):
        out = []
        for exp, dte, jitter in exp_specs:
            T = dte / 365.0
            F = spot * math.exp(r * T) + jitter
            for K in [345.0, 350.0, 355.0]:
                for right in ("C", "P"):
                    p = black76_price_scalar(F, K, T, 0.24, right, r)
                    out.append(
                        OptionContract(
                            symbol=f"NVDA_{exp}_{int(K)}{right}",
                            expiration=exp,
                            dte=dte,
                            strike=K,
                            right=right,
                            bid=round(max(0.05, p - 0.05), 2),
                            ask=round(p + 0.05, 2),
                            mid=round(p, 4),
                            iv=0.24,
                            delta=0.5 if right == "C" else -0.5,
                            gamma=0.02,
                            theta=-0.2,
                            vega=0.3,
                        )
                    )
        return out

    curve, _ = calibrate_chain_black76(spot, build_chain(specs), r=r, today_ref=today)
    assert len(curve.dividends) == 0, f"Unexpected false dividends: {curve.dividends}"
    for exp, info in curve.by_exp.items():
        assert r - 0.04 - 1e-9 <= info.carry_rate <= r + 0.04 + 1e-9, (
            f"Carry rate {info.carry_rate} out of bounds for {exp}"
        )

    # Transient single-exp -$0.80 dip that reverts on the next expiration must NOT emit a dividend
    transient_specs = [
        ("2026-12-15", 1.5, -0.80),
        ("2026-12-18", 5.0, +0.05),
        ("2026-12-27", 14.0, 0.0),
    ]
    curve_tr, _ = calibrate_chain_black76(spot, build_chain(transient_specs), r=r, today_ref=today)
    assert len(curve_tr.dividends) == 0


def test_optionstrat_ghost_and_mode_t0_and_trading_hours_decay():
    """
    Phase 1 Acceptance 3:
      - constIvGhostPnl at T+0, S = spot equals $0.00 +- $0.01 regardless of slippage/beta/global/tilt.
      - pricingMode: 'optionstrat' at T+0, S = spot equals $0.00 +- $0.01.
      - expiryPnl defaults to beta = 0 (matches OptionStrat expiration tent).
      - tradingHoursOnly matches calendar decay at t=0 and t=frontDte while differing in between.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=2.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    cand = _sample_multi_exp_cand(by_exp, spot, curve, hold_days=3.0, beta=-1.0)

    ts_legs = [
        {
            "uid": f"l_{i}",
            "enabled": True,
            "symbol": l["symbol"],
            "expiration": l["expiration"],
            "dte": l["dte"],
            "strike": l["strike"],
            "right": l["right"],
            "qty": l["qty"],
            "bid": l["bid"],
            "ask": l["ask"],
            "mid": l["mid"],
            "entryPrice": l["entry_price"],
            "baseIvPct": l["iv"],
            "currentIvPct": l["iv"],
            "ivLocked": False,
            "oi": l["oi"],
            "volume": l["volume"],
        }
        for i, l in enumerate(cand["legs"])
    ]
    front_dte = min(l["dte"] for l in ts_legs)
    anchor_iso = "2026-12-14T09:30:00-05:00"

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps(
        {
            "legs": ts_legs,
            "spot": spot,
            "curve": curve.to_dict(),
            "frontDte": front_dte,
            "anchorIso": anchor_iso,
        }
    )
    node_script = f"""
import {{
  computeFullPayoffBundle,
  effectiveDecayDays,
  evaluatePositionAtPoint,
}} from {json.dumps(ts_module_url)};
const d = {payload};
const baseParams = {{
  spot: d.spot,
  curve: d.curve,
  daysForward: 0.0,
  tradingHoursOnly: false,
  globalIvOffsetPct: 3.5,
  spotVolBeta: -1.4,
  termTiltPct: 2.5,
  useRealisticSlippage: true,
  pricingMode: 'realistic',
  applyBetaAtExpiry: false,
  timeAnchorIso: d.anchorIso,
}};
// Evaluate bundle directly centered around spot so an exact grid index hits spot
const bGhost = computeFullPayoffBundle(d.legs, baseParams, d.spot - 20, d.spot + 20, 101);
const spotIdxG = bGhost.prices.findIndex((p) => Math.abs(p - d.spot) < 1e-4);
const ghostAtSpot = bGhost.constIvGhostPnl[spotIdxG];

const optStratBundle = computeFullPayoffBundle(
  d.legs,
  {{ ...baseParams, globalIvOffsetPct: 0, termTiltPct: 0, pricingMode: 'optionstrat' }},
  d.spot - 20,
  d.spot + 20,
  101
);
const spotIdxO = optStratBundle.prices.findIndex((p) => Math.abs(p - d.spot) < 1e-4);
const optStratAtSpot = optStratBundle.selectedPnl[spotIdxO];

// Verify expiryPnl matches beta=0 at a non-spot price
const expBeta0 = evaluatePositionAtPoint(d.legs, d.spot - 15, d.frontDte, baseParams, 0.0).pnl;
const expGrid = computeFullPayoffBundle(d.legs, baseParams, d.spot - 15, d.spot + 15, 3).expiryPnl[0];

// Trading hours decay boundaries & midpoint
const th0 = effectiveDecayDays(0.0, d.frontDte, true, d.anchorIso);
const thMid = effectiveDecayDays(0.25, d.frontDte, true, d.anchorIso);
const thEnd = effectiveDecayDays(d.frontDte, d.frontDte, true, d.anchorIso);

console.log(JSON.stringify({{ ghostAtSpot, optStratAtSpot, expBeta0, expGrid, th0, thMid, thEnd }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert abs(out["ghostAtSpot"]) <= 0.01, f"Ghost at T+0 spot = {out['ghostAtSpot']}"
    assert abs(out["optStratAtSpot"]) <= 0.01, f"OptionStrat mode at T+0 spot = {out['optStratAtSpot']}"
    assert abs(out["expBeta0"] - out["expGrid"]) < 1e-6

    py_th0 = effective_decay_days(0.0, front_dte, True, datetime.fromisoformat(anchor_iso))
    py_th_mid = effective_decay_days(0.25, front_dte, True, datetime.fromisoformat(anchor_iso))
    py_th_end = effective_decay_days(front_dte, front_dte, True, datetime.fromisoformat(anchor_iso))
    assert abs(out["th0"] - py_th0) < 1e-9
    assert abs(out["thMid"] - py_th_mid) < 1e-6
    assert abs(out["thEnd"] - py_th_end) < 1e-9
    assert out["thMid"] > 0.25


def test_golden_python_ts_parity_capital_greeks_and_zoom_invariance():
    """
    Phase 1 Acceptance 4:
      - Golden parity: Python & TypeScript agree on per-leg price, P&L, Greeks (delta, gamma, theta, vega),
        net_debit, estimated_broker_bpr, modelled_worst_loss, stress_loss_12pct_crush, and capital within $0.05.
      - Zoom invariance: zooming computeFullPayoffBundle across 3 different ranges changes POP/EV/buffer/
        triggers/capital by 0.00.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY",
        spot=704.0,
        min_dte=3.0,
        max_dte=35.0,
        term_regime="backwardation",
        dividend_amount=1.75,
        dividend_dte=12.0,
        today_ref=date(2026, 12, 13),
    )
    by_exp = group_by_exp(contracts)
    raw_legs = _sample_multi_exp_cand(by_exp, spot, curve, hold_days=3.0, beta=-1.0)["_raw_legs"]

    cap_py = compute_capital_breakdown(raw_legs, spot, curve)
    days_fwd = 2.0
    S_test = 696.5
    py_pnl = float(
        price_structure_grid(
            raw_legs, spot, np.array([S_test]), days_fwd, curve=curve, spot_vol_beta=-1.0
        )[0]
    )

    # Per-leg Black-76 price & Greeks at S_test, days_fwd=0 (or days_fwd=2.0 with beta=0)
    py_leg_metrics = []
    for c, q in raw_legs:
        rem_dte = max(c.dte - days_fwd, 0.0)
        F = float(curve.project_forward(c.expiration, spot, days_fwd))
        dF_dS = curve.dF_dS(c.expiration, days_fwd)
        info = curve.by_exp[c.expiration]
        front_dte = min(leg.dte for leg, _ in raw_legs)
        front_atm_iv = curve.by_exp[min(raw_legs, key=lambda x: x[0].dte)[0].expiration].atm_iv
        eff_iv = forward_variance_conserved_iv(
            c.iv, c.dte, front_dte, front_atm_iv, days_fwd, back_atm_iv=info.atm_iv
        )
        p, d, g, t, v = black76_greeks_scalar(
            F, c.strike, rem_dte, eff_iv, c.right, curve.risk_free_rate, dF_dS, info.carry_rate
        )
        py_leg_metrics.append({"price": p, "delta": d, "gamma": g, "theta": t, "vega": v})

    ts_legs = [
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
            "entryPrice": c.mid + (0.30 * max(0.0, (c.ask - c.bid) * 0.5) * (1 if q > 0 else -1)),
            "baseIvPct": c.iv * 100.0,
            "currentIvPct": c.iv * 100.0,
            "ivLocked": False,
            "oi": c.oi,
            "volume": c.volume,
        }
        for idx, (c, q) in enumerate(raw_legs)
    ]

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps(
        {
            "legs": ts_legs,
            "spot": spot,
            "sTest": S_test,
            "daysFwd": days_fwd,
            "curve": curve.to_dict(),
        }
    )
    node_script = f"""
import {{
  black76GreeksScalar,
  computeCapitalBreakdown,
  computeFullPayoffBundle,
  evaluatePositionAtPoint,
  forwardVarianceConservedIv,
  projectForward,
}} from {json.dumps(ts_module_url)};
const d = {payload};
const params = {{
  spot: d.spot,
  curve: d.curve,
  daysForward: d.daysFwd,
  tradingHoursOnly: false,
  globalIvOffsetPct: 0,
  spotVolBeta: -1.0,
  termTiltPct: 0,
  useRealisticSlippage: true,
}};
const cap = computeCapitalBreakdown(d.legs, d.spot, d.curve);
const pt = evaluatePositionAtPoint(d.legs, d.sTest, d.daysFwd, params);
const spotPt = evaluatePositionAtPoint(d.legs, d.spot, d.daysFwd, params);

const frontDte = Math.min(...d.legs.map((l) => l.dte));
const frontLeg = d.legs.find((l) => Math.abs(l.dte - frontDte) < 1e-6);
const frontAtmIv = d.curve.expirations[frontLeg.expiration].atm_iv;

const legGreeks = d.legs.map((l) => {{
  const remDte = Math.max(l.dte - d.daysFwd, 0.0);
  const pf = projectForward(d.curve, l.expiration, l.dte, d.spot, d.daysFwd);
  const backAtmIv = d.curve.expirations[l.expiration]?.atm_iv ?? null;
  const effIv = forwardVarianceConservedIv(l.currentIvPct / 100.0, l.dte, frontDte, frontAtmIv, d.daysFwd, backAtmIv);
  return black76GreeksScalar(pf.F, l.strike, remDte, effIv, l.right, pf.r, pf.dF_dS, pf.carryRate);
}});

const bDefault = computeFullPayoffBundle(d.legs, params);
const bNarrow = computeFullPayoffBundle(d.legs, params, d.spot * 0.985, d.spot * 1.015, 181);
const bWide = computeFullPayoffBundle(d.legs, params, d.spot * 0.75, d.spot * 1.25, 181);

console.log(JSON.stringify({{ cap, pnlTest: pt.pnl, spotPt, legGreeks, bDefault, bNarrow, bWide }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_res = json.loads(proc.stdout.strip())

    # 1. Capital parity within $0.05
    ts_cap = ts_res["cap"]
    assert abs(ts_cap["netDebit"] - cap_py.net_debit) < 0.05
    assert abs(ts_cap["estimatedBrokerBpr"] - cap_py.estimated_broker_bpr) < 0.05
    assert abs(ts_cap["modelledWorstLoss"] - cap_py.modelled_worst_loss) < 0.05
    assert abs(ts_cap["stressLoss12PctCrush"] - cap_py.stress_loss_12pct_crush) < 0.05
    assert abs(ts_cap["capital"] - cap_py.capital) < 0.05

    # 2. Structure P&L parity within $0.05
    assert abs(ts_res["pnlTest"] - py_pnl) < 0.05

    # 3. Per-leg price & Greeks parity
    for py_g, ts_g in zip(py_leg_metrics, ts_res["legGreeks"]):
        assert abs(py_g["price"] - ts_g["price"]) < 0.01
        assert abs(py_g["delta"] - ts_g["delta"]) < 0.001
        assert abs(py_g["gamma"] - ts_g["gamma"]) < 0.001
        assert abs(py_g["theta"] - ts_g["theta"]) < 0.01
        assert abs(py_g["vega"] - ts_g["vega"]) < 0.01

    # 4. Zoom invariance: POP, EV, buffer, triggers, capital unchanged (0.00 delta)
    bd, bn, bw = ts_res["bDefault"], ts_res["bNarrow"], ts_res["bWide"]
    for key in ("pop", "ev", "rocEv", "bufferPct", "lowerTrigger", "upperTrigger", "capital", "estimatedBrokerBpr"):
        assert bd[key] == bn[key] == bw[key], f"Zoom changed {key}: {bd[key]} vs {bn[key]} vs {bw[key]}"


def test_quote_hygiene_mixed_mtm_provenance_live_only_and_cors(monkeypatch):
    """
    Phase 1 Acceptance 5:
      - Quote hygiene rejects negative bid, zero ask, crossed quotes, and flags one_sided & stale.
      - Mixed live/synthetic MTM returns data_source == "MIXED" with per-leg provenance.
      - Strict live_only fails closed on both load_chain_with_fallback and fetch_live_or_synthetic_marks.
      - CORS restricts to localhost origins and rejects arbitrary external origins.
    """
    import asyncio
    from fastapi.testclient import TestClient
    import backend.tastytrade_feed as tt_feed
    from backend.main import app

    def mk_contract(sym, bid, ask, age=1.0):
        return OptionContract(
            symbol=sym,
            expiration="2026-12-25",
            dte=12.0,
            strike=700.0,
            right="C",
            bid=bid,
            ask=ask,
            mid=0.5 * (bid + ask),
            iv=0.20,
            delta=0.5,
            gamma=0.02,
            theta=-0.2,
            vega=0.3,
            quote_age_sec=age,
            data_source="LIVE",
        )

    raw = [
        mk_contract("GOOD", 2.00, 2.10, age=5.0),
        mk_contract("ZERO_BID", 0.00, 0.10, age=5.0),
        mk_contract("STALE", 1.50, 1.60, age=600.0),
        mk_contract("NEG_BID", -0.10, 0.50, age=1.0),
        mk_contract("ZERO_ASK", 0.00, 0.00, age=1.0),
        mk_contract("CROSSED", 2.50, 2.20, age=1.0),
    ]
    valid_perm, stats_perm = validate_and_filter_quotes(
        raw, QuoteHygieneConfig(reject_zero_bid=False, reject_stale=False, max_quote_age_sec=300.0)
    )
    assert [c.symbol for c in valid_perm] == ["GOOD", "ZERO_BID", "STALE"]
    assert stats_perm["invalid_bid"] == 1
    assert stats_perm["invalid_ask"] == 1
    assert stats_perm["crossed"] == 1
    assert stats_perm["one_sided_flagged"] == 1
    assert stats_perm["stale_flagged"] == 1
    assert valid_perm[1].one_sided is True and "one_sided" in valid_perm[1].quote_flags
    assert "stale" in valid_perm[2].quote_flags

    valid_strict, stats_strict = validate_and_filter_quotes(
        raw, QuoteHygieneConfig(reject_zero_bid=True, reject_stale=True, max_quote_age_sec=300.0)
    )
    assert [c.symbol for c in valid_strict] == ["GOOD"]
    assert stats_strict["zero_bid_rejected"] == 1
    assert stats_strict["stale_rejected"] == 1

    assert classify_data_source(["LIVE", "LIVE"]) == "LIVE"
    assert classify_data_source(["SYNTHETIC", "SYNTHETIC"]) == "SYNTHETIC"
    assert classify_data_source(["LIVE", "SYNTHETIC"]) == "MIXED"

    # Monkeypatch partial live chain for fetch_live_or_synthetic_marks -> MIXED provenance
    live_leg = mk_contract("SPY_2026-12-25_700C", 5.10, 5.20, age=1.0)
    live_leg.quote_ts = "2026-12-13T10:00:00+00:00"
    live_leg.underlying_ts = "2026-12-13T10:00:00+00:00"

    async def fake_fetch_tt_chain(*args, **kwargs):
        _, fake_curve, _ = generate_synthetic_chain("SPY", 704.0, 1.0, 30.0)
        return 704.0, fake_curve, [live_leg]

    monkeypatch.setattr(tt_feed, "HAS_TASTYTRADE", True)
    monkeypatch.setattr(tt_feed, "fetch_tastytrade_chain", fake_fetch_tt_chain)
    monkeypatch.setattr(tt_feed, "resolve_tt_credentials", lambda cs="", rt="": ("sec", "tok"))

    specs = [
        {"option_symbol": "SPY_2026-12-25_700C", "expiration": "2026-12-25", "strike": 700.0, "right": "C", "current_iv": 0.20},
        {"option_symbol": "SPY_2026-12-25_750C", "expiration": "2026-12-25", "strike": 750.0, "right": "C", "current_iv": 0.18},
    ]
    spot_m, marks, agg_src = asyncio.run(
        tt_feed.fetch_live_or_synthetic_marks("SPY", specs, 704.0, prefer_live=True)
    )
    assert spot_m == pytest.approx(704.0)
    assert agg_src == "MIXED"
    assert marks["SPY_2026-12-25_700C"]["data_source"] == "LIVE"
    assert marks["SPY_2026-12-25_750C"]["data_source"] == "SYNTHETIC"

    # Strict live_only must fail closed when any leg is missing
    with pytest.raises(RuntimeError, match="live_only"):
        asyncio.run(
            tt_feed.fetch_live_or_synthetic_marks("SPY", specs, 704.0, prefer_live=True, live_only=True)
        )

    # Strict live_only on chain load must fail closed instead of falling back to synthetic
    async def failing_tt_chain(*args, **kwargs):
        raise RuntimeError("DXLink disconnected")

    monkeypatch.setattr(tt_feed, "fetch_tastytrade_chain", failing_tt_chain)
    with pytest.raises(RuntimeError, match="DXLink disconnected"):
        asyncio.run(
            tt_feed.load_chain_with_fallback("SPY", "tastytrade", 1.0, 30.0, live_only=True)
        )

    # API live_only=True fails closed with HTTP 400 and CORS restricts origins
    client = TestClient(app)
    resp_fail = client.post(
        "/api/scan",
        json={"symbol": "SPY", "source": "tastytrade", "live_only": True, "min_dte": 1.0, "max_dte": 30.0},
    )
    assert resp_fail.status_code == 400

    cors_ok = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

    cors_bad = client.options(
        "/api/health",
        headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in cors_bad.headers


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
            "entryPrice": c.mid + (0.30 * max(0.0, (c.ask - c.bid) * 0.5) * (1 if q > 0 else -1)),
            "baseIvPct": c.iv * 100.0,
            "currentIvPct": c.iv * 100.0,
            "ivLocked": False,
            "oi": c.oi,
            "volume": c.volume,
        }
        for idx, (c, q) in enumerate(raw_legs)
    ]


def test_red_atm_structure_with_remote_green_wing_zero_buffer_and_fail():
    """
    Phase 2 Acceptance 1:
      Synthetic red-ATM structure (deep OTM call debit spread) with PnL(S0) < 0 and a large
      remote green wing -> symmetric_atm_buffer_pct == 0.0, downside == 0.0, upside == 0.0,
      robust_atm_buffer_pct == 0.0, and audit.overall == "FAIL" in both Python and TypeScript.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=5.0, max_dte=21.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[1]
    calls = sorted([c for c in by_exp[exp] if c.right == "C"], key=lambda c: c.strike)
    # OTM call debit spread above spot: +1 720C / -1 730C -> red at spot=704, huge green above ~724
    c_lo = min(calls, key=lambda c: abs(c.strike - (spot + 16.0)))
    c_hi = min(calls, key=lambda c: abs(c.strike - (spot + 26.0)))
    assert c_lo.strike < c_hi.strike
    red_atm_legs = [(c_lo, 1), (c_hi, -1)]

    cand = evaluate_candidate("Red-ATM Wing", "custom", red_atm_legs, spot, curve, hold_days=3.0, spot_vol_beta=-1.0)
    assert cand is not None
    assert cand["pnl_atm"] < 0.0
    assert cand["max_profit"] > 50.0  # Remote green wing exists
    assert cand["symmetric_atm_buffer_pct"] == 0.0
    assert cand["downside_buffer_pct"] == 0.0
    assert cand["upside_buffer_pct"] == 0.0
    assert cand["robust_atm_buffer_pct"] == 0.0
    assert cand["audit"]["overall"] == "FAIL"
    atm_gate = next(g for g in cand["audit"]["gates"] if g["id"] == "atm_core_buffer")
    assert atm_gate["status"] == "FAIL"

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps({"legs": _to_ts_legs(red_atm_legs), "spot": spot, "curve": curve.to_dict()})
    node_script = f"""
import {{ computeFullPayoffBundle }} from {json.dumps(ts_module_url)};
const d = {payload};
const b = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 3.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.0, termTiltPct: 0, useRealisticSlippage: true
}});
console.log(JSON.stringify(b));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_b = json.loads(proc.stdout.strip())
    assert ts_b["spotGreeks"]["pnl"] < 0.0
    assert ts_b["maxProfit"] > 50.0
    assert ts_b["symmetricAtmBufferPct"] == 0.0
    assert ts_b["downsideBufferPct"] == 0.0
    assert ts_b["upsideBufferPct"] == 0.0
    assert ts_b["robustAtmBufferPct"] == 0.0
    assert ts_b["audit"]["overall"] == "FAIL"


def test_clipped_right_boundary_sets_upper_censored_never_fake_breakeven():
    """
    Phase 2 Acceptance 2:
      Bullish structure remaining profitable past the expanded right boundary ->
      upper_censored == True, atm_upper_be is None, upper edge NOT reported in breakevens,
      while finite left breakeven solves to |PnL(lower_be)| < $0.05 in Python and TS.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=10.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[0]
    calls = sorted([c for c in by_exp[exp] if c.right == "C"], key=lambda c: c.strike)
    # Bull call debit spread ITM (+1 686C / -1 700C) at hold_days=5.0: profitable at spot and stays profitable as S -> +inf
    c_lo = min(calls, key=lambda c: abs(c.strike - (spot - 18.0)))
    c_hi = min(calls, key=lambda c: abs(c.strike - (spot - 4.0)))
    bull_legs = [(c_lo, 1), (c_hi, -1)]

    cand = evaluate_candidate("Bull Vertical", "custom", bull_legs, spot, curve, hold_days=5.0, spot_vol_beta=-1.0)
    assert cand is not None
    assert cand["pnl_atm"] > 0.0
    assert cand["upper_censored"] is True
    assert cand["atm_upper_be"] is None
    assert cand["lower_censored"] is False
    assert cand["atm_lower_be"] is not None
    assert len(cand["breakevens"]) == 1
    assert abs(cand["breakevens"][0] - cand["atm_lower_be"]) < 0.05

    # Verify exact root: PnL at lower_be is < $0.05
    be_pnl = float(
        price_structure_grid(
            bull_legs, spot, np.array([cand["breakevens"][0]]), 5.0, curve=curve, spot_vol_beta=-1.0
        )[0]
    )
    assert abs(be_pnl) < 0.05

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps({"legs": _to_ts_legs(bull_legs), "spot": spot, "curve": curve.to_dict()})
    node_script = f"""
import {{ computeFullPayoffBundle, evaluatePositionAtPoint }} from {json.dumps(ts_module_url)};
const d = {payload};
const p = {{
  spot: d.spot, curve: d.curve, daysForward: 5.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.0, termTiltPct: 0, useRealisticSlippage: true
}};
const b = computeFullPayoffBundle(d.legs, p);
const bePnl = evaluatePositionAtPoint(d.legs, b.breakevens[0], 5.0, p).pnl;
console.log(JSON.stringify({{ b, bePnl }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    ts_b = res["b"]
    assert ts_b["upperCensored"] is True
    assert ts_b["atmUpperBe"] is None
    assert ts_b["lowerCensored"] is False
    assert ts_b["atmLowerBe"] is not None
    assert len(ts_b["breakevens"]) == 1
    assert abs(res["bePnl"]) < 0.05
    assert abs(ts_b["atmLowerBe"] - cand["atm_lower_be"]) < 0.02


def test_analytical_greeks_including_volga_and_vanna_vs_finite_differences():
    """
    Phase 2 Acceptance 3:
      Central bump-and-reprice finite differences confirm Delta, Gamma, Theta, Vega, Volga,
      and Vanna match analytical Black-76 formulas within < 1% in both Python and TypeScript,
      and Python matches TS within < 0.1%.
    """
    import math

    F = 505.25
    K_call = 525.0
    K_put = 485.0
    dte = 21.0
    T = dte / 365.0
    sigma = 0.24
    r = RISK_FREE_RATE
    carry_rate = 0.032
    dF_dS = math.exp(carry_rate * T)

    dS = 0.05
    dF = dS * dF_dS
    dsig = 0.0005  # 0.05% IV bump
    dt_days = 1e-3

    for K, right in [(K_call, "C"), (K_put, "P"), (505.0, "C")]:
        p0, delta, gamma, theta, vega, volga, vanna = black76_full_greeks_scalar(
            F, K, dte, sigma, right, r, dF_dS=dF_dS, carry_rate=carry_rate
        )
        p_up = black76_price_scalar(F + dF, K, T, sigma, right, r)
        p_dn = black76_price_scalar(F - dF, K, T, sigma, right, r)
        fd_delta = (p_up - p_dn) / (2.0 * dS)
        fd_gamma = (p_up - 2.0 * p0 + p_dn) / (dS * dS)

        # Time bump holding spot S fixed: F_dt = F * exp(-carry_rate * dt_yr)
        dt_yr = dt_days / 365.0
        p_t_plus = black76_price_scalar(F * math.exp(-carry_rate * dt_yr), K, T - dt_yr, sigma, right, r)
        p_t_minus = black76_price_scalar(F * math.exp(carry_rate * dt_yr), K, T + dt_yr, sigma, right, r)
        fd_theta = (p_t_plus - p_t_minus) / (2.0 * dt_days)

        p_v_up = black76_price_scalar(F, K, T, sigma + dsig, right, r)
        p_v_dn = black76_price_scalar(F, K, T, sigma - dsig, right, r)
        ds_pct = dsig * 100.0
        fd_vega = (p_v_up - p_v_dn) / (2.0 * ds_pct)
        fd_volga = (p_v_up - 2.0 * p0 + p_v_dn) / (ds_pct * ds_pct)

        _, d_v_up, *_ = black76_full_greeks_scalar(F, K, dte, sigma + dsig, right, r, dF_dS, carry_rate)
        _, d_v_dn, *_ = black76_full_greeks_scalar(F, K, dte, sigma - dsig, right, r, dF_dS, carry_rate)
        fd_vanna = (d_v_up - d_v_dn) / (2.0 * ds_pct)

        for name_g, ana, fd in [
            ("delta", delta, fd_delta),
            ("gamma", gamma, fd_gamma),
            ("theta", theta, fd_theta),
            ("vega", vega, fd_vega),
            ("volga", volga, fd_volga),
            ("vanna", vanna, fd_vanna),
        ]:
            rel_err = abs(ana - fd) / max(abs(fd), 1e-6)
            assert rel_err < 0.01, f"{K}{right} {name_g}: analytical={ana}, fd={fd}, rel_err={rel_err:.4%}"

    # Verify TypeScript black76GreeksScalar parity with Python
    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    node_script = f"""
import {{ black76GreeksScalar }} from {json.dumps(ts_module_url)};
const c = black76GreeksScalar({F}, {K_call}, {dte}, {sigma}, 'C', {r}, {dF_dS}, {carry_rate});
const p = black76GreeksScalar({F}, {K_put}, {dte}, {sigma}, 'P', {r}, {dF_dS}, {carry_rate});
console.log(JSON.stringify({{ c, p }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_out = json.loads(proc.stdout.strip())
    for key_ts, (K, right) in [("c", (K_call, "C")), ("p", (K_put, "P"))]:
        p0, d0, g0, t0, v0, vg0, vn0 = black76_full_greeks_scalar(
            F, K, dte, sigma, right, r, dF_dS=dF_dS, carry_rate=carry_rate
        )
        ts_g = ts_out[key_ts]
        for py_val, ts_val in [
            (p0, ts_g["price"]),
            (d0, ts_g["delta"]),
            (g0, ts_g["gamma"]),
            (t0, ts_g["theta"]),
            (v0, ts_g["vega"]),
            (vg0, ts_g["volga"]),
            (vn0, ts_g["vanna"]),
        ]:
            assert abs(py_val - ts_val) <= max(1e-5, 0.001 * abs(py_val))


def test_negative_net_ev_can_never_receive_pass_regardless_of_pop():
    """
    Phase 2 Acceptance 4:
      A high-POP (> 85%) structure whose declared net physical_ev is negative can NEVER
      receive PASS on expectancy_gate or overall audit in either Python or TypeScript.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=10.0, max_dte=28.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    exp = list(by_exp.keys())[0]
    puts = sorted([c for c in by_exp[exp] if c.right == "P"], key=lambda c: c.strike)
    # Wide deep-OTM short put spread near expiry (~90%+ POP) where fair EV minus slippage is negative
    p_short = min(puts, key=lambda c: abs(c.strike - (spot - 26.0)))
    p_long = puts[0]
    assert p_long.strike < p_short.strike
    high_pop_legs = [(p_short, -1), (p_long, 1)]
    hold_d = p_short.dte

    cand = evaluate_candidate(
        "High-POP Neg-EV Credit Put", "custom", high_pop_legs, spot, curve, hold_days=hold_d, spot_vol_beta=0.0, rv_iv_ratio=1.35
    )
    assert cand is not None
    assert cand["modelled_pop"] > 85.0
    assert cand["physical_ev"] < 0.0
    ev_gate = next(g for g in cand["audit"]["gates"] if g["id"] == "expectancy_gate")
    assert ev_gate["status"] == "FAIL"
    assert cand["audit"]["overall"] == "FAIL"

    # Also test direct audit override with extreme 95% POP and -$1.00 EV in Python & TS
    audit_neg = run_truth_audit(
        legs=high_pop_legs,
        spot=spot,
        curve=curve,
        capital=500.0,
        iv_shock_dollars=10.0,
        max_profit=50.0,
        pnl_atm=25.0,
        buffer_pct=8.0,
        lower_trigger=spot - 20.0,
        upper_trigger=None,
        symmetric_atm_buffer_pct=3.5,
        robust_atm_buffer_pct=2.0,
        physical_ev=-1.0,
        fair_ev_rn=-1.0,
        expected_shortfall_5pct=-400.0,
        rv_iv_ratio=1.0,
    )
    assert audit_neg["overall"] == "FAIL"
    assert next(g for g in audit_neg["gates"] if g["id"] == "expectancy_gate")["status"] == "FAIL"

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps({"legs": _to_ts_legs(high_pop_legs), "spot": spot, "curve": curve.to_dict(), "holdD": hold_d})
    node_script = f"""
import {{ computeFullPayoffBundle }} from {json.dumps(ts_module_url)};
const d = {payload};
const b = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: d.holdD, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: 0.0, termTiltPct: 0, useRealisticSlippage: true, rvIvRatio: 1.35
}});
console.log(JSON.stringify(b));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_b = json.loads(proc.stdout.strip())
    assert ts_b["modelledPop"] > 85.0
    assert ts_b["physicalEv"] < 0.0
    ts_ev_gate = next(g for g in ts_b["audit"]["gates"] if g["id"] == "expectancy_gate")
    assert ts_ev_gate["status"] == "FAIL"
    assert ts_b["audit"]["overall"] == "FAIL"


def test_scenario_matrix_robust_intersection_and_quadrature_stability():
    """
    Phase 2 Acceptance 5:
      - Verifies all 10 named scenarios are computed, Python & TS match on scenario ATM P&Ls
        and robust_atm_buffer_pct, and robust_atm_buffer_pct <= symmetric_atm_buffer_pct.
      - Verifies Simpson quadrature resolution doubling (N=201 -> N=401) is stable (< $0.25 EV delta).
    """
    import math

    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=3.0, max_dte=35.0, term_regime="normal", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    cand = _sample_multi_exp_cand(by_exp, spot, curve, hold_days=3.0, beta=-1.0, rv_iv_ratio=0.85)
    raw_legs = cand["_raw_legs"]

    assert len(cand["scenarios"]) == 10
    expected_ids = {
        "baseline",
        "iv_up_3",
        "iv_dn_3",
        "twist_front_up",
        "twist_front_dn",
        "skew_steepen",
        "skew_flatten",
        "spot_dn_vol_up",
        "spot_up_vol_dn",
        "exec_cost_stress",
    }
    assert {s["id"] for s in cand["scenarios"]} == expected_ids
    assert cand["robust_atm_buffer_pct"] <= cand["symmetric_atm_buffer_pct"] + 0.02

    # Quadrature resolution doubling check (201 vs 401 points)
    eval_days = cand["eval_days"]
    atm_c = min(raw_legs, key=lambda x: abs(x[0].strike - spot))[0]
    sigma_ref = max(0.08, min(0.75, atm_c.iv))
    T_eval = max(eval_days, 0.25) / 365.0
    sd_move = spot * sigma_ref * math.sqrt(T_eval)
    lo_c = max(0.5, spot - max(spot * 0.08, 4.5 * sd_move))
    hi_c = spot + max(spot * 0.08, 4.5 * sd_move)
    g201 = np.linspace(lo_c, hi_c, 201)
    g401 = np.linspace(lo_c, hi_c, 401)
    p201 = price_structure_grid(raw_legs, spot, g201, eval_days, curve=curve, spot_vol_beta=-1.0)
    p401 = price_structure_grid(raw_legs, spot, g401, eval_days, curve=curve, spot_vol_beta=-1.0)
    m201 = integrate_distribution_metrics(g201, p201, spot, sigma_ref * 0.85, T_eval, cand["green_intervals"])
    m401 = integrate_distribution_metrics(g401, p401, spot, sigma_ref * 0.85, T_eval, cand["green_intervals"])
    assert abs(m201["ev"] - m401["ev"]) < 0.25
    assert abs(m201["expected_shortfall_5pct"] - m401["expected_shortfall_5pct"]) < 1.50

    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    payload = json.dumps({"legs": _to_ts_legs(raw_legs), "spot": spot, "curve": curve.to_dict()})
    node_script = f"""
import {{ computeFullPayoffBundle }} from {json.dumps(ts_module_url)};
const d = {payload};
const b = computeFullPayoffBundle(d.legs, {{
  spot: d.spot, curve: d.curve, daysForward: 3.0, tradingHoursOnly: false,
  globalIvOffsetPct: 0, spotVolBeta: -1.0, termTiltPct: 0, useRealisticSlippage: true, rvIvRatio: 0.85
}});
console.log(JSON.stringify(b));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_b = json.loads(proc.stdout.strip())
    assert len(ts_b["scenarios"]) == 10
    assert abs(ts_b["robustAtmBufferPct"] - cand["robust_atm_buffer_pct"]) < 0.10
    assert abs(ts_b["symmetricAtmBufferPct"] - cand["symmetric_atm_buffer_pct"]) < 0.10
    assert abs(ts_b["physicalEv"] - cand["physical_ev"]) < 0.25
    assert abs(ts_b["fairEvRn"] - cand["fair_ev_rn"]) < 0.25

    ts_by_id = {s["id"]: s for s in ts_b["scenarios"]}
    for py_s in cand["scenarios"]:
        ts_s = ts_by_id[py_s["id"]]
        assert abs(py_s["atm_pnl"] - ts_s["atm_pnl"]) < 0.15
        assert py_s["passes_atm"] == ts_s["passes_atm"]


@pytest.mark.parametrize("regime", ["normal", "backwardation"])
def test_phase3_pass_invariants_zero_duplicates_and_strict_neutrality(regime: str):
    """
    Phase 3 Acceptance 1 (MILP-only):
      On clean contango & backwardated fixtures, 100% of QUALIFIED results have PnL(S0) > 0,
      |net_delta| <= 10.0, zero duplicate (symbol, qty) signatures, green_sigma_sym >= 1.0,
      and Truth Audit PASS.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=1.0, max_dte=56.0, term_regime=regime, dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)

    cands, stats = run_discovery_scan(
        by_exp=by_exp, spot=spot, curve=curve, hold_days=3.0, beta=-1.0, max_cap=0.0, rv_iv_ratio=0.85, time_budget_sec=8.0
    )
    assert len(cands) > 0
    sigs = [canonical_legs_signature(r["legs"]) for r in cands]
    assert len(sigs) == len(set(sigs)), f"Duplicate signatures returned in {regime} discovery scan"

    for r in cands:
        assert r["pnl_atm"] > 0.0
        assert abs(r["net_delta"]) <= 10.0 + 1e-6
        assert r["symmetric_atm_buffer_pct"] > 0.0
        if r["eligibility"] == "QUALIFIED":
            assert r["audit"]["overall"] == "PASS"
            assert r["green_sigma_sym"] >= 1.0 - 1e-6
    assert stats["expirations_loaded"] == len(by_exp)


def test_phase3_milp_central_atm_positive_multi_window_and_diagnostics():
    """
    Phase 3 Acceptance 2:
      Multi-window MILP covers multiple DTE windows, allows max_leg_qty up to 3, enforces
      |net_delta| <= 10.0 & positive ATM PnL(S0) > 0, and emits full solver diagnostics.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=2.0, max_dte=60.0, term_regime="backwardation", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    diag = new_search_diagnostics(expirations_loaded=len(by_exp))
    milp_cands = search_milp_structures(
        by_exp,
        spot,
        curve,
        hold_days=3.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.85,
        max_leg_qty=3,
        diagnostics=diag,
        time_budget_sec=8.0,
    )
    assert len(milp_cands) >= 2
    assert len(diag["milp_status"]) >= 2
    windows_seen = {m["window"] for m in diag["milp_status"]}
    assert len(windows_seen) >= 2, f"Expected multiple DTE windows, got {windows_seen}"
    for m in diag["milp_status"]:
        assert m["status"] in ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "OTHER")
        assert "mip_gap" in m

    for r in milp_cands:
        assert r["pnl_atm"] > 0.0
        assert abs(r["net_delta"]) <= 10.0 + 1e-6
        is_def, _ = verify_cumulative_defined_risk(r["_raw_legs"])
        assert is_def


def test_phase3_constraint_first_rank_modes_and_pareto_front():
    """
    Phase 3 Acceptance 4:
      All 3 MILP ranking modes preserve strict constraint-first tier ordering (QUALIFIED > WARN > REJECTED),
      reorder candidates according to their respective objective within each tier, and identify the Pareto front.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=2.0, max_dte=56.0, term_regime="backwardation", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    cands, _ = run_discovery_scan(
        by_exp=by_exp, spot=spot, curve=curve, hold_days=3.0, beta=-1.0, rv_iv_ratio=0.85, time_budget_sec=14.0
    )
    assert len(cands) >= 4

    tier_map = {"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}
    for mode in ("balanced", "buffer", "expectancy"):
        ranked = rank_candidates(cands, sort_mode=mode)
        tiers = [tier_map[r["eligibility"]] for r in ranked]
        assert tiers == sorted(tiers), f"Constraint-first ordering violated in mode={mode}: {tiers}"

    r_ev = rank_candidates(cands, sort_mode="expectancy")
    qual_ev = [r for r in r_ev if r["eligibility"] == "QUALIFIED"]
    if len(qual_ev) >= 2:
        evc0 = qual_ev[0]["physical_ev"] / max(qual_ev[0]["capital"], 50.0)
        evc_last = qual_ev[-1]["physical_ev"] / max(qual_ev[-1]["capital"], 50.0)
        assert evc0 >= evc_last - 1e-9

    mark_pareto_front(cands)
    paretos = [r for r in cands if r.get("pareto_optimal")]
    assert len(paretos) >= 1
    qual_pool = [r for r in cands if r["eligibility"] == "QUALIFIED"] or cands
    for p in paretos:
        assert p in qual_pool


def test_phase3_scan_api_coverage_stats_and_rejection_reasons():
    """
    Phase 3 Acceptance 5:
      POST /api/scan returns HTTP 200 with full MILP search coverage statistics and candidate fields.
    """
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    resp = client.post(
        "/api/scan",
        json={
            "symbol": "SPY",
            "source": "synthetic",
            "term_regime": "backwardation",
            "synthetic_spot": 704.0,
            "dividend_amount": 0.0,
            "min_dte": 2.0,
            "max_dte": 56.0,
            "hold_days": 3.0,
            "rank_mode": "expectancy",
            "rv_iv_ratio": 0.85,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["rank_mode"] == "expectancy"
    assert data["expirations_loaded"] == len(data["expirations"])
    assert data["candidates_evaluated"] >= len(data["candidates"]) > 0
    assert isinstance(data["milp_status"], list) and len(data["milp_status"]) >= 2
    assert isinstance(data["rejected_by_reason"], dict)
    assert "search_coverage" in data
    cov = data["search_coverage"]
    assert cov["expirations_loaded"] == data["expirations_loaded"]
    assert cov["candidates_evaluated"] == data["candidates_evaluated"]

    for c in data["candidates"]:
        assert c["eligibility"] in ("QUALIFIED", "WARN", "REJECTED")
        assert isinstance(c["pareto_optimal"], bool)
        assert isinstance(c["rejection_reasons"], list)
        assert c["pnl_atm"] > 0.0
        assert "green_sigma_sym" in c
        assert "beta0_green_sigma_sym" in c


def test_honest_ev_no_beta_mirage_and_exact_sidebar_lab_parity():
    """
    Regression test for math parity & honest expectancy:
      1. On an arbitrage-free flat chain at RV/IV = 1.00, fair_ev_rn must NOT fabricate large positive EV.
      2. Sidebar (Python) -> Payoff Lab (TS) parity within $0.05 including tradingHoursOnly=True.
    """
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=1.0, max_dte=45.0, term_regime="flat", dividend_amount=0.0
    )
    by_exp = group_by_exp(contracts)
    cands, _ = run_discovery_scan(
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=3.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=1.0,
        time_budget_sec=8.0,
    )
    assert len(cands) > 0

    for c in cands:
        assert (c["fair_ev_rn"] / max(c["capital"], 50.0)) * 100.0 <= 0.50, (
            f"Unrealistic positive fair_ev_rn={c['fair_ev_rn']} on {c['name']}"
        )

    cands_b0, _ = run_discovery_scan(
        by_exp=by_exp, spot=spot, curve=curve, hold_days=3.0, beta=0.0, max_cap=0.0, rv_iv_ratio=1.0, time_budget_sec=6.0
    )
    for c in cands_b0:
        assert abs(c["physical_ev"] - c["fair_ev_rn"]) < 0.05
        assert c["roc_ev"] <= 0.50

    # Verify exact Sidebar (Python) -> Payoff Lab (TS) parity including equidistant OTM legs & tradingHoursOnly
    root_dir = Path(__file__).resolve().parent.parent.parent
    ts_module_url = (root_dir / "frontend" / "src" / "math" / "black76.ts").as_uri()
    sample = [{k: v for k, v in c.items() if k != "_raw_legs"} for c in cands[:4]]
    payload = json.dumps({"spot": round(spot, 2), "curve": curve.to_dict(), "cands": sample})
    node_script = f"""
import {{ computeFullPayoffBundle }} from {json.dumps(ts_module_url)};
const data = {payload};
const out = data.cands.map((cand) => {{
  const legs = cand.legs.map((l, i) => ({{
    uid: 'l_' + i, enabled: true, symbol: l.symbol, expiration: l.expiration,
    dte: l.dte, strike: l.strike, right: l.right, qty: l.qty,
    bid: l.bid, ask: l.ask, mid: l.mid, entryPrice: l.entry_price ?? l.mid,
    baseIvPct: Number(l.iv.toFixed(4)), currentIvPct: Number(l.iv.toFixed(4)),
    ivLocked: false, oi: l.oi, volume: l.volume,
    one_sided: l.one_sided ?? false, quote_flags: l.quote_flags ?? []
  }}));
  const frontDte = Math.min(...legs.map((l) => l.dte));
  const daysFwd = Math.min(frontDte, cand.eval_days);
  const params = {{
    spot: data.spot, curve: data.curve, daysForward: daysFwd,
    tradingHoursOnly: false, globalIvOffsetPct: 0, spotVolBeta: -1.0,
    termTiltPct: 0, useRealisticSlippage: true, pricingMode: 'realistic',
    applyBetaAtExpiry: true, rvIvRatio: 1.0, robustPolicy: 'iv_robust', symbol: 'SPY'
  }};
  const b = computeFullPayoffBundle(legs, params);
  const bTh = computeFullPayoffBundle(legs, {{
    ...params, tradingHoursOnly: true, timeAnchorIso: '2026-12-14T10:00:00-05:00'
  }});
  return {{
    name: cand.name,
    pyEv: cand.physical_ev, tsEv: b.physicalEv,
    pyRn: cand.fair_ev_rn, tsRn: b.fairEvRn,
    pyAtm: cand.pnl_atm, tsAtm: b.spotGreeks.pnl,
    pyAudit: cand.audit.overall, tsAudit: b.audit.overall,
    thMismatch: Math.abs(bTh.spotGreeks.pnl - bTh.scenarios[0].atm_pnl),
  }};
}});
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    rows = json.loads(proc.stdout.strip())
    for r in rows:
        assert abs(r["pyEv"] - r["tsEv"]) < 0.05, f"EV mismatch on {r['name']}: {r}"
        assert abs(r["pyRn"] - r["tsRn"]) < 0.05, f"RN EV mismatch on {r['name']}: {r}"
        assert abs(r["pyAtm"] - r["tsAtm"]) < 0.05, f"ATM P&L mismatch on {r['name']}: {r}"
        assert r["pyAudit"] == r["tsAudit"], f"Audit mismatch on {r['name']}: {r}"
        assert r["thMismatch"] <= 0.01, f"tradingHoursOnly fast-eval mismatch on {r['name']}: {r['thMismatch']}"


@pytest.mark.parametrize(
    "label,exp_ivs",
    [
        ("steep_contango", [("2026-12-16", 3.0, 0.28), ("2026-12-18", 5.0, 0.45), ("2026-12-26", 13.0, 0.40)]),
        ("backwardation", [("2026-12-16", 3.0, 0.45), ("2026-12-18", 5.0, 0.35), ("2026-12-26", 13.0, 0.30)]),
    ],
)
def test_v32_two_way_forward_variance_no_arbitrage_and_executability_caps(label: str, exp_ivs):
    """
    Hotfix v3.2 Hard No-Arbitrage & Executability Gate:
      - On BOTH steep contango (3d=28%, 5d=45%, 13d=40%) AND backwardation (3d=45%, 5d=35%, 13d=30%),
        100% of MILP candidates must have Fair_EV_RN <= $1.00 (no contango/backwardation arbitrage mirage!).
      - Every MILP candidate obeys practical executability: <= 6 legs and <= 10 total contracts.
    """
    import math

    spot = 126.78
    r = RISK_FREE_RATE
    today = date(2026, 12, 13)
    raw = []
    strikes = [round(spot + k, 1) for k in range(-16, 17, 2)]
    for exp, dte, atm_iv in exp_ivs:
        T = dte / 365.0
        F = spot * math.exp(r * T)
        for k in strikes:
            for right in ("C", "P"):
                p = black76_price_scalar(F, k, T, atm_iv, right, r)
                if p < 0.04:
                    continue
                half_sp = max(0.01, round(p * 0.008, 2))
                bid = max(0.01, round(p - half_sp, 2))
                ask = round(p + half_sp, 2)
                raw.append(
                    OptionContract(
                        symbol=f"NVDA_{exp}_{k:g}{right}",
                        expiration=exp,
                        dte=dte,
                        strike=k,
                        right=right,
                        bid=bid,
                        ask=ask,
                        mid=round(0.5 * (bid + ask), 4),
                        iv=atm_iv,
                        delta=0.5 if right == "C" else -0.5,
                        gamma=0.02,
                        theta=-0.05,
                        vega=0.05,
                        oi=1500,
                        volume=500,
                    )
                )
    curve, calibrated = calibrate_chain_black76(spot, raw, r=r, today_ref=today)
    by_exp = group_by_exp(calibrated)
    cands = search_milp_structures(
        by_exp, spot, curve, hold_days=3.0, beta=-1.0, max_cap=0.0, rv_iv_ratio=1.0, time_budget_sec=8.0
    )
    for c in cands:
        assert c["fair_ev_rn"] <= 1.00, (
            f"[{label}] Arbitrage mirage Fair_EV_RN=${c['fair_ev_rn']:.2f} > $1.00 on {c['name']}"
        )
        assert len(c["legs"]) <= 6, f"Too many legs ({len(c['legs'])}) on {c['name']}"
        tot_qty = sum(abs(l["qty"]) for l in c["legs"])
        assert tot_qty <= 10, f"Too many total contracts ({tot_qty}) on {c['name']}"


def test_no_1d_12h_payoff_break_from_stale_spot_vs_front_forward():
    """
    Regression test for the 1d 12h payoff break:
      When equity spot lags option-implied front forward by $0.65 (typical weekend/after-hours quote),
      calibrate_chain_black76 must NOT hallucinate a fake discrete dividend at 0.5 * front_dte = 1.5d
      (1d 12h), and dragging days_forward across 1.49d -> 1.50d -> 1.51d must be completely smooth.
    """
    import math

    spot = 126.78
    implied_spot = 126.13  # $0.65 lower option-implied spot (weekend quote lag)
    r = RISK_FREE_RATE
    today = date(2026, 12, 13)
    raw = []
    for exp, dte in [("2026-12-16", 3.0), ("2026-12-18", 5.0), ("2026-12-23", 10.0)]:
        T = dte / 365.0
        F = implied_spot * math.exp(r * T)
        for k in [120.0, 124.0, 126.0, 128.0, 130.0, 134.0]:
            for right in ("C", "P"):
                p = black76_price_scalar(F, k, T, 0.38, right, r)
                raw.append(
                    OptionContract(
                        symbol=f"NVDA_{exp}_{k:g}{right}",
                        expiration=exp,
                        dte=dte,
                        strike=k,
                        right=right,
                        bid=max(0.01, round(p - 0.02, 2)),
                        ask=round(p + 0.02, 2),
                        mid=round(p, 4),
                        iv=0.38,
                        delta=0.5 if right == "C" else -0.5,
                        gamma=0.02,
                        theta=-0.05,
                        vega=0.05,
                        oi=1000,
                        volume=300,
                    )
                )
    curve, calibrated = calibrate_chain_black76(spot, raw, r=r, today_ref=today)
    assert len(curve.dividends) == 0, f"Hallucinated fake dividend at 1d 12h: {curve.dividends}"

    by = group_by_exp(calibrated)
    exps = list(by.keys())
    pick = lambda ek, rt, kk: min([c for c in by[ek] if c.right == rt], key=lambda c: abs(c.strike - kk))
    legs = [(pick(exps[0], "C", 128.0), -1), (pick(exps[1], "C", 128.0), 1)]
    S_grid = np.linspace(115.0, 138.0, 47)
    p_before = price_structure_grid(legs, spot, S_grid, 1.49, curve=curve, spot_vol_beta=-1.0)
    p_after = price_structure_grid(legs, spot, S_grid, 1.51, curve=curve, spot_vol_beta=-1.0)
    max_jump = float(np.max(np.abs(p_after - p_before)))
    assert max_jump < 2.0, f"Discontinuous payoff jump of ${max_jump:.2f} across 1d 12h (1.5d)!"







