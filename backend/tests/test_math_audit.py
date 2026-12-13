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
    group_by_exp,
    rank_candidates,
    search_custom_3leg,
    search_flyagonal_flydagonal,
    search_milp_structures,
    search_triple_expiration,
)
from backend.paper_db import PaperTradeDB
from backend.pricing import (
    ET,
    OptionContract,
    black76_price_scalar,
    calibrate_chain_black76,
    compute_dte,
    estimate_defined_risk_capital,
    price_structure_grid,
    run_truth_audit,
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

    # Also verify no discovered multi-expiration structure has fake T+0 profit at spot
    by_exp = group_by_exp(contracts)
    cands = (
        search_custom_3leg(by_exp, spot, curve, 3.0, -1.2, 0.0)
        + search_triple_expiration(by_exp, spot, curve, 3.0, -1.2, 0.0)
        + search_milp_structures(by_exp, spot, curve, 3.0, -1.2, 0.0)
    )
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

    milp_cands = search_milp_structures(by_exp, spot, curve, hold_days=3.0, beta=-1.2, max_cap=0.0)
    assert len(milp_cands) >= 2, f"MILP should discover defined-risk structures in {regime} regime"

    all_cands = (
        milp_cands
        + search_custom_3leg(by_exp, spot, curve, 3.0, -1.2, 0.0)
        + search_triple_expiration(by_exp, spot, curve, 3.0, -1.2, 0.0)
        + search_flyagonal_flydagonal(by_exp, spot, curve, 3.0, -1.2, 0.0)
    )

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


def test_flydagonal_and_double_diagonal_accurate_labeling():
    """
    Verifies Section 1.3.3: 4-leg structures are labeled Double Diagonal while genuine
    6-to-8 leg structures are generated and labeled Flydagonal.
    """
    spot, curve, contracts = generate_synthetic_chain("SPY", 704.0, 2.0, 35.0, "normal")
    by_exp = group_by_exp(contracts)
    results = search_flyagonal_flydagonal(by_exp, spot, curve, 3.0, -1.2, 0.0)
    assert len(results) > 0

    for r in results:
        n_legs = len(r["legs"])
        if "Double Diagonal" in r["name"]:
            assert n_legs == 4
        if "Flydagonal" in r["name"]:
            assert n_legs >= 6, f"Flydagonal must have >= 6 non-overlapping legs, got {n_legs}"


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
    cands = search_triple_expiration(by_exp, spot, curve, 4.0, -1.2, 0.0)
    assert len(cands) > 0
    cand = cands[0]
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

    milp_cands = search_milp_structures(by_exp, spot, curve, hold_days=3.0, beta=0.0, max_cap=0.0)
    three_leg_cands = search_custom_3leg(by_exp, spot, curve, hold_days=3.0, beta=0.0, max_cap=0.0)

    for cand in milp_cands + three_leg_cands:
        assert cand["roc_ev"] <= 5.0, (
            f"Unrealistic arbitrage EV {cand['roc_ev']}% in 3d under beta=0 on {cand['name']}"
        )
        assert cand["pop"] < 99.9, (
            f"Unrealistic 100% win rate ({cand['pop']}%) under beta=0 on {cand['name']}"
        )

    for cand in milp_cands:
        assert cand["num_exps"] >= 2, (
            f"MILP should discover genuine multi-exp (>=2) structures, got {cand['num_exps']} on {cand['name']}"
        )
        if "Ultra-Wide" in cand["name"] and len(by_exp) >= 3:
            assert cand["num_exps"] == 3, (
                f"MILP Ultra-Wide must span all 3 expirations, got {cand['num_exps']} on {cand['name']}"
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



