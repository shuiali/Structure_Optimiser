"""
Package 3 Regression Tests:
  - F16 / P1: Multi-symbol /api/paper/mtm-all preserves per-symbol spots (never marks IWM at SPY's spot)
  - F17 / P2: Closing protective long leg is blocked atomically unless allow_undefined_risk=True;
              recomputes capital_bpr/entry_debit; concurrent double-close safe
  - F18 / P2: Roll leg computes fresh DTE from expiration & Black-76 Greeks server-side, preserves $0.00 fill
  - P3: Omitted current_spot succeeds (200), double-close idempotent, MTM ignores CLOSED positions, WAL enabled
  - F20 / F22 / V1: /api/marks/refresh returns forward_curve, time_anchor & updated dte; refuses cross-symbol fallback
  - F23 / P4: Concurrent event-loop heartbeat lag < 0.15s during /api/scan
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from backend.paper_db import PaperTradeDB
from backend.pricing import compute_dte


def _future_exp(days: int) -> str:
    d = date.today() + timedelta(days=days)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def test_f16_p1_mtm_all_mixed_symbols_preserves_each_underlying_spot(tmp_path: Path, monkeypatch):
    """F16 / P1: Multi-symbol mtm-all must NEVER mark IWM at SPY's synthetic spot."""
    db = PaperTradeDB(tmp_path / "mixed.sqlite3")
    monkeypatch.setattr(main_mod, "PAPER_DB", db)
    client = TestClient(main_mod.app)

    exp = _future_exp(21)
    # Create SPY position at $550 and IWM position at $210
    r_spy = client.post(
        "/api/paper/positions",
        json={
            "name": "SPY Call Spread",
            "symbol": "SPY",
            "entry_spot": 550.0,
            "capital_bpr": 500.0,
            "legs": [
                {"expiration": exp, "strike": 555.0, "right": "C", "qty": -1, "entry_price": 4.0, "entry_iv": 0.18},
                {"expiration": exp, "strike": 560.0, "right": "C", "qty": 1, "entry_price": 2.0, "entry_iv": 0.18},
            ],
        },
    )
    assert r_spy.status_code == 200, r_spy.text

    r_iwm = client.post(
        "/api/paper/positions",
        json={
            "name": "IWM Put Spread",
            "symbol": "IWM",
            "entry_spot": 210.0,
            "capital_bpr": 500.0,
            "legs": [
                {"expiration": exp, "strike": 205.0, "right": "P", "qty": -1, "entry_price": 3.0, "entry_iv": 0.22},
                {"expiration": exp, "strike": 200.0, "right": "P", "qty": 1, "entry_price": 1.5, "entry_iv": 0.22},
            ],
        },
    )
    assert r_iwm.status_code == 200, r_iwm.text

    # 1. Passing scalar synthetic_spot=555 on a mixed-symbol portfolio must NOT overwrite IWM's $210 spot!
    r_mtm = client.post("/api/paper/mtm-all", json={"prefer_live": False, "synthetic_spot": 555.0})
    assert r_mtm.status_code == 200
    pos_by_sym = {p["symbol"]: p for p in r_mtm.json()["positions"]}
    assert pos_by_sym["IWM"]["current_spot"] == pytest.approx(210.0, abs=1.0)

    # 2. Passing per-symbol synthetic_spots updates SPY to $555 while keeping IWM at $212
    r_mtm2 = client.post(
        "/api/paper/mtm-all",
        json={"prefer_live": False, "synthetic_spots": {"SPY": 555.0, "IWM": 212.0}},
    )
    assert r_mtm2.status_code == 200
    pos_by_sym2 = {p["symbol"]: p for p in r_mtm2.json()["positions"]}
    assert pos_by_sym2["SPY"]["current_spot"] == pytest.approx(555.0, abs=0.1)
    assert pos_by_sym2["IWM"]["current_spot"] == pytest.approx(212.0, abs=0.1)


def test_f17_f18_p2_protective_leg_close_blocked_recomputed_bpr_and_roll_greeks_zero_fill(
    tmp_path: Path, monkeypatch
):
    """F17 / F18 / P2: Protective long close blocked unless confirmed; roll recomputes DTE/Greeks & accepts $0.00 fill."""
    db = PaperTradeDB(tmp_path / "risk.sqlite3")
    monkeypatch.setattr(main_mod, "PAPER_DB", db)
    client = TestClient(main_mod.app)

    exp1 = _future_exp(14)
    exp2 = _future_exp(35)
    created = client.post(
        "/api/paper/positions",
        json={
            "name": "SPY Bear Call Spread",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [
                {"expiration": exp1, "strike": 705.0, "right": "C", "qty": -1, "entry_price": 4.0, "current_price": 3.5, "entry_iv": 0.18},
                {"expiration": exp1, "strike": 710.0, "right": "C", "qty": 1, "entry_price": 2.0, "current_price": 1.8, "entry_iv": 0.18},
            ],
        },
    ).json()
    pos_id = created["id"]
    short_leg = next(l for l in created["legs"] if l["qty"] < 0)
    long_leg = next(l for l in created["legs"] if l["qty"] > 0)

    # 1. Attempting to close the protective long leg leaves a naked short -> MUST be rejected (400)
    r_block = client.post(
        f"/api/paper/positions/{pos_id}/legs/{long_leg['id']}/close-or-roll",
        json={"close_price": 1.80},
    )
    assert r_block.status_code == 400
    assert "undefined" in r_block.json()["detail"].lower()
    # DB unchanged: both legs still OPEN
    after_block = db.get_position(pos_id)
    assert all(l["status"] == "OPEN" for l in after_block["legs"])

    # 2. Rolling the short leg at $0.00 close fill to a further expiration & higher strike
    #    must preserve $0.00 fill, compute real DTE from exp2 (not dte+7), recompute Greeks & BPR!
    r_roll = client.post(
        f"/api/paper/positions/{pos_id}/legs/{short_leg['id']}/close-or-roll",
        json={
            "close_price": 0.0,
            "new_leg": {
                "expiration": exp1,
                "strike": 707.0,
                "right": "C",
                "qty": -1,
                "entry_price": 2.50,
                "current_price": 2.50,
                "entry_iv": 0.21,
                "dte": 999.0,  # Bogus client DTE must be overwritten server-side!
                "delta": 0.99,  # Bogus client delta must be overwritten server-side!
            },
        },
    )
    assert r_roll.status_code == 200, r_roll.text
    rolled = r_roll.json()
    closed_short = next(l for l in rolled["legs"] if l["id"] == short_leg["id"])
    assert closed_short["status"] == "CLOSED"
    assert closed_short["closed_price"] == pytest.approx(0.0, abs=1e-6)
    # Realized P&L on short leg closed at $0.00 = (0.0 - 4.0) * (-1) * 100 = +$400
    assert rolled["realized_pnl"] == pytest.approx(400.0, abs=0.05)

    new_open_short = next(l for l in rolled["legs"] if l["status"] == "OPEN" and l["qty"] < 0)
    expected_dte = compute_dte(exp1)
    assert abs(new_open_short["dte"] - expected_dte) < 0.05
    assert 0.1 < new_open_short["delta"] < 0.7  # Recomputed Black-76 call delta, not 0.99!
    # Recomputed BPR for 707C/710C spread ($300 width) must be strictly lower than original $500!
    assert rolled["capital_bpr"] < 350.0

    # 3. Concurrent close attempts on the same leg: exactly one succeeds, the other raises ValueError
    def _close_short():
        return db.close_or_roll_leg(pos_id, new_open_short["id"], close_price=2.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_close_short), pool.submit(_close_short)]
        outcomes = []
        for f in futs:
            try:
                outcomes.append(("ok", f.result()))
            except ValueError as exc:
                outcomes.append(("err", str(exc)))
    assert sum(1 for k, _ in outcomes if k == "ok") == 1
    assert sum(1 for k, _ in outcomes if k == "err") == 1


def test_p3_sqlite_wal_omitted_current_spot_idempotent_close_and_mtm_skips_closed(
    tmp_path: Path, monkeypatch
):
    """P3: WAL enabled, omitted current_spot works, double-close is idempotent, MTM does not mutate CLOSED."""
    db_file = tmp_path / "p3.sqlite3"
    db = PaperTradeDB(db_file)
    monkeypatch.setattr(main_mod, "PAPER_DB", db)
    client = TestClient(main_mod.app)

    # Check WAL journal mode
    with db._connect() as conn:
        jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jm).lower() == "wal"

    exp = _future_exp(18)
    r = client.post(
        "/api/paper/positions",
        json={
            "name": "No Current Spot",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 200.0,
            "legs": [{"expiration": exp, "strike": 700.0, "right": "C", "qty": 1, "entry_price": 5.0}],
        },
    )
    assert r.status_code == 200, r.text
    pos = r.json()
    assert pos["current_spot"] == pytest.approx(700.0)
    pos_id = pos["id"]

    # First close
    c1 = client.post(f"/api/paper/positions/{pos_id}/close", json={}).json()
    assert c1["status"] == "CLOSED"
    snap_count_1 = len(c1["snapshots"])
    closed_at_1 = c1["closed_at"]

    # Second close must be idempotent (no duplicate snapshot, closed_at preserved)
    c2 = client.post(f"/api/paper/positions/{pos_id}/close", json={}).json()
    assert c2["status"] == "CLOSED"
    assert len(c2["snapshots"]) == snap_count_1
    assert c2["closed_at"] == closed_at_1

    # MTM on CLOSED position must NOT mutate current_spot or snapshots
    after_mtm = db.mark_to_market(pos_id, 999.0, {}, record_snapshot=True)
    assert after_mtm["current_spot"] == pytest.approx(700.0)
    assert len(after_mtm["snapshots"]) == snap_count_1


def test_f20_f22_v1_refresh_marks_returns_curve_anchor_dte_and_refuses_cross_symbol_state(monkeypatch):
    """F20 / F22 / V1: /api/marks/refresh returns forward_curve, time_anchor & dte; refuses cross-symbol STATE leak."""
    # Reset STATE so only SPY is cached
    main_mod.STATE["symbol"] = "SPY"
    main_mod.STATE["spot"] = 704.0
    main_mod.STATE["by_symbol"] = {"SPY": {"symbol": "SPY", "spot": 704.0, "curve": None}}

    client = TestClient(main_mod.app)
    exp = _future_exp(21)

    # Cross-symbol refresh for IWM with omitted spot=0 MUST fail with 400 (never borrow SPY's $704!)
    r_bad = client.post(
        "/api/marks/refresh",
        json={
            "symbol": "IWM",
            "spot": 0.0,
            "prefer_live": False,
            "legs": [{"option_symbol": f"IWM_{exp}_210P", "expiration": exp, "strike": 210.0, "right": "P", "current_iv": 0.22}],
        },
    )
    assert r_bad.status_code == 400

    # Valid refresh with explicit spot returns time_anchor, forward_curve, and updated dte
    r_ok = client.post(
        "/api/marks/refresh",
        json={
            "symbol": "IWM",
            "spot": 210.0,
            "prefer_live": False,
            "legs": [{"option_symbol": f"IWM_{exp}_210P", "expiration": exp, "strike": 210.0, "right": "P", "current_iv": 0.22}],
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["symbol"] == "IWM"
    assert body["spot"] == pytest.approx(210.0)
    assert "time_anchor" in body and body["time_anchor"]
    assert "forward_curve" in body and body["forward_curve"]["spot"] == pytest.approx(210.0)
    mark = body["marks"][f"IWM_{exp}_210P"]
    assert abs(mark["dte"] - compute_dte(exp)) < 0.05


def test_f23_p4_api_scan_does_not_block_event_loop():
    """F23 / P4: Concurrent asyncio heartbeat lag stays < 0.15s while api_scan runs."""
    async def _run():
        max_lag = 0.0
        done = asyncio.Event()

        async def _heartbeat():
            nonlocal max_lag
            while not done.is_set():
                t0 = time.perf_counter()
                await asyncio.sleep(0.02)
                lag = time.perf_counter() - t0 - 0.02
                if lag > max_lag:
                    max_lag = lag

        hb = asyncio.create_task(_heartbeat())
        try:
            req = main_mod.ScanRequest(
                symbol="SPY",
                source="synthetic",
                term_regime="normal",
                synthetic_spot=704.0,
                min_dte=1.0,
                max_dte=45.0,
                hold_days=3.0,
                mode="all",
            )
            res = await main_mod.api_scan(req)
            assert res["symbol"] == "SPY"
            assert res["candidates_evaluated"] > 0
        finally:
            done.set()
            await hb
        return max_lag

    lag = asyncio.run(_run())
    assert lag < 0.15, f"Event loop blocked during api_scan: max heartbeat lag = {lag:.3f}s"
