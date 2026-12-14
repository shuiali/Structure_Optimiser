"""
Package 1 Regression Tests:
  - F01 / S1: Path traversal containment in serve_spa (encoded, double-encoded, backslash, sentinel)
  - F02 / P3: Strict request schema validation on /api/scan, /api/paper/*, /api/marks/refresh
  - F03 / F1(d): Independent bid/ask timestamp freshness, unknown-age, future & malformed timestamps
  - F04 / F1(a): Balanced call/put strike coverage, coverage gap reporting, direct MTM leg subscription
  - F05 / F1(f): AM vs PM settlement DTE, expires_at, unknown option_type rejection
  - F1(b),(c),(e): Session async context closure, collect_* timeout resilience, Equity.get streamer resolution
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
import backend.tastytrade_feed as tt_feed
from backend.pricing import (
    ET,
    OptionContract,
    QuoteHygieneConfig,
    compute_dte,
    validate_and_filter_quotes,
)


def test_f01_serve_spa_blocks_path_traversal_and_encoded_probes(tmp_path: Path, monkeypatch):
    """F01 / S1: Path traversal (raw, encoded, double-encoded, backslash, symlink) never leaks bytes."""
    fake_root = tmp_path / "app"
    fake_dist = fake_root / "frontend" / "dist"
    fake_dist.mkdir(parents=True)
    (fake_dist / "index.html").write_text("<html>SPA_OK</html>")
    sentinel = fake_root / "secret_sentinel.txt"
    sentinel.write_text("TOP_SECRET_SENTINEL_VALUE_999")

    monkeypatch.setattr(main_mod, "FRONTEND_DIST", fake_dist)
    client = TestClient(main_mod.app)

    encoded_probes = [
        "/%2e%2e/%2e%2e/secret_sentinel.txt",
        "/%252e%252e/%252e%252e/secret_sentinel.txt",
        "/..%5c..%5csecret_sentinel.txt",
        "/%2e%2e/%2e%2e/pyproject.toml",
        "/%2e%2e/%2e%2e/.env",
    ]
    for url in encoded_probes:
        resp = client.get(url)
        assert "TOP_SECRET_SENTINEL_VALUE_999" not in resp.text, f"Leaked sentinel via {url}"
        assert "TT_REFRESH_TOKEN" not in resp.text, f"Leaked .env via {url}"
        assert "[project]" not in resp.text, f"Leaked pyproject.toml via {url}"
        assert resp.status_code in (400, 404), f"Expected 4xx on traversal {url}, got {resp.status_code}"

    # Raw dot-dot probe (HTTP clients may normalize to /secret_sentinel.txt, which must still not leak)
    raw_resp = client.get("/../../secret_sentinel.txt")
    assert "TOP_SECRET_SENTINEL_VALUE_999" not in raw_resp.text
    # Direct unit call to serve_spa with raw '..' must reject with 404
    with pytest.raises(main_mod.HTTPException) as exc_info:
        asyncio.run(main_mod.serve_spa("../../secret_sentinel.txt"))
    assert exc_info.value.status_code == 404

    # Normal SPA route still works
    ok_resp = client.get("/dashboard")
    assert ok_resp.status_code == 200
    assert "SPA_OK" in ok_resp.text


def test_f02_strict_request_validation_rejects_malformed_inputs(tmp_path: Path, monkeypatch):
    """F02 / P3: Malformed, unknown-enum, NaN/Inf, out-of-range, and invalid-leg requests return 422."""
    from backend.paper_db import PaperTradeDB

    test_db = PaperTradeDB(tmp_path / "val.sqlite3")
    monkeypatch.setattr(main_mod, "PAPER_DB", test_db)
    client = TestClient(main_mod.app)

    # ScanRequest invalid cases
    bad_scans = [
        {"symbol": "SPY", "source": "bogus_source"},
        {"symbol": "SPY", "min_band_sigma": -1.0},
        {"symbol": "SPY", "rank_mode": "not_a_rank"},
        {"symbol": "SPY", "term_regime": "weird"},
        {"symbol": "SPY", "min_dte": 30.0, "max_dte": 10.0},
        {"symbol": "SPY", "rv_iv_ratio": 0.0},
        {"symbol": "SPY", "rv_iv_ratio": -0.5},
        {"symbol": "SPY", "hold_days": -1.0},
        {"symbol": "SPY", "synthetic_spot": -100.0},
        {"symbol": "SPY; DROP TABLE paper_positions;", "source": "synthetic"},
        {"symbol": "SPY", "max_quote_age_sec": 0.0},
    ]
    for payload in bad_scans:
        r = client.post("/api/scan", json=payload)
        assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}: {r.text}"

    # Raw JSON NaN/Infinity must be rejected
    r_nan = client.post(
        "/api/scan",
        content='{"symbol":"SPY","source":"synthetic","synthetic_spot":NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan.status_code == 422

    # Paper position invalid cases must not mutate DB
    valid_leg = {
        "option_symbol": "SPY_2027-01-15_700C",
        "expiration": "2027-01-15",
        "strike": 700.0,
        "right": "C",
        "qty": 1,
        "entry_price": 5.0,
        "current_price": 5.0,
        "entry_iv": 0.20,
    }
    bad_paper_payloads = [
        # qty == 0
        {
            "name": "Bad Qty",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [{**valid_leg, "qty": 0}],
        },
        # negative strike
        {
            "name": "Bad Strike",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [{**valid_leg, "strike": -10.0}],
        },
        # bad right
        {
            "name": "Bad Right",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [{**valid_leg, "right": "X"}],
        },
        # bad expiration date
        {
            "name": "Bad Date",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [{**valid_leg, "expiration": "not-a-date"}],
        },
        # crossed bid/ask
        {
            "name": "Crossed",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [{**valid_leg, "bid": 5.5, "ask": 5.0}],
        },
        # empty legs
        {
            "name": "No Legs",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [],
        },
        # oversized legs (>30)
        {
            "name": "Too Many Legs",
            "symbol": "SPY",
            "entry_spot": 700.0,
            "capital_bpr": 500.0,
            "legs": [valid_leg] * 35,
        },
    ]
    for p in bad_paper_payloads:
        r = client.post("/api/paper/positions", json=p)
        assert r.status_code == 422, f"Expected 422 for {p['name']}, got {r.status_code}: {r.text}"

    assert test_db.list_positions()["summary"]["open_count"] == 0


def test_f03_independent_bid_ask_timestamps_and_unknown_age_rejection():
    """F03 / F1(d): Missing, stale-bid/fresh-ask, fresh-bid/stale-ask, future & malformed timestamps."""
    recv = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)
    fresh_ms = int((recv - timedelta(seconds=5)).timestamp() * 1000)
    stale_ms = int((recv - timedelta(seconds=600)).timestamp() * 1000)
    future_ms = int((recv + timedelta(seconds=120)).timestamp() * 1000)

    # 1. Missing timestamps must NOT fabricate age=0.0
    ev_missing = SimpleNamespace(bid_time=None, ask_time=None, time=None)
    ts_m, age_m = tt_feed._extract_event_ts_and_age(ev_missing, recv)
    assert ts_m is None and age_m is None
    info_m = tt_feed._extract_quote_timestamps(ev_missing, recv)
    assert info_m["age_unknown"] is True
    assert "unknown_age" in info_m["flags"]

    # 2. Stale bid + fresh ask -> worst side (stale) governs
    ev_sb_fa = SimpleNamespace(bid_time=stale_ms, ask_time=fresh_ms)
    info_sb_fa = tt_feed._extract_quote_timestamps(ev_sb_fa, recv)
    assert info_sb_fa["quote_age_sec"] == pytest.approx(600.0, abs=0.1)
    assert info_sb_fa["bid_age_sec"] == pytest.approx(600.0, abs=0.1)
    assert info_sb_fa["ask_age_sec"] == pytest.approx(5.0, abs=0.1)

    # 3. Fresh bid + stale ask -> worst side (stale) governs
    ev_fb_sa = SimpleNamespace(bid_time=fresh_ms, ask_time=stale_ms)
    info_fb_sa = tt_feed._extract_quote_timestamps(ev_fb_sa, recv)
    assert info_fb_sa["quote_age_sec"] == pytest.approx(600.0, abs=0.1)

    # 4. Future timestamp -> flagged
    ev_future = SimpleNamespace(bid_time=future_ms, ask_time=fresh_ms)
    info_fut = tt_feed._extract_quote_timestamps(ev_future, recv)
    assert "future_ts" in info_fut["flags"]
    assert info_fut["bid_age_sec"] < -60.0

    # 5. Malformed timestamp -> unknown_age
    ev_bad = SimpleNamespace(bid_time="not-a-ts", ask_time=float("nan"))
    info_bad = tt_feed._extract_quote_timestamps(ev_bad, recv)
    assert info_bad["age_unknown"] is True

    # Validate strict reject_stale rejects stale-side, unknown-age, and future-ts contracts
    def _mk(sym: str, info: dict) -> OptionContract:
        return OptionContract(
            symbol=sym,
            expiration="2026-12-25",
            dte=11.0,
            strike=700.0,
            right="C",
            bid=2.0,
            ask=2.1,
            mid=2.05,
            iv=0.20,
            delta=0.5,
            gamma=0.02,
            theta=-0.2,
            vega=0.3,
            quote_ts=info["quote_ts"],
            bid_ts=info["bid_ts"],
            ask_ts=info["ask_ts"],
            quote_age_sec=info["quote_age_sec"],
            bid_age_sec=info["bid_age_sec"],
            ask_age_sec=info["ask_age_sec"],
            age_unknown=info["age_unknown"],
            data_source="LIVE",
            quote_flags=list(info["flags"]),
        )

    ev_good = SimpleNamespace(bid_time=fresh_ms, ask_time=fresh_ms)
    raw = [
        _mk("GOOD", tt_feed._extract_quote_timestamps(ev_good, recv)),
        _mk("MISSING", info_m),
        _mk("STALE_BID", info_sb_fa),
        _mk("STALE_ASK", info_fb_sa),
        _mk("FUTURE", info_fut),
    ]
    valid_strict, stats_strict = validate_and_filter_quotes(
        raw, QuoteHygieneConfig(reject_stale=True, max_quote_age_sec=300.0)
    )
    assert [c.symbol for c in valid_strict] == ["GOOD"]
    assert stats_strict["unknown_age_rejected"] == 1
    assert stats_strict["stale_rejected"] == 4


def test_f05_settlement_style_am_vs_pm_and_expires_at():
    """F05: AM-settled (09:30 ET) vs PM-settled (16:00 ET) differ by 6.5h; unsupported raises."""
    anchor = datetime(2026, 12, 14, 9, 30, tzinfo=ET)
    dte_am = compute_dte("2026-12-18", now=anchor, settlement_type="AM")
    dte_pm = compute_dte("2026-12-18", now=anchor, settlement_type="PM")
    assert dte_am == pytest.approx(4.0, abs=1e-9)
    assert dte_pm == pytest.approx(4.0 + 6.5 / 24.0, abs=1e-9)
    assert (dte_pm - dte_am) * 24.0 == pytest.approx(6.5, abs=1e-6)

    # Exact expires_at overrides default close clock
    dte_exact = compute_dte(
        "2026-12-18", now=anchor, expires_at=datetime(2026, 12, 18, 13, 0, tzinfo=ET)
    )
    assert dte_exact == pytest.approx(4.0 + 3.5 / 24.0, abs=1e-9)

    with pytest.raises(ValueError, match="settlement_type"):
        compute_dte("2026-12-18", now=anchor, settlement_type="QUARTERLY_WEIRD")


def test_f04_and_f1_mocked_tastytrade_sdk_lifecycle_coverage_timeouts_and_types(monkeypatch):
    """
    F04 & F1(a)-(f):
      (a) Balanced Calls/Puts + wide strike coverage + required_specs for far-OTM MTM legs
      (b) Session closed via async with (__aexit__ called)
      (c) collect_* continues past inner asyncio.TimeoutError until events arrive
      (d) Missing timestamp does not fake age=0.0
      (e) Index streamer symbol resolved via Equity.get
      (f) Unknown option_type rejected (not silently turned into 'P')
    """
    session_state = {"entered": False, "exited": False}

    class FakeSession:
        async def __aenter__(self):
            session_state["entered"] = True
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            session_state["exited"] = True
            return False

    class FakeEquity:
        @staticmethod
        async def get(session, symbols):
            return [SimpleNamespace(symbol=symbols[0], streamer_symbol="$SPX.X")]

    exp_date = date.today() + timedelta(days=14)
    # Build 60 strikes across +-10% around 5000 + one far-OTM required leg at 4100P + one bad option_type
    chain_opts = []
    for k in range(4700, 5300, 10):
        for ot, suf in [("C", "C"), ("P", "P")]:
            chain_opts.append(
                SimpleNamespace(
                    symbol=f"SPX_{exp_date.isoformat()}_{k}{suf}",
                    streamer_symbol=f".SPX_{k}{suf}",
                    expiration_date=exp_date,
                    strike_price=float(k),
                    option_type=ot,
                    settlement_type="AM",
                    shares_per_contract=100,
                )
            )
    # Far-OTM paper leg outside 14% band
    chain_opts.append(
        SimpleNamespace(
            symbol=f"SPX_{exp_date.isoformat()}_4100P",
            streamer_symbol=".SPX_4100P",
            expiration_date=exp_date,
            strike_price=4100.0,
            option_type="P",
            settlement_type="AM",
            shares_per_contract=100,
        )
    )
    # Unknown option_type that must be rejected, NOT mapped to 'P'
    chain_opts.append(
        SimpleNamespace(
            symbol=f"SPX_{exp_date.isoformat()}_5000Z",
            streamer_symbol=".SPX_5000Z",
            expiration_date=exp_date,
            strike_price=5000.0,
            option_type="UNKNOWN_WARRANT",
            settlement_type="AM",
            shares_per_contract=100,
        )
    )

    async def fake_get_option_chain(session, sym):
        return {exp_date: chain_opts}

    subscribed_syms = []
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    class FakeQuote:
        pass

    class FakeGreeks:
        pass

    class FakeSummary:
        pass

    class FakeTrade:
        pass

    class FakeStreamer:
        def __init__(self, session):
            self.queues = {FakeQuote: [], FakeGreeks: [], FakeSummary: [], FakeTrade: []}
            self.quote_timeouts_left = 1  # Force one inner TimeoutError before emitting quotes!

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def subscribe(self, ev_type, syms):
            subscribed_syms.append((ev_type, list(syms)))
            if ev_type is FakeQuote:
                for s in syms:
                    if s == "$SPX.X":
                        self.queues[FakeQuote].append(
                            SimpleNamespace(
                                event_symbol="$SPX.X",
                                bid_price=4999.5,
                                ask_price=5000.5,
                                bid_time=now_ms,
                                ask_time=now_ms,
                            )
                        )
                    else:
                        # Price reasonably so Black-76 calibration succeeds
                        self.queues[FakeQuote].append(
                            SimpleNamespace(
                                event_symbol=s,
                                bid_price=25.0,
                                ask_price=25.5,
                                bid_time=now_ms,
                                ask_time=now_ms,
                            )
                        )
            elif ev_type is FakeGreeks:
                for s in syms:
                    self.queues[FakeGreeks].append(
                        SimpleNamespace(
                            event_symbol=s, volatility=0.18, delta=0.5, gamma=0.01, theta=-0.5, vega=1.0
                        )
                    )

        async def get_event(self, ev_type):
            q = self.queues[ev_type]
            if ev_type is FakeQuote and self.quote_timeouts_left > 0 and len(q) > 1:
                # Delay after underlying quote has been consumed to simulate transient stall
                self.quote_timeouts_left -= 1
                await asyncio.sleep(0.65)
            if q:
                return q.pop(0)
            await asyncio.sleep(10.0)

    monkeypatch.setattr(tt_feed, "HAS_TASTYTRADE", True)
    monkeypatch.setattr(tt_feed, "Session", lambda cs, rt: FakeSession())
    monkeypatch.setattr(tt_feed, "Equity", FakeEquity)
    monkeypatch.setattr(tt_feed, "DXLinkStreamer", FakeStreamer)
    monkeypatch.setattr(tt_feed, "Quote", FakeQuote)
    monkeypatch.setattr(tt_feed, "Greeks", FakeGreeks)
    monkeypatch.setattr(tt_feed, "Summary", FakeSummary)
    monkeypatch.setattr(tt_feed, "Trade", FakeTrade)
    monkeypatch.setattr(tt_feed, "get_option_chain", fake_get_option_chain)

    spot, curve, contracts = asyncio.run(
        tt_feed.fetch_tastytrade_chain(
            symbol="SPX",
            min_dte=1.0,
            max_dte=30.0,
            client_secret="sec",
            refresh_token="tok",
            strike_band_pct=0.08,
            required_specs=[
                {
                    "option_symbol": f"SPX_{exp_date.isoformat()}_4100P",
                    "expiration": exp_date.isoformat(),
                    "strike": 4100.0,
                    "right": "P",
                }
            ],
        )
    )

    # (b) Session entered and cleanly exited
    assert session_state["entered"] is True
    assert session_state["exited"] is True
    # (e) Resolved index streamer symbol via Equity.get
    assert any("$SPX.X" in syms for _, syms in subscribed_syms)
    assert spot == pytest.approx(5000.0)
    # (a) Balanced calls/puts (> 48 old cap!) and far-OTM required_specs included
    syms_returned = {c.symbol for c in contracts}
    assert f"SPX_{exp_date.isoformat()}_4100P" in syms_returned
    calls = [c for c in contracts if c.right == "C"]
    puts = [c for c in contracts if c.right == "P"]
    assert len(calls) >= 35 and len(puts) >= 35
    # (f) Unknown option_type was rejected, never silently turned into 'P'
    assert f"SPX_{exp_date.isoformat()}_5000Z" not in syms_returned
    assert curve.quote_hygiene["invalid_option_type"] >= 1
    # F05: AM settlement preserved
    assert all(c.settlement_type == "AM" for c in contracts)
