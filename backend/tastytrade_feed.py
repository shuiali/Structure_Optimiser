"""
Live Tastytrade OAuth2 + DXLink Streamer Feed (tastytrade SDK v12/v13+).

Features:
  - OAuth2 authentication via TT_CLIENT_SECRET / TT_REFRESH_TOKEN env vars or session-only UI input
    (never logs or persists secrets to disk)
  - Subscribes to DXLink Quote, Greeks, Summary (real Open Interest & prev-day volume), and Trade
  - Calibrates fetched live contracts through Implied-Forward Black-76 to extract true forwards & dividends
  - Live Mark-to-Market refresh endpoint support for active structures and saved paper trades
  - Automatic graceful fallback to Synthetic surface when offline or unconfigured
"""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Tuple

from .pricing import (
    RISK_FREE_RATE,
    ForwardCurve,
    OptionContract,
    QuoteHygieneConfig,
    calibrate_chain_black76,
    classify_data_source,
    compute_dte,
    market_anchor,
    validate_and_filter_quotes,
)
from .synthetic_feed import (
    DEFAULT_TICKER_SPOTS,
    generate_synthetic_chain,
    reprice_contracts_synthetically,
)

try:
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Greeks, Quote, Summary, Trade
    from tastytrade.instruments import get_option_chain

    HAS_TASTYTRADE = True
except Exception:
    HAS_TASTYTRADE = False


def resolve_tt_credentials(
    client_secret: str = "", refresh_token: str = ""
) -> Tuple[str, str]:
    """Resolves credentials from session-only request inputs first, then environment variables."""
    cs = (client_secret or "").strip() or os.environ.get("TT_CLIENT_SECRET", "").strip()
    rt = (refresh_token or "").strip() or os.environ.get("TT_REFRESH_TOKEN", "").strip()
    return cs, rt


def _normalize_underlying_streamer_symbol(symbol: str) -> str:
    sym = symbol.strip().upper()
    if sym in ("SPX", "NDX", "RUT", "VIX"):
        return sym
    return sym


async def _create_tt_session(client_secret: str, refresh_token: str) -> "Session":
    if not HAS_TASTYTRADE:
        raise RuntimeError("tastytrade SDK is not installed.")
    if not client_secret or not refresh_token:
        raise RuntimeError(
            "Missing Tastytrade OAuth2 credentials (TT_CLIENT_SECRET / TT_REFRESH_TOKEN)."
        )
    # Handle sync or async Session constructor across SDK versions
    res = Session(client_secret, refresh_token)
    if inspect.isawaitable(res):
        res = await res
    return res


def _extract_event_ts_and_age(ev: object, recv_utc: datetime) -> Tuple[str, float]:
    """Extracts event timestamp (ISO UTC) and age in seconds relative to recv_utc."""
    candidates = [
        getattr(ev, "bid_time", None),
        getattr(ev, "ask_time", None),
        getattr(ev, "time", None),
    ]
    ev_dt: Optional[datetime] = None
    for raw in candidates:
        if raw is None or raw == 0:
            continue
        if isinstance(raw, datetime):
            ev_dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
            break
        if isinstance(raw, (int, float)) and raw > 0:
            sec = raw / 1000.0 if raw > 1e11 else float(raw)
            try:
                ev_dt = datetime.fromtimestamp(sec, tz=timezone.utc)
                break
            except (OverflowError, OSError, ValueError):
                continue
    if ev_dt is None:
        return recv_utc.isoformat(), 0.0
    age = max(0.0, (recv_utc - ev_dt).total_seconds())
    return ev_dt.astimezone(timezone.utc).isoformat(), age


async def fetch_tastytrade_chain(
    symbol: str,
    min_dte: float,
    max_dte: float,
    client_secret: str = "",
    refresh_token: str = "",
    strike_band_pct: float = 0.14,
    r: float = RISK_FREE_RATE,
    hygiene_config: Optional[QuoteHygieneConfig] = None,
) -> Tuple[float, ForwardCurve, List[OptionContract]]:
    """
    Connects to Tastytrade OAuth2 + DXLinkStreamer, subscribes to Quote, Greeks, Summary & Trade,
    enforces quote hygiene, and calibrates the live chain with Implied-Forward Black-76.
    """
    cs, rt = resolve_tt_credentials(client_secret, refresh_token)
    session = await _create_tt_session(cs, rt)
    sym = symbol.strip().upper()

    if inspect.iscoroutinefunction(get_option_chain):
        chain_map = await get_option_chain(session, sym)
    else:
        chain_map = get_option_chain(session, sym)

    today = market_anchor().date()
    valid_exps: List[Tuple[date, float]] = []
    for exp_date in sorted(chain_map.keys()):
        dte_f = compute_dte(exp_date)
        if dte_f < 0.02:
            continue
        if min_dte <= dte_f <= max_dte:
            valid_exps.append((exp_date, dte_f))

    if not valid_exps:
        raise RuntimeError(
            f"No live expirations found for {sym} between {min_dte:g} and {max_dte:g} DTE."
        )

    spot = 0.0
    und_ts_iso = datetime.now(timezone.utc).isoformat()
    und_stream_sym = _normalize_underlying_streamer_symbol(sym)

    async with DXLinkStreamer(session) as streamer:
        await streamer.subscribe(Quote, [und_stream_sym])
        await streamer.subscribe(Trade, [und_stream_sym])
        t0 = time.monotonic()
        while time.monotonic() - t0 < 4.0 and spot <= 0:
            try:
                q = await asyncio.wait_for(streamer.get_event(Quote), timeout=1.0)
                if getattr(q, "event_symbol", "") == und_stream_sym:
                    b = float(q.bid_price or 0)
                    a = float(q.ask_price or 0)
                    if b > 0 and a > 0:
                        spot = 0.5 * (b + a)
                        und_ts_iso, _ = _extract_event_ts_and_age(q, datetime.now(timezone.utc))
                        break
            except asyncio.TimeoutError:
                try:
                    tr = await asyncio.wait_for(streamer.get_event(Trade), timeout=0.6)
                    if getattr(tr, "event_symbol", "") == und_stream_sym and getattr(tr, "price", None):
                        spot = float(tr.price)
                        und_ts_iso, _ = _extract_event_ts_and_age(tr, datetime.now(timezone.utc))
                        break
                except asyncio.TimeoutError:
                    break

        if spot <= 0:
            raise RuntimeError(f"Could not retrieve live DXLink spot quote for {sym}.")

        low_k = spot * (1.0 - strike_band_pct)
        high_k = spot * (1.0 + strike_band_pct)

        meta_by_stream: Dict[str, Tuple[object, float]] = {}
        stream_symbols: List[str] = []

        # Evenly sample if user sets a huge DTE range with >18 expirations so streaming stays < 5s
        exp_subset = valid_exps
        if len(exp_subset) > 16:
            idxs = sorted(list(set(int(round(i * (len(exp_subset) - 1) / 15)) for i in range(16))))
            exp_subset = [exp_subset[i] for i in idxs]

        per_exp_cap = 48 if len(exp_subset) <= 10 else 36
        for exp_date, dte in exp_subset:
            opts = chain_map[exp_date]
            in_band = [o for o in opts if low_k <= float(o.strike_price) <= high_k]
            in_band.sort(key=lambda o: abs(float(o.strike_price) - spot))
            for o in in_band[:per_exp_cap]:
                ssym = o.streamer_symbol
                meta_by_stream[ssym] = (o, dte)
                stream_symbols.append(ssym)

        if not stream_symbols:
            raise RuntimeError(f"No option contracts within +/-{strike_band_pct*100:.0f}% of spot ${spot:.2f}.")

        await streamer.subscribe(Quote, stream_symbols)
        await streamer.subscribe(Greeks, stream_symbols)
        await streamer.subscribe(Summary, stream_symbols)
        await streamer.subscribe(Trade, stream_symbols)

        quotes_map: Dict[str, Tuple[float, float, str, float]] = {}
        greeks_map: Dict[str, Tuple[float, float, float, float, float]] = {}
        summary_map: Dict[str, Tuple[int, int]] = {}
        trade_vol_map: Dict[str, int] = {}

        n_target = len(stream_symbols)

        async def collect_quotes() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(quotes_map) < n_target * 0.90:
                try:
                    ev = await asyncio.wait_for(streamer.get_event(Quote), timeout=0.55)
                    esym = getattr(ev, "event_symbol", "")
                    if esym in meta_by_stream:
                        b = float(ev.bid_price) if ev.bid_price is not None else 0.0
                        a = float(ev.ask_price) if ev.ask_price is not None else 0.0
                        q_ts_iso, q_age = _extract_event_ts_and_age(ev, datetime.now(timezone.utc))
                        quotes_map[esym] = (b, a, q_ts_iso, q_age)
                except asyncio.TimeoutError:
                    break

        async def collect_greeks() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(greeks_map) < n_target * 0.90:
                try:
                    ev = await asyncio.wait_for(streamer.get_event(Greeks), timeout=0.55)
                    esym = getattr(ev, "event_symbol", "")
                    if esym in meta_by_stream:
                        iv = float(ev.volatility or 0)
                        if iv > 0:
                            greeks_map[esym] = (
                                iv,
                                float(ev.delta or 0),
                                float(ev.gamma or 0),
                                float(ev.theta or 0),
                                float(ev.vega or 0),
                            )
                except asyncio.TimeoutError:
                    break

        async def collect_summary() -> None:
            deadline = time.monotonic() + 4.5
            while time.monotonic() < deadline and len(summary_map) < n_target * 0.85:
                try:
                    ev = await asyncio.wait_for(streamer.get_event(Summary), timeout=0.50)
                    esym = getattr(ev, "event_symbol", "")
                    if esym in meta_by_stream:
                        oi = int(getattr(ev, "open_interest", 0) or 0)
                        pvol = int(float(getattr(ev, "prev_day_volume", 0) or 0))
                        summary_map[esym] = (oi, pvol)
                except asyncio.TimeoutError:
                    break

        async def collect_trades() -> None:
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline and len(trade_vol_map) < n_target * 0.70:
                try:
                    ev = await asyncio.wait_for(streamer.get_event(Trade), timeout=0.45)
                    esym = getattr(ev, "event_symbol", "")
                    if esym in meta_by_stream:
                        dvol = int(float(getattr(ev, "day_volume", 0) or 0))
                        trade_vol_map[esym] = dvol
                except asyncio.TimeoutError:
                    break

        await asyncio.gather(collect_quotes(), collect_greeks(), collect_summary(), collect_trades())

    raw_contracts: List[OptionContract] = []
    for ssym, (o, dte) in meta_by_stream.items():
        if ssym not in quotes_map:
            continue
        bid, ask, q_ts_iso, q_age = quotes_map[ssym]
        mid = 0.5 * (bid + ask)
        iv_hint = greeks_map[ssym][0] if ssym in greeks_map else 0.20
        oi, prev_vol = summary_map.get(ssym, (0, 0))
        day_vol = trade_vol_map.get(ssym, prev_vol)
        opt_type_str = str(o.option_type).upper()
        right = "C" if (opt_type_str.endswith("C") or "CALL" in opt_type_str) else "P"

        raw_contracts.append(
            OptionContract(
                symbol=o.symbol,
                expiration=o.expiration_date.isoformat(),
                dte=float(dte),
                strike=float(o.strike_price),
                right=right,
                bid=round(bid, 2),
                ask=round(ask, 2),
                mid=round(mid, 4),
                iv=float(iv_hint),
                delta=0.0,
                gamma=0.0,
                theta=0.0,
                vega=0.0,
                oi=int(oi),
                volume=int(day_vol),
                quote_ts=q_ts_iso,
                underlying_ts=und_ts_iso,
                quote_age_sec=round(q_age, 3),
                data_source="LIVE",
                one_sided=(bid == 0.0),
            )
        )

    cfg = hygiene_config or QuoteHygieneConfig(min_ask=0.02)
    valid_contracts, hygiene_stats = validate_and_filter_quotes(raw_contracts, cfg)
    if not valid_contracts:
        raise RuntimeError(
            f"DXLink returned 0 valid option contracts for {sym} "
            f"(raw={hygiene_stats['total_raw']}, rejected={hygiene_stats['rejected_total']})."
        )

    curve, calibrated = calibrate_chain_black76(spot, valid_contracts, r=r, today_ref=today)
    curve.quote_hygiene = hygiene_stats
    return spot, curve, calibrated


async def load_chain_with_fallback(
    symbol: str,
    source: str,
    min_dte: float,
    max_dte: float,
    synthetic_spot: float = 0.0,
    term_regime: str = "normal",
    dividend_amount: Optional[float] = None,
    client_secret: str = "",
    refresh_token: str = "",
    allow_fallback: bool = True,
    live_only: bool = False,
    hygiene_config: Optional[QuoteHygieneConfig] = None,
) -> Tuple[float, ForwardCurve, List[OptionContract], str, Optional[str]]:
    """
    Loads either Live Tastytrade DXLink or Synthetic Surface.
    When live_only=True, fails closed whenever live Tastytrade cannot be fetched.
    When source == 'tastytrade' and offline/unauthenticated, falls back automatically to Synthetic
    if allow_fallback=True and live_only=False.
    Returns (spot, curve, contracts, effective_source, fallback_warning).
    """
    sym = (symbol or "SPY").strip().upper()
    if live_only:
        allow_fallback = False
        if source != "tastytrade":
            raise RuntimeError(
                "Strict live_only mode requires source='tastytrade'; synthetic fallback is disabled."
            )

    if source == "tastytrade":
        try:
            spot, curve, contracts = await fetch_tastytrade_chain(
                sym,
                min_dte,
                max_dte,
                client_secret,
                refresh_token,
                hygiene_config=hygiene_config,
            )
            agg_src = classify_data_source([c.data_source for c in contracts])
            eff_src = "tastytrade" if agg_src == "LIVE" else agg_src.lower()
            return spot, curve, contracts, eff_src, None
        except Exception as exc:
            if not allow_fallback:
                raise
            fallback_spot = synthetic_spot if synthetic_spot > 0 else DEFAULT_TICKER_SPOTS.get(sym, 500.0)
            spot, curve, contracts = generate_synthetic_chain(
                sym,
                fallback_spot,
                min_dte,
                max_dte,
                term_regime,
                dividend_amount=dividend_amount,
                hygiene_config=hygiene_config,
            )
            warn = f"Live DXLink unavailable ({exc}); switched to Synthetic surface."
            return spot, curve, contracts, "synthetic", warn

    spot_in = synthetic_spot if synthetic_spot > 0 else DEFAULT_TICKER_SPOTS.get(sym, 704.0)
    spot, curve, contracts = generate_synthetic_chain(
        sym,
        spot_in,
        min_dte,
        max_dte,
        term_regime,
        dividend_amount=dividend_amount,
        hygiene_config=hygiene_config,
    )
    return spot, curve, contracts, "synthetic", None


async def fetch_live_or_synthetic_marks(
    symbol: str,
    option_specs: List[dict],
    fallback_spot: float,
    prefer_live: bool = True,
    client_secret: str = "",
    refresh_token: str = "",
    live_only: bool = False,
    allow_fallback: bool = True,
) -> Tuple[float, Dict[str, dict], str]:
    """
    Streaming Mark-to-Market fetcher for active positions and saved paper trades.
    Tracks per-leg provenance (LIVE | SYNTHETIC) and tags aggregate data_source as
    LIVE, SYNTHETIC, or MIXED if any leg fell back to synthetic while others are live.
    In strict live_only=True mode, fails closed instead of falling back to synthetic.
    """
    sym = (symbol or "SPY").strip().upper()
    cs, rt = resolve_tt_credentials(client_secret, refresh_token)
    if live_only:
        allow_fallback = False

    if prefer_live or live_only:
        if live_only and (not HAS_TASTYTRADE or not cs or not rt):
            raise RuntimeError(
                "Strict live_only mode failed: Tastytrade SDK or OAuth2 credentials unavailable."
            )
        if HAS_TASTYTRADE and cs and rt and option_specs:
            try:
                exps = [date.fromisoformat(s["expiration"]) for s in option_specs if s.get("expiration")]
                today = market_anchor().date()
                min_d = max(0.0, float(min((e - today).days for e in exps) - 1)) if exps else 0.0
                max_d = max(7.0, float(max((e - today).days for e in exps) + 2)) if exps else 60.0
                spot, _, contracts = await fetch_tastytrade_chain(
                    sym, min_d, max_d, cs, rt, strike_band_pct=0.25
                )
                by_sym = {c.symbol: c for c in contracts}
                by_key = {(c.expiration, round(c.strike, 2), c.right): c for c in contracts}

                marks: Dict[str, dict] = {}
                for spec in option_specs:
                    osym = spec["option_symbol"]
                    match = by_sym.get(osym) or by_key.get(
                        (spec["expiration"], round(float(spec["strike"]), 2), spec["right"])
                    )
                    if match:
                        marks[osym] = {
                            "symbol": osym,
                            "bid": match.bid,
                            "ask": match.ask,
                            "mid": match.mid,
                            "iv": match.iv,
                            "delta": match.delta,
                            "gamma": match.gamma,
                            "theta": match.theta,
                            "vega": match.vega,
                            "dte": match.dte,
                            "data_source": match.data_source or "LIVE",
                            "quote_ts": match.quote_ts,
                            "underlying_ts": match.underlying_ts,
                            "quote_age_sec": match.quote_age_sec,
                            "one_sided": match.one_sided,
                            "quote_flags": list(match.quote_flags),
                        }

                missing = [s for s in option_specs if s["option_symbol"] not in marks]
                if missing:
                    if live_only or not allow_fallback:
                        missing_syms = [m["option_symbol"] for m in missing]
                        raise RuntimeError(
                            f"Strict live_only mode failed: missing live quotes for {missing_syms}."
                        )
                    if marks:
                        marks.update(reprice_contracts_synthetically(sym, spot, missing))
                if marks:
                    overall_source = classify_data_source(
                        [str(m.get("data_source", "LIVE")) for m in marks.values()]
                    )
                    return spot, marks, overall_source
            except Exception as exc:
                if live_only or not allow_fallback:
                    raise RuntimeError(f"Live MTM failed in strict live_only mode: {exc}") from exc

    if live_only:
        raise RuntimeError("Strict live_only mode prohibits synthetic fallback.")

    spot_used = fallback_spot if fallback_spot > 0 else DEFAULT_TICKER_SPOTS.get(sym, 704.0)
    marks = reprice_contracts_synthetically(sym, spot_used, option_specs)
    return spot_used, marks, "SYNTHETIC"
