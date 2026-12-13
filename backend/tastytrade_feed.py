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
from contextlib import asynccontextmanager
import inspect
import math
import os
import time
from datetime import date, datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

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
    from tastytrade.instruments import Equity, get_option_chain

    HAS_TASTYTRADE = True
except Exception:
    Equity = None  # type: ignore[assignment]
    HAS_TASTYTRADE = False


INDEX_STREAMER_FALLBACKS: Dict[str, str] = {
    "SPX": "$SPX.X",
    "NDX": "$NDX.X",
    "RUT": "$RUT.X",
    "VIX": "$VIX.X",
    "DJX": "$DJX.X",
    "XSP": "$XSP.X",
}


def resolve_tt_credentials(
    client_secret: str = "", refresh_token: str = ""
) -> Tuple[str, str]:
    """Resolves credentials from session-only request inputs first, then environment variables."""
    cs = (client_secret or "").strip() or os.environ.get("TT_CLIENT_SECRET", "").strip()
    rt = (refresh_token or "").strip() or os.environ.get("TT_REFRESH_TOKEN", "").strip()
    return cs, rt


def _normalize_underlying_streamer_symbol(symbol: str) -> str:
    sym = symbol.strip().upper()
    return INDEX_STREAMER_FALLBACKS.get(sym, sym)


async def _resolve_underlying_streamer_symbol(session: Any, symbol: str) -> str:
    """Resolves the DXLink streamer symbol for an equity or index via SDK Equity.get when available."""
    sym = symbol.strip().upper()
    if Equity is not None and hasattr(Equity, "get"):
        try:
            res = Equity.get(session, [sym])
            if inspect.isawaitable(res):
                res = await res
            item = res[0] if isinstance(res, list) and res else (res if not isinstance(res, list) else None)
            ssym = getattr(item, "streamer_symbol", None) if item is not None else None
            if isinstance(ssym, str) and ssym.strip():
                return ssym.strip()
        except Exception:
            pass
    return _normalize_underlying_streamer_symbol(sym)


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


@asynccontextmanager
async def _open_tt_session(client_secret: str, refresh_token: str) -> AsyncIterator[Any]:
    """Opens and reliably closes a Tastytrade Session (and its underlying httpx.AsyncClient)."""
    session = await _create_tt_session(client_secret, refresh_token)
    if hasattr(session, "__aenter__") and hasattr(session, "__aexit__"):
        async with session as active_session:
            yield active_session
    else:
        try:
            yield session
        finally:
            aclose = getattr(session, "aclose", None)
            if callable(aclose):
                maybe = aclose()
                if inspect.isawaitable(maybe):
                    await maybe
            else:
                close = getattr(session, "close", None)
                if callable(close):
                    close()


def _parse_event_timestamp(raw: Any) -> Optional[datetime]:
    """Parses a DXLink/SDK timestamp (datetime, epoch s/ms, or ISO string) into UTC datetime."""
    if raw is None or raw == 0 or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw) or raw <= 0:
            return None
        # Reject absurd timestamps (e.g., before 2000 or after 2200)
        sec = raw / 1000.0 if raw > 1e11 else float(raw)
        if sec < 946684800.0 or sec > 7258118400.0:
            return None
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            dt = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None
    return None


def _extract_quote_timestamps(ev: object, recv_utc: datetime) -> dict:
    """
    Independently extracts bid and ask timestamps and ages from a DXLink Quote/Trade event.
    NEVER fabricates age=0.0 from recv_utc when timestamps are missing or malformed.
    Worst (oldest) side age governs overall quote freshness; future timestamps (< -5s)
    are preserved as negative ages and flagged.
    """
    if recv_utc.tzinfo is None:
        recv_utc = recv_utc.replace(tzinfo=timezone.utc)
    else:
        recv_utc = recv_utc.astimezone(timezone.utc)

    has_quote_fields = hasattr(ev, "bid_time") or hasattr(ev, "ask_time")
    bid_dt = _parse_event_timestamp(getattr(ev, "bid_time", None))
    ask_dt = _parse_event_timestamp(getattr(ev, "ask_time", None))
    gen_dt = _parse_event_timestamp(getattr(ev, "time", None))

    bid_age = (recv_utc - bid_dt).total_seconds() if bid_dt is not None else None
    ask_age = (recv_utc - ask_dt).total_seconds() if ask_dt is not None else None
    gen_age = (recv_utc - gen_dt).total_seconds() if gen_dt is not None else None

    flags: List[str] = []
    age_unknown = False

    if has_quote_fields:
        if bid_dt is None and ask_dt is None:
            if gen_dt is not None:
                quote_ts = gen_dt.isoformat()
                quote_age = gen_age
            else:
                quote_ts = None
                quote_age = None
                age_unknown = True
                flags.append("unknown_age")
        elif bid_dt is not None and ask_dt is not None:
            # Worst-case freshness across independent bid/ask timestamps
            assert bid_age is not None and ask_age is not None
            if bid_age >= ask_age:
                quote_ts = bid_dt.isoformat()
                quote_age = bid_age
            else:
                quote_ts = ask_dt.isoformat()
                quote_age = ask_age
        else:
            # Only one side timestamp is present: preserve known side's age AND mark age_unknown
            age_unknown = True
            flags.append("unknown_age")
            if bid_dt is not None:
                quote_ts = bid_dt.isoformat()
                quote_age = bid_age
            else:
                assert ask_dt is not None
                quote_ts = ask_dt.isoformat()
                quote_age = ask_age
    else:
        if gen_dt is not None:
            quote_ts = gen_dt.isoformat()
            quote_age = gen_age
        else:
            quote_ts = None
            quote_age = None
            age_unknown = True
            flags.append("unknown_age")

    if any(a is not None and a < -5.0 for a in (bid_age, ask_age, quote_age)):
        flags.append("future_ts")

    return {
        "quote_ts": quote_ts,
        "quote_age_sec": quote_age,
        "bid_ts": bid_dt.isoformat() if bid_dt is not None else None,
        "ask_ts": ask_dt.isoformat() if ask_dt is not None else None,
        "bid_age_sec": bid_age,
        "ask_age_sec": ask_age,
        "age_unknown": age_unknown,
        "flags": flags,
    }


def _extract_event_ts_and_age(ev: object, recv_utc: datetime) -> Tuple[Optional[str], Optional[float]]:
    """Extracts event timestamp (ISO UTC) and age in seconds relative to recv_utc (None if unavailable)."""
    info = _extract_quote_timestamps(ev, recv_utc)
    return info["quote_ts"], info["quote_age_sec"]


def _parse_option_right(raw_option_type: Any) -> Optional[str]:
    """Strictly parses option right ('C' or 'P'); returns None for unrecognized values."""
    if raw_option_type is None:
        return None
    val = getattr(raw_option_type, "value", raw_option_type)
    s = str(val).strip().upper()
    if s in ("C", "CALL", "OPTIONTYPE.CALL") or s.endswith(".CALL"):
        return "C"
    if s in ("P", "PUT", "OPTIONTYPE.PUT") or s.endswith(".PUT"):
        return "P"
    return None


def _parse_settlement_metadata(opt_obj: Any) -> Tuple[Optional[str], Optional[datetime | str]]:
    """Extracts settlement_type ('AM' | 'PM') and expires_at from an SDK Option contract."""
    raw_st = getattr(opt_obj, "settlement_type", None)
    if raw_st is None:
        settlement = "PM"
    else:
        st_val = str(getattr(raw_st, "value", raw_st)).strip().upper()
        if st_val in ("PM", "P", "PM-SETTLED"):
            settlement = "PM"
        elif st_val in ("AM", "A", "AM-SETTLED"):
            settlement = "AM"
        else:
            settlement = None  # Unsupported settlement type -> reject
    expires_at = getattr(opt_obj, "expires_at", None)
    return settlement, expires_at


def _select_balanced_contracts_for_exp(
    opts: List[Any],
    spot: float,
    low_k: float,
    high_k: float,
    max_strikes_per_right: int,
) -> Tuple[List[Any], int, int]:
    """
    Selects balanced Calls and Puts symmetrically around spot within [low_k, high_k].
    Returns (selected_contracts, total_in_band_contracts, strikes_truncated_count).
    """
    in_band = [o for o in opts if low_k <= float(o.strike_price) <= high_k]
    by_right: Dict[str, List[Any]] = {"C": [], "P": []}
    for o in in_band:
        r = _parse_option_right(getattr(o, "option_type", None))
        if r in by_right:
            by_right[r].append(o)

    picked_by_right: Dict[str, List[Any]] = {"C": [], "P": []}
    truncated = 0
    for right in ("C", "P"):
        side_opts = by_right[right]
        # Balance below-spot and above-spot strikes so neither wing is starved
        below = sorted([o for o in side_opts if float(o.strike_price) <= spot], key=lambda o: spot - float(o.strike_price))
        above = sorted([o for o in side_opts if float(o.strike_price) > spot], key=lambda o: float(o.strike_price) - spot)
        picked: List[Any] = []
        bi = ai = 0
        while len(picked) < max_strikes_per_right and (bi < len(below) or ai < len(above)):
            if bi < len(below):
                picked.append(below[bi])
                bi += 1
            if len(picked) < max_strikes_per_right and ai < len(above):
                picked.append(above[ai])
                ai += 1
        truncated += max(0, len(side_opts) - len(picked))
        picked_by_right[right] = picked

    # Interleave calls and puts so partial streaming never starves one right
    selected: List[Any] = []
    max_len = max(len(picked_by_right["C"]), len(picked_by_right["P"]))
    for idx in range(max_len):
        if idx < len(picked_by_right["C"]):
            selected.append(picked_by_right["C"][idx])
        if idx < len(picked_by_right["P"]):
            selected.append(picked_by_right["P"][idx])

    return selected, len(in_band), truncated


async def fetch_tastytrade_chain(
    symbol: str,
    min_dte: float,
    max_dte: float,
    client_secret: str = "",
    refresh_token: str = "",
    strike_band_pct: float = 0.14,
    r: float = RISK_FREE_RATE,
    hygiene_config: Optional[QuoteHygieneConfig] = None,
    required_specs: Optional[List[dict]] = None,
) -> Tuple[float, ForwardCurve, List[OptionContract]]:
    """
    Connects to Tastytrade OAuth2 + DXLinkStreamer (closing Session via async with),
    subscribes to Quote, Greeks, Summary & Trade with balanced Call/Put strike coverage
    (plus exact required_specs symbols when provided), enforces quote hygiene and
    contract settlement metadata, and calibrates with Implied-Forward Black-76.
    """
    cs, rt = resolve_tt_credentials(client_secret, refresh_token)
    sym = symbol.strip().upper()
    today = market_anchor().date()

    async with _open_tt_session(cs, rt) as session:
        if inspect.iscoroutinefunction(get_option_chain):
            chain_map = await get_option_chain(session, sym)
        else:
            chain_map = get_option_chain(session, sym)
            if inspect.isawaitable(chain_map):
                chain_map = await chain_map

        # Build valid expirations using each expiration's actual settlement metadata
        valid_exps: List[Tuple[date, float]] = []
        for exp_date in sorted(chain_map.keys()):
            opts_e = chain_map[exp_date]
            if not opts_e:
                continue
            st0, exp_at0 = _parse_settlement_metadata(opts_e[0])
            if st0 is None:
                continue
            dte_f = compute_dte(exp_date, settlement_type=st0, expires_at=exp_at0)
            if dte_f < 0.02:
                continue
            if min_dte <= dte_f <= max_dte:
                valid_exps.append((exp_date, dte_f))

        if not valid_exps and not required_specs:
            raise RuntimeError(
                f"No live expirations found for {sym} between {min_dte:g} and {max_dte:g} DTE."
            )

        spot = 0.0
        und_ts_iso: Optional[str] = None
        und_stream_sym = await _resolve_underlying_streamer_symbol(session, sym)

        async with DXLinkStreamer(session) as streamer:
            await streamer.subscribe(Quote, [und_stream_sym])
            await streamer.subscribe(Trade, [und_stream_sym])
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4.0 and spot <= 0:
                try:
                    q = await asyncio.wait_for(streamer.get_event(Quote), timeout=0.8)
                    if getattr(q, "event_symbol", "") == und_stream_sym:
                        b = float(q.bid_price or 0)
                        a = float(q.ask_price or 0)
                        if b > 0 and a > 0:
                            spot = 0.5 * (b + a)
                            und_ts_iso, _ = _extract_event_ts_and_age(q, datetime.now(timezone.utc))
                            break
                except asyncio.TimeoutError:
                    try:
                        tr = await asyncio.wait_for(streamer.get_event(Trade), timeout=0.5)
                        if getattr(tr, "event_symbol", "") == und_stream_sym and getattr(tr, "price", None):
                            spot = float(tr.price)
                            und_ts_iso, _ = _extract_event_ts_and_age(tr, datetime.now(timezone.utc))
                            break
                    except asyncio.TimeoutError:
                        continue

            if spot <= 0:
                raise RuntimeError(f"Could not retrieve live DXLink spot quote for {sym}.")

            low_k = spot * (1.0 - strike_band_pct)
            high_k = spot * (1.0 + strike_band_pct)

            meta_by_stream: Dict[str, Tuple[Any, float, str, Optional[str], str]] = {}
            stream_symbols: List[str] = []
            rejected_meta = {
                "invalid_option_type": 0,
                "unsupported_settlement": 0,
                "non_standard_multiplier": 0,
            }

            def _try_register_opt(o: Any, fallback_exp: date) -> bool:
                right = _parse_option_right(getattr(o, "option_type", None))
                if right is None:
                    rejected_meta["invalid_option_type"] += 1
                    return False
                shares = getattr(o, "shares_per_contract", 100)
                if shares is not None and int(shares) != 100:
                    rejected_meta["non_standard_multiplier"] += 1
                    return False
                settlement, exp_at = _parse_settlement_metadata(o)
                if settlement is None:
                    rejected_meta["unsupported_settlement"] += 1
                    return False
                exp_d = getattr(o, "expiration_date", fallback_exp)
                dte_o = compute_dte(exp_d, settlement_type=settlement, expires_at=exp_at)
                exp_at_iso = (
                    exp_at.isoformat()
                    if isinstance(exp_at, datetime)
                    else (str(exp_at) if exp_at is not None else None)
                )
                ssym = o.streamer_symbol
                if ssym not in meta_by_stream:
                    meta_by_stream[ssym] = (o, dte_o, right, exp_at_iso, settlement)
                    stream_symbols.append(ssym)
                return True

            # Directly subscribe exact required paper/active specs first so far-OTM legs are never truncated
            if required_specs:
                req_syms = {str(s.get("option_symbol") or "") for s in required_specs if s.get("option_symbol")}
                req_keys = {
                    (str(s.get("expiration")), round(float(s["strike"]), 2), str(s.get("right", "")).upper())
                    for s in required_specs
                    if s.get("expiration") and s.get("strike") is not None
                }
                for exp_date, opts in chain_map.items():
                    exp_iso = exp_date.isoformat()
                    for o in opts:
                        o_right = _parse_option_right(getattr(o, "option_type", None))
                        o_key = (exp_iso, round(float(o.strike_price), 2), o_right or "")
                        if getattr(o, "symbol", "") in req_syms or o_key in req_keys:
                            _try_register_opt(o, exp_date)

            # Evenly sample if user sets a huge DTE range with >16 expirations, and record coverage gaps explicitly
            exp_subset = valid_exps
            expirations_truncated = False
            if len(exp_subset) > 16:
                expirations_truncated = True
                idxs = sorted(list(set(int(round(i * (len(exp_subset) - 1) / 15)) for i in range(16))))
                exp_subset = [exp_subset[i] for i in idxs]

            max_strikes_per_right = 40 if len(exp_subset) <= 10 else 30
            total_in_band = 0
            strikes_truncated_total = 0
            for exp_date, _ in exp_subset:
                opts = chain_map[exp_date]
                # Count invalid option types in-band before filtering so they appear in diagnostics
                for o in opts:
                    if low_k <= float(o.strike_price) <= high_k:
                        if _parse_option_right(getattr(o, "option_type", None)) is None:
                            rejected_meta["invalid_option_type"] += 1
                picked, n_in_band, n_trunc = _select_balanced_contracts_for_exp(
                    opts, spot, low_k, high_k, max_strikes_per_right
                )
                total_in_band += n_in_band
                strikes_truncated_total += n_trunc
                for o in picked:
                    _try_register_opt(o, exp_date)

            if not stream_symbols:
                raise RuntimeError(f"No option contracts within +/-{strike_band_pct*100:.0f}% of spot ${spot:.2f}.")

            await streamer.subscribe(Quote, stream_symbols)
            await streamer.subscribe(Greeks, stream_symbols)
            await streamer.subscribe(Summary, stream_symbols)
            await streamer.subscribe(Trade, stream_symbols)

            quotes_map: Dict[str, Tuple[float, float, dict]] = {}
            greeks_map: Dict[str, Tuple[float, float, float, float, float]] = {}
            summary_map: Dict[str, Tuple[int, int]] = {}
            trade_vol_map: Dict[str, int] = {}

            n_target = len(stream_symbols)

            async def collect_quotes() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and len(quotes_map) < n_target:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    try:
                        ev = await asyncio.wait_for(streamer.get_event(Quote), timeout=min(0.55, rem))
                        esym = getattr(ev, "event_symbol", "")
                        if esym in meta_by_stream:
                            b = float(ev.bid_price) if ev.bid_price is not None else 0.0
                            a = float(ev.ask_price) if ev.ask_price is not None else 0.0
                            ts_info = _extract_quote_timestamps(ev, datetime.now(timezone.utc))
                            quotes_map[esym] = (b, a, ts_info)
                    except asyncio.TimeoutError:
                        continue

            async def collect_greeks() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and len(greeks_map) < n_target * 0.90:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    try:
                        ev = await asyncio.wait_for(streamer.get_event(Greeks), timeout=min(0.55, rem))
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
                        continue

            async def collect_summary() -> None:
                deadline = time.monotonic() + 4.5
                while time.monotonic() < deadline and len(summary_map) < n_target * 0.85:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    try:
                        ev = await asyncio.wait_for(streamer.get_event(Summary), timeout=min(0.50, rem))
                        esym = getattr(ev, "event_symbol", "")
                        if esym in meta_by_stream:
                            oi = int(getattr(ev, "open_interest", 0) or 0)
                            pvol = int(float(getattr(ev, "prev_day_volume", 0) or 0))
                            summary_map[esym] = (oi, pvol)
                    except asyncio.TimeoutError:
                        continue

            async def collect_trades() -> None:
                deadline = time.monotonic() + 3.5
                while time.monotonic() < deadline and len(trade_vol_map) < n_target * 0.70:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    try:
                        ev = await asyncio.wait_for(streamer.get_event(Trade), timeout=min(0.45, rem))
                        esym = getattr(ev, "event_symbol", "")
                        if esym in meta_by_stream:
                            dvol = int(float(getattr(ev, "day_volume", 0) or 0))
                            trade_vol_map[esym] = dvol
                    except asyncio.TimeoutError:
                        continue

            await asyncio.gather(collect_quotes(), collect_greeks(), collect_summary(), collect_trades())

    raw_contracts: List[OptionContract] = []
    for ssym, (o, dte, right, exp_at_iso, settlement) in meta_by_stream.items():
        if ssym not in quotes_map:
            continue
        bid, ask, ts_info = quotes_map[ssym]
        mid = 0.5 * (bid + ask)
        iv_hint = greeks_map[ssym][0] if ssym in greeks_map else 0.20
        oi, prev_vol = summary_map.get(ssym, (0, 0))
        day_vol = trade_vol_map.get(ssym, prev_vol)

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
                quote_ts=ts_info["quote_ts"],
                bid_ts=ts_info["bid_ts"],
                ask_ts=ts_info["ask_ts"],
                underlying_ts=und_ts_iso,
                quote_age_sec=round(ts_info["quote_age_sec"], 3) if ts_info["quote_age_sec"] is not None else None,
                bid_age_sec=round(ts_info["bid_age_sec"], 3) if ts_info["bid_age_sec"] is not None else None,
                ask_age_sec=round(ts_info["ask_age_sec"], 3) if ts_info["ask_age_sec"] is not None else None,
                age_unknown=bool(ts_info["age_unknown"]),
                settlement_type=settlement,
                expires_at=exp_at_iso,
                data_source="LIVE",
                one_sided=(bid == 0.0),
                quote_flags=list(ts_info["flags"]),
            )
        )

    cfg = hygiene_config or QuoteHygieneConfig(min_ask=0.02)
    valid_contracts, hygiene_stats = validate_and_filter_quotes(raw_contracts, cfg)
    hygiene_stats.update(rejected_meta)
    hygiene_stats["expirations_available"] = len(valid_exps)
    hygiene_stats["expirations_sampled"] = len(exp_subset)
    hygiene_stats["expirations_truncated"] = int(expirations_truncated)
    hygiene_stats["strikes_in_band_total"] = total_in_band
    hygiene_stats["strikes_subscribed"] = len(stream_symbols)
    hygiene_stats["strikes_truncated"] = strikes_truncated_total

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

    if source not in ("synthetic", "tastytrade"):
        raise ValueError(f"Unsupported data source: {source!r} (expected 'synthetic' or 'tastytrade').")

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
                    sym, min_d, max_d, cs, rt, strike_band_pct=0.25, required_specs=option_specs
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
