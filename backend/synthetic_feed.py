"""
Arbitrage-Free Multi-Expiration Synthetic Option Surface Generator.

Generates realistic equity/index chains with:
  - True Put-Call Parity around implied forwards F_e (zero T+0 arbitrage mirages)
  - Configurable discrete cash dividend jumps (e.g., ex-dividend drop at DTE ~ 12d)
  - Realistic negative downside skew, wing smile convexity, and term-structure regimes
    (normal contango, event backwardation, flat)
"""

from __future__ import annotations

import math
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pricing import (
    ET,
    RISK_FREE_RATE,
    ForwardCurve,
    OptionContract,
    QuoteHygieneConfig,
    black76_greeks_scalar,
    calibrate_chain_black76,
    compute_dte,
    market_anchor,
    validate_and_filter_quotes,
)

DEFAULT_TICKER_SPOTS: Dict[str, float] = {
    "SPY": 704.0,
    "SPX": 7040.0,
    "QQQ": 618.0,
    "IWM": 248.0,
    "AAPL": 262.0,
    "NVDA": 178.0,
    "TSLA": 385.0,
    "MSFT": 495.0,
}


def default_synthetic_dividend(
    symbol: str,
    spot: float,
    max_dte: float,
    dividend_amount: Optional[float] = None,
) -> float:
    """Shared default quarterly discrete dividend schedule for synthetic chains & synthetic MTM."""
    sym = (symbol or "SPY").strip().upper()
    if dividend_amount is not None:
        return max(0.0, float(dividend_amount))
    if sym in ("SPX", "TSLA", "AMZN"):
        return 0.0
    if sym == "SPY":
        return 1.75 if max_dte >= 14.0 else 0.0
    if sym == "QQQ":
        return 0.75 if max_dte >= 14.0 else 0.0
    if sym == "IWM":
        return 0.65 if max_dte >= 14.0 else 0.0
    return round(spot * 0.0025, 2) if max_dte >= 14.0 else 0.0


def generate_synthetic_chain(
    symbol: str = "SPY",
    spot: float = 704.0,
    min_dte: float = 0.0,
    max_dte: float = 45.0,
    term_regime: str = "normal",  # "normal", "backwardation", "flat"
    dividend_amount: Optional[float] = None,
    dividend_dte: float = 12.0,
    r: float = RISK_FREE_RATE,
    today_ref: Optional[date] = None,
    now_ref: Optional[datetime] = None,
    hygiene_config: Optional[QuoteHygieneConfig] = None,
) -> Tuple[float, ForwardCurve, List[OptionContract]]:
    """
    Generates an arbitrage-free multi-expiration option chain calibrated via Black-76.
    Expirations fall on weekdays only; DTE is measured from the market anchor
    (most recent session close when the market is closed).
    """
    sym = (symbol or "SPY").strip().upper()
    if spot <= 0:
        spot = DEFAULT_TICKER_SPOTS.get(sym, 500.0)

    if now_ref is None:
        now_ref = (
            datetime.combine(today_ref, dtime(12, 0), ET)
            if today_ref is not None
            else datetime.now(timezone.utc)
        )
    anchor = market_anchor(now_ref)
    today_ref = anchor.date()

    # Default realistic quarterly dividend on dividend-paying ETFs/stocks unless explicitly overridden
    div_amt = default_synthetic_dividend(sym, spot, max_dte, dividend_amount=dividend_amount)

    # Weekday expirations at calendar offsets from the anchor session date
    offsets = [0, 1, 4, 5, 7, 10, 14, 18, 21, 28, 35, 42, 49, 56, 63, 77, 91, 120]
    seen = set()
    selected: List[Tuple[date, float]] = []
    for off in offsets:
        d = today_ref + timedelta(days=off)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        if d in seen:
            continue
        dte = compute_dte(d, now_ref)
        if dte < 0.05:
            continue
        seen.add(d)
        if min_dte <= dte <= max_dte:
            selected.append((d, dte))
    if len(selected) < 2:
        d1 = today_ref + timedelta(days=max(int(round(min_dte)), 1))
        while d1.weekday() >= 5:
            d1 += timedelta(days=1)
        d2 = d1 + timedelta(days=7)
        selected = [(d1, compute_dte(d1, now_ref)), (d2, compute_dte(d2, now_ref))]

    # Strike spacing scaled cleanly to underlying price
    if spot < 80:
        step = 0.5
    elif spot < 250:
        step = 1.0
    elif spot < 900:
        step = 2.0
    elif spot < 2500:
        step = 5.0
    else:
        step = 10.0

    center = round(spot / step) * step
    strikes = [round(center + i * step, 2) for i in range(-28, 29) if (center + i * step) > 0]

    div_T = max(dividend_dte, 0.5) / 365.0
    pv_div_at_t0 = div_amt * math.exp(-r * div_T) if div_amt > 0 else 0.0

    raw_contracts: List[OptionContract] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for exp_date, dte in selected:
        exp_str = exp_date.isoformat()
        T = dte / 365.0

        # Arbitrage-free true forward F_e with discrete dividend drop when dte >= dividend_dte
        has_div = div_amt > 0 and dte >= dividend_dte
        S_stripped = max(0.01, spot - (pv_div_at_t0 if has_div else 0.0))
        F_true = S_stripped * math.exp(r * T)

        # Base ATM IV term structure
        if term_regime == "backwardation":
            base_iv = 0.175 + 0.130 * math.exp(-dte / 5.5)
        elif term_regime == "flat":
            base_iv = 0.195
        else:
            base_iv = 0.158 + 0.032 * (1.0 - math.exp(-dte / 26.0))

        for K in strikes:
            # Smooth arbitrage-free log-forward moneyness smile shared identically by Call and Put at strike K
            log_m = math.log(K / F_true)
            term_scale = math.sqrt(max(dte, 2.5) / 30.0)
            skew_term = -0.36 * (log_m / term_scale)
            smile_term = 0.52 * ((log_m ** 2) / term_scale)
            iv_strike = float(np.clip(base_iv + 0.085 * skew_term + 0.55 * smile_term, 0.07, 0.90))

            for right in ("C", "P"):
                price, delta, gamma, theta, vega = black76_greeks_scalar(
                    F_true, K, dte, iv_strike, right, r, dF_dS=math.exp(r * T), carry_rate=r
                )
                if price < 0.04:
                    continue

                # Symmetric tight market bid-ask around exact theoretical price
                half_spread = max(0.01, round(price * (0.004 + 0.018 * abs(log_m)), 2))
                # Ensure bid < price < ask symmetrically when price > half_spread
                if price > half_spread + 0.01:
                    bid = round(price - half_spread, 2)
                    ask = round(price + half_spread, 2)
                else:
                    bid = max(0.01, round(price * 0.85, 2))
                    ask = max(bid + 0.02, round(price * 1.15, 2))
                mid = round(0.5 * (bid + ask), 3)

                oi = int(max(95, 5200 * math.exp(-30.0 * abs(log_m))))
                vol = int(max(25, oi * 0.34))
                strike_lbl = f"{K:g}"

                raw_contracts.append(
                    OptionContract(
                        symbol=f"{sym}_{exp_str}_{strike_lbl}{right}",
                        expiration=exp_str,
                        dte=float(dte),
                        strike=float(K),
                        right=right,
                        bid=bid,
                        ask=ask,
                        mid=mid,
                        iv=iv_strike,
                        delta=delta,
                        gamma=gamma,
                        theta=theta,
                        vega=vega,
                        oi=oi,
                        volume=vol,
                        forward=F_true,
                        quote_ts=now_iso,
                        underlying_ts=now_iso,
                        quote_age_sec=0.0,
                        data_source="SYNTHETIC",
                        one_sided=(bid == 0.0),
                    )
                )

    valid_contracts, hygiene_stats = validate_and_filter_quotes(raw_contracts, hygiene_config)
    curve, calibrated = calibrate_chain_black76(spot, valid_contracts, r=r, today_ref=today_ref)
    curve.quote_hygiene = hygiene_stats
    return spot, curve, calibrated


def reprice_contracts_synthetically(
    symbol: str,
    spot: float,
    option_specs: List[dict],
    r: float = RISK_FREE_RATE,
    curve: Optional[ForwardCurve] = None,
    dividend_amount: Optional[float] = None,
    dividend_dte: float = 12.0,
    now_ref: Optional[datetime] = None,
) -> Dict[str, dict]:
    """
    Dividend- and forward-curve-aware synthetic mark-to-market generator for saved paper
    positions / active legs when DXLink is offline.
      - Uses supplied ForwardCurve when available (exact forward/dividend carry), otherwise
        computes the symbol's discrete dividend forward consistently with generate_synthetic_chain.
      - Settles expired options (dte <= 0) at exact intrinsic value (never clamps to 0.01 DTE).
    """
    marks: Dict[str, dict] = {}
    now_iso = datetime.now(timezone.utc).isoformat()
    sym = (symbol or "SPY").strip().upper()

    # Determine max DTE across specs to resolve default synthetic dividend consistently
    parsed_dtes: List[float] = []
    for spec in option_specs:
        try:
            parsed_dtes.append(compute_dte(spec["expiration"], now=now_ref, settlement_type=spec.get("settlement_type", "PM")))
        except ValueError:
            parsed_dtes.append(7.0)
    max_spec_dte = max(parsed_dtes) if parsed_dtes else 0.0
    eff_r = curve.risk_free_rate if curve is not None else r
    div_amt = (
        default_synthetic_dividend(sym, spot, max(max_spec_dte, 14.0 if dividend_amount else max_spec_dte), dividend_amount=dividend_amount)
        if curve is None
        else 0.0
    )
    div_T = max(dividend_dte, 0.5) / 365.0
    pv_div_at_t0 = div_amt * math.exp(-eff_r * div_T) if div_amt > 0 else 0.0

    for spec, dte in zip(option_specs, parsed_dtes):
        opt_sym = spec["option_symbol"]
        exp_str = spec["expiration"]
        strike = float(spec["strike"])
        right = str(spec["right"]).upper()
        base_iv = float(spec.get("current_iv") or spec.get("entry_iv") or 0.19)
        if base_iv > 2.5:
            base_iv = base_iv / 100.0

        # Expired option settles at exact intrinsic value
        if dte <= 1e-6:
            intrinsic = max(spot - strike, 0.0) if right == "C" else max(strike - spot, 0.0)
            if right == "C":
                delta = 1.0 if spot > strike else (0.5 if abs(spot - strike) < 1e-6 else 0.0)
            else:
                delta = -1.0 if spot < strike else (-0.5 if abs(spot - strike) < 1e-6 else 0.0)
            mid_val = round(intrinsic, 4)
            marks[opt_sym] = {
                "symbol": opt_sym,
                "bid": round(intrinsic, 2),
                "ask": round(intrinsic, 2),
                "mid": mid_val,
                "iv": round(base_iv, 4),
                "delta": round(delta, 4),
                "gamma": 0.0,
                "theta": 0.0,
                "vega": 0.0,
                "dte": 0.0,
                "data_source": "SYNTHETIC",
                "quote_ts": now_iso,
                "underlying_ts": now_iso,
                "quote_age_sec": 0.0,
                "one_sided": intrinsic == 0.0,
                "quote_flags": ["expired_intrinsic"],
            }
            continue

        T = dte / 365.0
        if curve is not None and exp_str in curve.by_exp:
            F = float(curve.project_forward(exp_str, spot, 0.0))
            dF_dS = curve.dF_dS(exp_str, 0.0)
            carry_rate = curve.by_exp[exp_str].carry_rate
        elif curve is not None:
            pv_divs = sum(
                d.amount * math.exp(-eff_r * d.T)
                for d in curve.dividends
                if d.dte <= dte + 1e-6
            )
            F = max(0.01, (spot - pv_divs) * math.exp(eff_r * T))
            dF_dS = math.exp(eff_r * T)
            carry_rate = eff_r
        else:
            has_div = div_amt > 0 and dte >= dividend_dte
            S_stripped = max(0.01, spot - (pv_div_at_t0 if has_div else 0.0))
            F = S_stripped * math.exp(eff_r * T)
            dF_dS = math.exp(eff_r * T)
            carry_rate = eff_r

        price, delta, gamma, theta, vega = black76_greeks_scalar(
            F, strike, dte, base_iv, right, eff_r, dF_dS=dF_dS, carry_rate=carry_rate
        )
        half_sp = max(0.01, round(price * 0.01, 2))
        if price > half_sp + 0.01:
            bid = round(price - half_sp, 2)
            ask = round(price + half_sp, 2)
            mid = round(price, 4)
        else:
            bid = max(0.0, round(price - half_sp, 2))
            ask = max(bid + 0.01, round(price + half_sp, 2))
            mid = round(0.5 * (bid + ask), 4)
        is_one_sided = bid == 0.0
        marks[opt_sym] = {
            "symbol": opt_sym,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "iv": round(base_iv, 4),
            "delta": round(delta, 4),
            "gamma": round(gamma, 5),
            "theta": round(theta, 4),
            "vega": round(vega, 4),
            "dte": round(dte, 4),
            "data_source": "SYNTHETIC",
            "quote_ts": now_iso,
            "underlying_ts": now_iso,
            "quote_age_sec": 0.0,
            "one_sided": is_one_sided,
            "quote_flags": ["one_sided"] if is_one_sided else [],
        }
    return marks
