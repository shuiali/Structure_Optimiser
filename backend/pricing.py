"""
Implied-Forward Black-76 Pricing Engine, Spot-Vol Surface, Defined-Risk Capital
& Automated 6-Gate Truth Audit Engine.

Eliminates:
  - Raw-spot / zero-dividend multi-expiration pricing mirages
  - Naked reverse calendars & uncovered back-month shorts
  - Uncontrolled back-month weighted-vega bombs
  - Ex-dividend early-assignment traps on short ITM/near-ATM calls
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import erf

RISK_FREE_RATE = 0.043
COMMISSION_PER_CONTRACT = 0.65  # $0.65/contract/side realistic retail index/ETF commission
VRP_STUDENT_T_DF = 5.0
VRP_STUDENT_T_SKEW = -0.35
ET = ZoneInfo("America/New_York")

INDEX_SYMBOLS = {"SPY", "SPX", "SPXW", "XSP", "QQQ", "NDX", "IWM", "RUT", "DIA", "DJX"}


def default_spot_vol_beta(symbol: str) -> float:
    """Asset-class spot-vol beta: strong for broad indices, weak for single stocks."""
    return -1.0 if (symbol or "").strip().upper() in INDEX_SYMBOLS else -0.35


def default_rv_iv_ratio(symbol: str) -> float:
    """Asset-class VRP default RV/IV ratio: 0.80 for broad indices, 0.90 for single stocks."""
    return 0.80 if (symbol or "").strip().upper() in INDEX_SYMBOLS else 0.90


# =============================================================================
# 0. NYSE EXCHANGE CALENDAR & TRADING-TIME ANCHOR
# =============================================================================

_AVG_WEIGHTED_MIN_PER_DAY = (0.35 * 7.0 * 1440.0 + 0.65 * 5.0 * 390.0) / 7.0  # 685.07142857...


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm for Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_date(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def nyse_holidays(year: int) -> set[date]:
    """Standard NYSE full-day market holidays for a given calendar year."""
    hols: set[date] = set()
    # New Year's Day (if Jan 1 is Saturday, observed on prior Dec 31 which belongs to year-1)
    nyd = date(year, 1, 1)
    if nyd.weekday() != 5:
        hols.add(_observed_date(nyd))
    # Also handle next year's Jan 1 falling on Saturday (observed Dec 31 of this year)
    next_nyd = date(year + 1, 1, 1)
    if next_nyd.weekday() == 5:
        hols.add(date(year, 12, 31))

    hols.add(_nth_weekday(year, 1, 0, 3))  # MLK Day (3rd Mon Jan)
    hols.add(_nth_weekday(year, 2, 0, 3))  # Presidents' Day (3rd Mon Feb)
    hols.add(_easter_sunday(year) - timedelta(days=2))  # Good Friday
    hols.add(_last_weekday(year, 5, 0))  # Memorial Day (last Mon May)
    if year >= 2022:
        hols.add(_observed_date(date(year, 6, 19)))  # Juneteenth
    hols.add(_observed_date(date(year, 7, 4)))  # Independence Day
    hols.add(_nth_weekday(year, 9, 0, 1))  # Labor Day (1st Mon Sep)
    hols.add(_nth_weekday(year, 11, 3, 4))  # Thanksgiving (4th Thu Nov)
    hols.add(_observed_date(date(year, 12, 25)))  # Christmas Day
    return hols


def nyse_early_closes(year: int) -> set[date]:
    """Standard NYSE 13:00 ET early-close sessions (day after Thanksgiving, July 3, Dec 24)."""
    hols = nyse_holidays(year)
    early: set[date] = set()
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    black_friday = thanksgiving + timedelta(days=1)
    if black_friday.weekday() < 5 and black_friday not in hols:
        early.add(black_friday)
    for cand in (date(year, 7, 3), date(year, 12, 24)):
        if cand.weekday() < 5 and cand not in hols:
            early.add(cand)
    return early


def nyse_session_bounds_et(d: date) -> Optional[Tuple[datetime, datetime]]:
    """Returns (open_et, close_et) for a trading day, or None on weekends / NYSE holidays."""
    if d.weekday() >= 5 or d in nyse_holidays(d.year):
        return None
    close_hour = 13 if d in nyse_early_closes(d.year) else 16
    return datetime.combine(d, dtime(9, 30), ET), datetime.combine(d, dtime(close_hour, 0), ET)


def market_anchor(now: Optional[datetime] = None) -> datetime:
    """
    Returns the pricing 'now' in ET (NYSE calendar aware):
      - During an NYSE trading session (09:30 to 16:00 ET, or 13:00 ET on early closes): actual time
      - After an NYSE trading session close: that session's close
      - Weekends / NYSE holidays / before the open: the most recent NYSE session close
    """
    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    now_et = now.astimezone(ET)
    d = now_et.date()
    bounds = nyse_session_bounds_et(d)
    if bounds is not None:
        open_t, close_t = bounds
        if open_t <= now_et <= close_t:
            return now_et
        if now_et > close_t:
            return close_t
    prev = d - timedelta(days=1)
    while True:
        pb = nyse_session_bounds_et(prev)
        if pb is not None:
            return pb[1]
        prev -= timedelta(days=1)


def compute_dte(
    expiration,
    now: Optional[datetime] = None,
    settlement_type: str = "PM",
    expires_at: Optional[datetime | str] = None,
) -> float:
    """
    Calendar days from the market anchor to the option's settlement timestamp:
      - If `expires_at` is provided (datetime or ISO string), uses that exact timestamp in ET.
      - Else `settlement_type == 'PM'` (default): 16:00 ET on expiration date.
      - Else `settlement_type == 'AM'`: 09:30 ET on expiration date (e.g., standard monthly SPX).
      - Unsupported settlement types raise ValueError rather than silently assuming 16:00 ET.
    """
    if expires_at is not None:
        if isinstance(expires_at, str):
            exp_dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        else:
            exp_dt = expires_at
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=ET)
        else:
            exp_dt = exp_dt.astimezone(ET)
        return max((exp_dt - market_anchor(now)).total_seconds() / 86400.0, 0.0)

    st = (settlement_type or "PM").strip().upper()
    if st == "PM":
        close_t = dtime(16, 0)
    elif st == "AM":
        close_t = dtime(9, 30)
    else:
        raise ValueError(f"Unsupported option settlement_type: {settlement_type!r} (expected 'AM' or 'PM').")

    exp_d = date.fromisoformat(expiration) if isinstance(expiration, str) else expiration
    exp_close = datetime.combine(exp_d, close_t, ET)
    return max((exp_close - market_anchor(now)).total_seconds() / 86400.0, 0.0)


def forward_variance_conserved_iv(
    iv_j: float,
    leg_dte: float,
    front_dte: float,
    front_atm_iv: float,
    days_forward: float,
    back_atm_iv: Optional[float] = None,
) -> float:
    """
    Strictly TWO-WAY forward-variance conservation for any surviving back leg (contango AND
    backwardation):
      var_total_atm = back_atm_iv^2 * (leg_dte / 365)
      var_consumed  = front_atm_iv^2 * (min(days_forward, front_dte) / 365)
      var_rem_atm   = max(var_total_atm - var_consumed, (0.50 * back_atm_iv)^2 * T_rem)
      atm_ratio     = clip(sqrt(var_rem_atm / T_rem) / back_atm_iv, 0.50, 1.85)
      iv_proj       = clip(iv_j * atm_ratio, 0.04, 2.50)

    Prevents both backwardation AND contango calendar/butterfly arbitrage mirages:
      - In backwardation (front > back), remaining back IV compresses.
      - In contango (front < back), remaining back IV expands to conserve total variance.
    """
    ref_back_atm = back_atm_iv if (back_atm_iv is not None and back_atm_iv > 1e-6) else iv_j
    if days_forward <= 1e-9 or leg_dte <= front_dte + 1e-6 or ref_back_atm <= 1e-6:
        return iv_j
    rem = leg_dte - days_forward
    if rem <= 1e-6:
        return iv_j
    T_j = leg_dte / 365.0
    T_rem = rem / 365.0
    var_total_atm = ref_back_atm * ref_back_atm * T_j
    var_consumed = front_atm_iv * front_atm_iv * min(days_forward, front_dte) / 365.0
    var_rem_atm = max(var_total_atm - var_consumed, (0.50 * ref_back_atm) ** 2 * T_rem)
    atm_ratio = min(1.85, max(0.50, math.sqrt(var_rem_atm / T_rem) / ref_back_atm))
    return min(2.50, max(0.04, iv_j * atm_ratio))


def effective_decay_days(
    days_forward: float,
    leg_dte: float,
    trading_hours_only: bool,
    time_anchor: Optional[datetime] = None,
) -> float:
    """
    NYSE-calendar-aware, expiry-independent trading-hours clock:
      - Regular NYSE session minutes (09:30-16:00 ET, or 09:30-13:00 ET on early closes,
        excluding weekends and NYSE holidays) are weighted at 1.0x; off-session minutes at 0.35x.
      - Advances strictly in UTC epoch seconds before projecting session intervals to ET so
        Python and TypeScript agree identically (< 1e-6d) across Spring and Fall DST transitions.
      - Uses a single global weighted-minute-per-day scale (independent of leg_dte) so every leg
        experiences the same effective elapsed decay over the same calendar interval, clamped at
        leg_dte upon expiry.
    """
    if not trading_hours_only or days_forward <= 0.0 or leg_dte <= 0.0:
        return min(max(days_forward, 0.0), max(leg_dte, 0.0))
    if days_forward >= leg_dte - 1e-12:
        return leg_dte

    if time_anchor is None:
        anchor_et = market_anchor()
    elif time_anchor.tzinfo is None:
        anchor_et = time_anchor.replace(tzinfo=ET)
    else:
        anchor_et = time_anchor.astimezone(ET)

    anchor_utc_s = anchor_et.astimezone(timezone.utc).timestamp()
    end_utc_s = anchor_utc_s + days_forward * 86400.0
    end_et = datetime.fromtimestamp(end_utc_s, tz=timezone.utc).astimezone(ET)

    total_min = days_forward * 1440.0
    rth_min = 0.0
    cur_d = anchor_et.date() - timedelta(days=1)
    end_d = end_et.date() + timedelta(days=1)
    while cur_d <= end_d:
        bounds = nyse_session_bounds_et(cur_d)
        if bounds is not None:
            s_utc = bounds[0].astimezone(timezone.utc).timestamp()
            e_utc = bounds[1].astimezone(timezone.utc).timestamp()
            ov_start = max(anchor_utc_s, s_utc)
            ov_end = min(end_utc_s, e_utc)
            if ov_end > ov_start:
                rth_min += (ov_end - ov_start) / 60.0
        cur_d += timedelta(days=1)

    weighted_min = 0.35 * total_min + 0.65 * rth_min
    eff_days = weighted_min / _AVG_WEIGHTED_MIN_PER_DAY
    return min(leg_dte, max(0.0, eff_days))


def front_reference(
    legs: Sequence[Tuple["OptionContract", int]],
    curve: Optional["ForwardCurve"],
    per_leg_iv_offsets: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Returns (front_dte, front_atm_iv) for a structure."""
    active = [(c, q) for c, q in legs if q != 0]
    if not active:
        return 1.0, 0.2
    front_dte = min(c.dte for c, _ in active)
    front_legs = [c for c, _ in active if abs(c.dte - front_dte) < 1e-6]
    front_exp = front_legs[0].expiration
    if curve is not None and front_exp in curve.by_exp:
        return front_dte, curve.by_exp[front_exp].atm_iv
    offs = per_leg_iv_offsets or {}
    return front_dte, float(np.mean([c.iv + offs.get(c.symbol, 0.0) for c in front_legs]))


# =============================================================================
# 1. DATA STRUCTURES
# =============================================================================

@dataclass
class ExpirationForwardInfo:
    expiration: str
    dte: float
    T: float
    forward: float
    carry_rate: float  # effective residual continuous carry rate after discrete divs
    implied_div_date: Optional[str] = None
    implied_div_dte: Optional[float] = None
    implied_div_amount: float = 0.0  # incremental discrete dividend jumping before this exp
    cumulative_div_amount: float = 0.0  # sum of discrete dividends up to this exp
    atm_iv: float = 0.18
    parity_residuals: Dict[str, float] = field(default_factory=dict)  # strike_key -> |C - P - df*(F - K)| per share


@dataclass
class DiscreteDividendEvent:
    div_date: str
    dte: float
    T: float
    amount: float


@dataclass
class ForwardCurve:
    spot: float
    risk_free_rate: float
    by_exp: Dict[str, ExpirationForwardInfo] = field(default_factory=dict)
    dividends: List[DiscreteDividendEvent] = field(default_factory=list)
    quote_hygiene: Dict[str, int] = field(default_factory=dict)

    def project_forward(self, expiration: str, S: np.ndarray | float, days_forward: float) -> np.ndarray | float:
        """
        Projects expiration's forward price F_e(S, dt) consistently with spot S
        and any discrete ex-dividend date crossed between t=0 and t=days_forward.

        Boundary identities guaranteed (even when carry_rate is clamped):
          1. At days_forward == 0 and S == self.spot: F_e(spot, 0) == info.forward (exact T+0 parity).
          2. At days_forward == info.dte:             F_e(S, dte)  == S (exact expiry convergence).
        """
        info = self.by_exp.get(expiration)
        if info is None:
            return np.maximum(S, 1e-4) if isinstance(S, np.ndarray) else max(float(S), 1e-4)

        rem_dte = max(info.dte - days_forward, 0.0)
        rem_T = rem_dte / 365.0
        if rem_T <= 1e-9:
            return np.maximum(S, 1e-4) if isinstance(S, np.ndarray) else max(float(S), 1e-4)

        dt_T = max(days_forward, 0.0) / 365.0
        # Remaining uncrossed discrete dividends strictly in (days_forward, info.dte]
        pv_rem_div = 0.0
        pv_div_0 = 0.0
        for div in self.dividends:
            if div.dte <= info.dte + 1e-6:
                pv_div_0 += div.amount * math.exp(-self.risk_free_rate * div.T)
                if days_forward < div.dte:
                    pv_rem_div += div.amount * math.exp(-self.risk_free_rate * max(div.T - dt_T, 0.0))

        carry_mult = math.exp(info.carry_rate * rem_T)
        # Reconcile clamped carry_rate against exact market forward at T+0 while decaying smoothly to 0 at expiry
        f_clamped_0 = (self.spot - pv_div_0) * math.exp(info.carry_rate * info.T)
        basis_0 = info.forward - f_clamped_0
        basis_rem = basis_0 * (rem_T / info.T) if info.T > 1e-9 else 0.0

        if isinstance(S, np.ndarray):
            return np.maximum(1e-4, (S - pv_rem_div) * carry_mult + basis_rem)
        return max(1e-4, (float(S) - pv_rem_div) * carry_mult + basis_rem)

    def dF_dS(self, expiration: str, days_forward: float) -> float:
        info = self.by_exp.get(expiration)
        if info is None:
            return 1.0
        rem_T = max(info.dte - days_forward, 0.0) / 365.0
        return math.exp(info.carry_rate * rem_T) if rem_T > 1e-9 else 1.0

    def to_dict(self) -> dict:
        return {
            "spot": round(self.spot, 4),
            "risk_free_rate": self.risk_free_rate,
            "dividends": [
                {
                    "div_date": d.div_date,
                    "dte": round(d.dte, 4),
                    "T": round(d.T, 6),
                    "amount": round(d.amount, 4),
                }
                for d in self.dividends
            ],
            "expirations": {
                k: {
                    "expiration": v.expiration,
                    "dte": round(v.dte, 4),
                    "T": round(v.T, 6),
                    "forward": round(v.forward, 4),
                    "carry_rate": round(v.carry_rate, 6),
                    "implied_div_date": v.implied_div_date,
                    "implied_div_dte": round(v.implied_div_dte, 4) if v.implied_div_dte is not None else None,
                    "implied_div_amount": round(v.implied_div_amount, 4),
                    "cumulative_div_amount": round(v.cumulative_div_amount, 4),
                    "atm_iv": round(v.atm_iv, 6),
                    "parity_residuals": {sk: round(sv, 5) for sk, sv in v.parity_residuals.items()},
                }
                for k, v in self.by_exp.items()
            },
            "quote_hygiene": dict(self.quote_hygiene),
        }


def classify_data_source(sources: Sequence[str]) -> str:
    """Classifies aggregate provenance across legs/marks: LIVE, SYNTHETIC, or MIXED."""
    norm = set()
    for s in sources:
        up = (s or "").strip().upper()
        if up in ("TASTYTRADE", "LIVE"):
            norm.add("LIVE")
        elif up == "MIXED":
            return "MIXED"
        elif up == "SYNTHETIC":
            norm.add("SYNTHETIC")
        elif up:
            norm.add(up)
    if not norm:
        return "SYNTHETIC"
    if norm == {"LIVE"}:
        return "LIVE"
    if norm == {"SYNTHETIC"}:
        return "SYNTHETIC"
    return "MIXED"


@dataclass
class QuoteHygieneConfig:
    reject_zero_bid: bool = False
    max_quote_age_sec: float = 300.0
    reject_stale: bool = False
    min_ask: float = 0.0


@dataclass
class OptionContract:
    symbol: str
    expiration: str
    dte: float
    strike: float
    right: str  # "C" or "P"
    bid: float
    ask: float
    mid: float
    iv: float  # Calibrated Black-76 IV (decimal, e.g. 0.185)
    delta: float
    gamma: float
    theta: float
    vega: float
    oi: int = 500
    volume: int = 100
    forward: float = 0.0
    volga: float = 0.0
    vanna: float = 0.0
    quote_ts: Optional[str] = None
    bid_ts: Optional[str] = None
    ask_ts: Optional[str] = None
    underlying_ts: Optional[str] = None
    quote_age_sec: Optional[float] = None
    bid_age_sec: Optional[float] = None
    ask_age_sec: Optional[float] = None
    age_unknown: bool = False
    settlement_type: str = "PM"
    expires_at: Optional[str] = None
    iv_converged: bool = True
    data_source: str = "SYNTHETIC"
    one_sided: bool = False
    quote_flags: List[str] = field(default_factory=list)

    @property
    def weighted_vega(self) -> float:
        return self.vega * math.sqrt(30.0 / max(self.dte, 1.0))

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "expiration": self.expiration,
            "dte": round(self.dte, 4),
            "strike": round(self.strike, 2),
            "right": self.right,
            "bid": round(self.bid, 2),
            "ask": round(self.ask, 2),
            "mid": round(self.mid, 4),
            "iv": round(self.iv, 5),
            "delta": round(self.delta, 4),
            "gamma": round(self.gamma, 5),
            "theta": round(self.theta, 4),
            "vega": round(self.vega, 4),
            "volga": round(self.volga, 5),
            "vanna": round(self.vanna, 5),
            "weighted_vega": round(self.weighted_vega, 4),
            "oi": int(self.oi),
            "volume": int(self.volume),
            "forward": round(self.forward, 4),
            "quote_ts": self.quote_ts,
            "bid_ts": self.bid_ts,
            "ask_ts": self.ask_ts,
            "underlying_ts": self.underlying_ts,
            "quote_age_sec": round(self.quote_age_sec, 3) if self.quote_age_sec is not None else None,
            "bid_age_sec": round(self.bid_age_sec, 3) if self.bid_age_sec is not None else None,
            "ask_age_sec": round(self.ask_age_sec, 3) if self.ask_age_sec is not None else None,
            "age_unknown": bool(self.age_unknown),
            "settlement_type": self.settlement_type,
            "expires_at": self.expires_at,
            "data_source": self.data_source,
            "one_sided": bool(self.one_sided),
            "quote_flags": list(self.quote_flags),
        }


def validate_and_filter_quotes(
    contracts: Sequence[OptionContract],
    config: Optional[QuoteHygieneConfig] = None,
) -> Tuple[List[OptionContract], Dict[str, int]]:
    """
    Validates bid/ask hygiene (bid >= 0, ask > 0, bid <= ask), checks independent bid/ask
    timestamp freshness, flags/rejects zero-bid (one_sided), stale, future-timestamped, and
    unknown-age quotes, and returns (valid_contracts, hygiene_stats).
    """
    cfg = config or QuoteHygieneConfig()
    stats: Dict[str, int] = {
        "total_raw": len(contracts),
        "accepted": 0,
        "rejected_total": 0,
        "invalid_bid": 0,
        "invalid_ask": 0,
        "crossed": 0,
        "zero_bid_rejected": 0,
        "stale_rejected": 0,
        "unknown_age_rejected": 0,
        "one_sided_flagged": 0,
        "stale_flagged": 0,
        "unknown_age_flagged": 0,
        "future_ts_flagged": 0,
    }
    valid: List[OptionContract] = []
    for c in contracts:
        if not math.isfinite(c.bid) or c.bid < 0.0:
            stats["invalid_bid"] += 1
            stats["rejected_total"] += 1
            continue
        if not math.isfinite(c.ask) or c.ask <= 0.0 or c.ask < cfg.min_ask:
            stats["invalid_ask"] += 1
            stats["rejected_total"] += 1
            continue
        if c.bid > c.ask:
            stats["crossed"] += 1
            stats["rejected_total"] += 1
            continue

        flags: List[str] = [f for f in (c.quote_flags or []) if f not in ("stale", "one_sided", "unknown_age", "future_ts")]

        # Evaluate independent bid/ask ages if provided; worst side governs quote freshness.
        side_ages: List[float] = []
        has_future = False
        for a_val in (c.bid_age_sec, c.ask_age_sec):
            if a_val is not None:
                if not math.isfinite(a_val):
                    c.age_unknown = True
                elif a_val < -5.0:
                    has_future = True
                else:
                    side_ages.append(max(0.0, float(a_val)))

        if c.quote_age_sec is not None:
            if not math.isfinite(c.quote_age_sec):
                c.age_unknown = True
            elif c.quote_age_sec < -5.0:
                has_future = True
            else:
                side_ages.append(max(0.0, float(c.quote_age_sec)))

        # Missing one side when the other side is tracked marks age_unknown
        if (c.bid_age_sec is None) != (c.ask_age_sec is None):
            c.age_unknown = True

        # Live quotes with no finite timestamp at all have unknown freshness
        if (c.data_source or "").upper() == "LIVE" and not side_ages and not has_future:
            c.age_unknown = True

        eff_age: Optional[float] = max(side_ages) if side_ages else None
        if eff_age is not None:
            c.quote_age_sec = round(eff_age, 3)

        if has_future:
            flags.append("future_ts")
            stats["future_ts_flagged"] += 1

        is_stale = eff_age is not None and eff_age > cfg.max_quote_age_sec
        if is_stale:
            flags.append("stale")
            stats["stale_flagged"] += 1
            if cfg.reject_stale:
                stats["stale_rejected"] += 1
                stats["rejected_total"] += 1
                continue

        if c.age_unknown:
            flags.append("unknown_age")
            stats["unknown_age_flagged"] += 1
            if cfg.reject_stale:
                stats["unknown_age_rejected"] += 1
                stats["stale_rejected"] += 1
                stats["rejected_total"] += 1
                continue

        if has_future and cfg.reject_stale:
            stats["stale_rejected"] += 1
            stats["rejected_total"] += 1
            continue

        is_one_sided = c.bid == 0.0
        if is_one_sided:
            flags.append("one_sided")
            stats["one_sided_flagged"] += 1
            if cfg.reject_zero_bid:
                stats["zero_bid_rejected"] += 1
                stats["rejected_total"] += 1
                continue

        c.one_sided = is_one_sided
        c.quote_flags = flags
        c.mid = round(0.5 * (c.bid + c.ask), 4)
        valid.append(c)

    stats["accepted"] = len(valid)
    return valid, stats


# =============================================================================
# 2. IMPLIED-FORWARD BLACK-76 CORE MATH & EXACT IV SOLVER
# =============================================================================

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / SQRT_2))


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / SQRT_2PI


def norm_cdf_scalar(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def norm_pdf_scalar(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def _skew_t_constants(df: float = VRP_STUDENT_T_DF, skew: float = VRP_STUDENT_T_SKEW) -> Tuple[float, float, float]:
    """Hansen (1994) standardized Skewed Student-t constants (exact mean=0, variance=1)."""
    nu = max(float(df), 2.5)
    lam = max(-0.95, min(0.95, float(skew)))
    c = math.gamma((nu + 1.0) * 0.5) / (math.sqrt(math.pi * (nu - 2.0)) * math.gamma(nu * 0.5))
    a = 4.0 * lam * c * ((nu - 2.0) / (nu - 1.0))
    b = math.sqrt(max(1e-12, 1.0 + 3.0 * lam * lam - a * a))
    return a, b, c


def skew_t_pdf(
    z: np.ndarray,
    df: float = VRP_STUDENT_T_DF,
    skew: float = VRP_STUDENT_T_SKEW,
) -> np.ndarray:
    """Standardized Hansen Skewed Student-t PDF (df=5, left skew=-0.35 -> fat crash tail, mean=0, std=1)."""
    nu = max(float(df), 2.5)
    lam = max(-0.95, min(0.95, float(skew)))
    a, b, c = _skew_t_constants(nu, lam)
    thresh = -a / b
    scale = np.where(z < thresh, 1.0 - lam, 1.0 + lam)
    u = (b * z + a) / scale
    return b * c * np.power(1.0 + (u * u) / (nu - 2.0), -0.5 * (nu + 1.0))


def _student_t5_cdf_scalar(t: float) -> float:
    """Exact closed-form CDF of standard Student-t with df = 5 (matches TS bit-for-bit)."""
    s5 = math.sqrt(5.0)
    theta = math.atan(t / s5)
    denom = 5.0 + t * t
    sin_cos = (t * s5) / denom
    sin_cos3 = (5.0 * s5 * t) / (denom * denom)
    return 0.5 + (theta + sin_cos + (2.0 / 3.0) * sin_cos3) / math.pi


def skew_t_cdf_scalar(
    z: float,
    df: float = VRP_STUDENT_T_DF,
    skew: float = VRP_STUDENT_T_SKEW,
) -> float:
    """Exact analytical CDF of Hansen Skewed Student-t (exact closed-form for df=5)."""
    nu = max(float(df), 2.5)
    lam = max(-0.95, min(0.95, float(skew)))
    a, b, _ = _skew_t_constants(nu, lam)
    thresh = -a / b
    sqrt_factor = math.sqrt(nu / (nu - 2.0))
    if abs(nu - 5.0) < 1e-9:
        if z < thresh:
            t_val = sqrt_factor * ((b * z + a) / (1.0 - lam))
            return max(0.0, min(1.0, (1.0 - lam) * _student_t5_cdf_scalar(t_val)))
        t_val = sqrt_factor * ((b * z + a) / (1.0 + lam))
        return max(0.0, min(1.0, -lam + (1.0 + lam) * _student_t5_cdf_scalar(t_val)))
    # Generic fallback via scipy.stats.t if non-5 df is requested
    from scipy.stats import t as student_t_dist
    if z < thresh:
        t_val = sqrt_factor * ((b * z + a) / (1.0 - lam))
        return max(0.0, min(1.0, float((1.0 - lam) * student_t_dist.cdf(t_val, nu))))
    t_val = sqrt_factor * ((b * z + a) / (1.0 + lam))
    return max(0.0, min(1.0, float(-lam + (1.0 + lam) * student_t_dist.cdf(t_val, nu))))


def black76_price_scalar(
    F: float,
    K: float,
    T: float,
    sigma: float,
    right: str,
    r: float = RISK_FREE_RATE,
) -> float:
    """Exact scalar Black-76 option price given forward F and time T (in years)."""
    is_call = right == "C"
    if T <= 1e-8:
        return max(F - K, 0.0) if is_call else max(K - F, 0.0)

    disc = math.exp(-r * T)
    if sigma <= 1e-6 or F <= 1e-8 or K <= 1e-8:
        return disc * (max(F - K, 0.0) if is_call else max(K - F, 0.0))

    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T

    if is_call:
        return max(0.0, disc * (F * norm_cdf_scalar(d1) - K * norm_cdf_scalar(d2)))
    return max(0.0, disc * (K * norm_cdf_scalar(-d2) - F * norm_cdf_scalar(-d1)))


def black76_price_vec(
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    is_call: np.ndarray,
    r: float = RISK_FREE_RATE,
) -> np.ndarray:
    """Vectorized Black-76 price supporting arbitrary broadcast shapes."""
    T_safe = np.maximum(T, 1e-8)
    sig_safe = np.maximum(sigma, 1e-5)
    F_safe = np.maximum(F, 1e-6)
    K_safe = np.maximum(K, 1e-6)

    sqrt_T = np.sqrt(T_safe)
    vol_sqrt_T = sig_safe * sqrt_T
    d1 = (np.log(F_safe / K_safe) + 0.5 * sig_safe * sig_safe * T_safe) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    disc = np.exp(-r * T_safe)

    call_p = disc * (F_safe * norm_cdf(d1) - K_safe * norm_cdf(d2))
    put_p = disc * (K_safe * norm_cdf(-d2) - F_safe * norm_cdf(-d1))
    intrinsic = np.where(is_call, np.maximum(F_safe - K_safe, 0.0), np.maximum(K_safe - F_safe, 0.0))
    val = np.where(is_call, call_p, put_p)
    return np.maximum(0.0, np.where(T <= 1e-7, intrinsic, val))


def black76_full_greeks_scalar(
    F: float,
    K: float,
    dte: float,
    sigma: float,
    right: str,
    r: float = RISK_FREE_RATE,
    dF_dS: float = 1.0,
    carry_rate: float = RISK_FREE_RATE,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Analytical Black-76 price and spot-referenced Greeks including Volga (Vomma) & Vanna:
    Returns (price, delta_spot, gamma_spot, theta_per_day, vega_per_1pct, volga_per_1pct_sq, vanna_per_1pct).
    """
    is_call = right == "C"
    if dte <= 1e-6:
        intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
        if is_call:
            delta = 1.0 if F > K else (0.5 if abs(F - K) < 1e-6 else 0.0)
        else:
            delta = -1.0 if F < K else (-0.5 if abs(F - K) < 1e-6 else 0.0)
        return intrinsic, delta, 0.0, 0.0, 0.0, 0.0, 0.0

    T = max(dte, 1e-5) / 365.0
    sig = max(sigma, 1e-4)
    F_safe = max(F, 1e-4)
    K_safe = max(K, 1e-4)
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sig * sqrt_T
    d1 = (math.log(F_safe / K_safe) + 0.5 * sig * sig * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T

    nd1 = norm_cdf_scalar(d1)
    nd2 = norm_cdf_scalar(d2)
    pdf_d1 = norm_pdf_scalar(d1)
    disc = math.exp(-r * T)

    if is_call:
        price = max(0.0, disc * (F_safe * nd1 - K_safe * nd2))
        dV_dF = disc * nd1
    else:
        price = max(0.0, disc * (K_safe * (1.0 - nd2) - F_safe * (1.0 - nd1)))
        dV_dF = -disc * (1.0 - nd1)

    delta_spot = dV_dF * dF_dS
    d2V_dF2 = disc * pdf_d1 / (F_safe * vol_sqrt_T)
    gamma_spot = d2V_dF2 * (dF_dS * dF_dS)

    # Time derivative holding spot constant: dV/dT = -r*V + disc*F*sig*pdf(d1)/(2*sqrt_T) + dV/dF * (carry_rate * F)
    dV_dT = -r * price + disc * (F_safe * sig * pdf_d1) / (2.0 * sqrt_T) + dV_dF * (carry_rate * F_safe)
    theta_per_day = -dV_dT / 365.0
    vega_raw = disc * F_safe * pdf_d1 * sqrt_T
    vega_per_1pct = vega_raw / 100.0
    volga_per_1pct_sq = (vega_raw * d1 * d2 / sig) / 10000.0
    vanna_per_1pct = (-disc * pdf_d1 * (d2 / sig) * dF_dS) / 100.0

    return price, delta_spot, gamma_spot, theta_per_day, vega_per_1pct, volga_per_1pct_sq, vanna_per_1pct


def black76_greeks_scalar(
    F: float,
    K: float,
    dte: float,
    sigma: float,
    right: str,
    r: float = RISK_FREE_RATE,
    dF_dS: float = 1.0,
    carry_rate: float = RISK_FREE_RATE,
) -> Tuple[float, float, float, float, float]:
    """
    Analytical Black-76 price and spot-referenced Greeks:
    Returns (price, delta_spot, gamma_spot, theta_per_day, vega_per_1pct).
    """
    return black76_full_greeks_scalar(F, K, dte, sigma, right, r, dF_dS, carry_rate)[:5]


def solve_black76_iv_checked(
    target_price: float,
    F: float,
    K: float,
    T: float,
    right: str,
    r: float = RISK_FREE_RATE,
    initial_guess: float = 0.20,
    tol: float = 1e-5,
) -> Tuple[Optional[float], bool]:
    """
    Safeguarded Newton-Raphson + Bisection Black-76 implied volatility solver.
    Returns (iv, converged). Strictly returns (None, False) when target_price violates
    no-arbitrage bounds (below discounted intrinsic or above discounted upper bound) or
    when the solver cannot reproduce target_price within `tol`.
    """
    if not (math.isfinite(target_price) and math.isfinite(F) and math.isfinite(K) and math.isfinite(T)):
        return None, False
    if T <= 1e-7 or F <= 1e-6 or K <= 1e-6 or target_price < 0.0:
        return None, False

    disc = math.exp(-r * T)
    intrinsic_disc = disc * (max(F - K, 0.0) if right == "C" else max(K - F, 0.0))
    upper_bound_price = disc * F if right == "C" else disc * K

    if target_price < intrinsic_disc - 1e-6:
        return None, False
    if target_price > upper_bound_price - 1e-6:
        return None, False
    if target_price <= intrinsic_disc + 1e-7:
        # Pure intrinsic quote has zero time value -> IV is unidentifiable / boundary
        return None, False

    lo = 1e-4
    hi = 5.0
    p_lo = black76_price_scalar(F, K, T, lo, right, r)
    p_hi = black76_price_scalar(F, K, T, hi, right, r)
    if target_price < p_lo - tol or target_price > p_hi + tol:
        return None, False

    sigma = float(min(max(initial_guess if (math.isfinite(initial_guess) and initial_guess > 0.005) else 0.20, lo), hi))
    sqrt_T = math.sqrt(T)

    for _ in range(50):
        p = black76_price_scalar(F, K, T, sigma, right, r)
        diff = p - target_price
        if abs(diff) < 1e-7:
            return sigma, True
        if diff > 0:
            hi = sigma
        else:
            lo = sigma

        d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_T)
        vega_raw = disc * F * norm_pdf_scalar(d1) * sqrt_T
        if vega_raw > 1e-8:
            cand = sigma - diff / vega_raw
            if lo < cand < hi:
                sigma = cand
            else:
                sigma = 0.5 * (lo + hi)
        else:
            sigma = 0.5 * (lo + hi)

    mid_sig = 0.5 * (lo + hi)
    final_err = abs(black76_price_scalar(F, K, T, mid_sig, right, r) - target_price)
    if final_err <= max(tol, 1e-4 * max(target_price, 1.0)):
        return mid_sig, True
    return None, False


def solve_black76_iv(
    target_price: float,
    F: float,
    K: float,
    T: float,
    right: str,
    r: float = RISK_FREE_RATE,
    initial_guess: float = 0.20,
) -> Optional[float]:
    """
    Safeguarded Black-76 implied volatility solver.
    Returns None instead of silently clamping to 0.001 or 4.99 on unsolvable/out-of-bounds quotes.
    """
    iv, ok = solve_black76_iv_checked(target_price, F, K, T, right, r, initial_guess)
    return iv if ok else None


# =============================================================================
# 3. IMPLIED FORWARD & DISCRETE DIVIDEND EXTRACTION + CHAIN CALIBRATION
# =============================================================================

def calibrate_chain_black76(
    spot: float,
    contracts: List[OptionContract],
    r: float = RISK_FREE_RATE,
    today_ref: Optional[date] = None,
) -> Tuple[ForwardCurve, List[OptionContract]]:
    """
    1. Extracts market implied forward F_e for every expiration via median ATM Put-Call parity
       across the 3 closest strikes where both Call and Put exist:
         F_e = median_{K in ATM_3}(K + (C_mid(K) - P_mid(K)) * exp(r * T_e))
    2. Detects discrete ex-dividend jumps automatically when:
         F_next - F_prev * exp(r * dT) < -min_jump
       (including between spot at t=0 and the first expiration).
    3. Records independent per-strike Put-Call-Forward parity residuals |C - P - df*(F - K)|.
    4. Solves exact Black-76 IV and spot-referenced Greeks, flagging unconverged/arbitrage quotes.
    """
    if today_ref is None:
        today_ref = market_anchor().date()

    by_exp: Dict[str, List[OptionContract]] = {}
    for c in contracts:
        by_exp.setdefault(c.expiration, []).append(c)

    sorted_exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)

    raw_forwards: List[Tuple[str, float, float, float, Dict[str, float]]] = []
    for exp in sorted_exps:
        opts = by_exp[exp]
        dte = max(float(opts[0].dte), 1e-4)
        T = dte / 365.0
        disc = math.exp(-r * T)
        calls_by_k = {round(o.strike, 4): o for o in opts if o.right == "C" and o.mid > 0}
        puts_by_k = {round(o.strike, 4): o for o in opts if o.right == "P" and o.mid > 0}
        common_k = sorted(set(calls_by_k.keys()) & set(puts_by_k.keys()), key=lambda k: abs(k - spot))

        if common_k:
            atm_3 = common_k[:3]
            f_samples = [
                k + (calls_by_k[k].mid - puts_by_k[k].mid) * math.exp(r * T)
                for k in atm_3
            ]
            F_e = float(np.median(f_samples))
        else:
            F_e = spot * math.exp(r * T)

        F_e = max(F_e, 0.01)
        parity_res: Dict[str, float] = {}
        for k in common_k:
            pcp_err = abs((calls_by_k[k].mid - puts_by_k[k].mid) - disc * (F_e - k))
            parity_res[f"{k:g}"] = round(pcp_err, 5)

        raw_forwards.append((exp, dte, T, F_e, parity_res))

    dividends: List[DiscreteDividendEvent] = []
    prev_T = 0.0
    prev_dte = 0.0
    prev_F = spot
    min_jump = max(0.35, 0.0015 * spot)

    exp_div_step: Dict[str, Tuple[Optional[str], Optional[float], float]] = {}

    for idx, (exp, dte, T, F_e, _) in enumerate(raw_forwards):
        # Never infer a discrete dividend at idx == 0 by comparing F_0 against equity `spot`:
        # weekend / after-hours quote lag between equity spot and option midpoints would
        # hallucinate a fake ex-dividend at 0.5 * front_dte (e.g. 1d 12h on a 3d chain) and
        # cause a discontinuous jump when scrubbing across 1d 12h. Real discrete dividends
        # appear as persistent forward drops between consecutive option expirations (idx >= 1).
        if idx == 0:
            exp_div_step[exp] = (None, None, 0.0)
            prev_T = T
            prev_dte = dte
            prev_F = F_e
            continue

        dT = max(T - prev_T, 0.0)
        expected_no_div_F = prev_F * math.exp(r * dT)
        jump = F_e - expected_no_div_F

        persists = False
        if jump < -min_jump:
            if idx + 1 < len(raw_forwards):
                _, _, T_next, F_next, _ = raw_forwards[idx + 1]
                persisted_jump = F_next - prev_F * math.exp(r * max(T_next - prev_T, 0.0))
                persists = persisted_jump < -min_jump
            else:
                persists = jump < -max(0.65, 0.0025 * spot)

        if jump < -min_jump and persists:
            div_dte = 0.5 * (prev_dte + dte)
            div_T = div_dte / 365.0
            div_amount = (-jump) * math.exp(-r * max(T - div_T, 0.0))
            div_date_str = (today_ref + timedelta(days=int(round(div_dte)))).isoformat()
            div_ev = DiscreteDividendEvent(
                div_date=div_date_str,
                dte=div_dte,
                T=div_T,
                amount=div_amount,
            )
            dividends.append(div_ev)
            exp_div_step[exp] = (div_date_str, div_dte, div_amount)
            prev_T = T
            prev_dte = dte
            prev_F = F_e
        else:
            exp_div_step[exp] = (None, None, 0.0)
            if jump >= -min_jump:
                prev_T = T
                prev_dte = dte
                prev_F = F_e

    curve_map: Dict[str, ExpirationForwardInfo] = {}
    for exp, dte, T, F_e, parity_res in raw_forwards:
        pv_divs = sum(d.amount * math.exp(-r * d.T) for d in dividends if d.dte <= dte + 1e-6)
        cum_divs = sum(d.amount for d in dividends if d.dte <= dte + 1e-6)
        stripped_spot = max(spot - pv_divs, 1e-4)
        carry_rate_raw = math.log(max(F_e, 1e-4) / stripped_spot) / T if T > 1e-7 else r
        carry_rate = max(r - 0.04, min(r + 0.04, carry_rate_raw))
        div_date_str, div_dte, step_div_amt = exp_div_step[exp]

        latest_div = next((d for d in reversed(dividends) if d.dte <= dte + 1e-6), None)
        curve_map[exp] = ExpirationForwardInfo(
            expiration=exp,
            dte=dte,
            T=T,
            forward=F_e,
            carry_rate=carry_rate,
            implied_div_date=div_date_str or (latest_div.div_date if latest_div else None),
            implied_div_dte=div_dte if div_dte is not None else (latest_div.dte if latest_div else None),
            implied_div_amount=step_div_amt,
            cumulative_div_amount=cum_divs,
            parity_residuals=parity_res,
        )

    curve = ForwardCurve(spot=spot, risk_free_rate=r, by_exp=curve_map, dividends=dividends)

    # Calibrate every contract's Black-76 IV and spot-referenced Greeks
    for exp, opts in by_exp.items():
        info = curve.by_exp[exp]
        dF_dS = curve.dF_dS(exp, 0.0)
        for c in opts:
            c.forward = info.forward
            iv_solved, converged = solve_black76_iv_checked(
                c.mid, info.forward, c.strike, info.T, c.right, r, c.iv
            )
            c.iv_converged = converged
            if converged and iv_solved is not None:
                eff_iv = iv_solved
                if "iv_unconverged" in c.quote_flags:
                    c.quote_flags = [f for f in c.quote_flags if f != "iv_unconverged"]
            else:
                # Preserve prior hint (or fallback 0.20) for display while flagging unconverged
                eff_iv = c.iv if (math.isfinite(c.iv) and 0.01 <= c.iv <= 3.0) else 0.20
                if "iv_unconverged" not in c.quote_flags:
                    c.quote_flags.append("iv_unconverged")

            _, delta, gamma, theta, vega, volga, vanna = black76_full_greeks_scalar(
                info.forward,
                c.strike,
                info.dte,
                eff_iv,
                c.right,
                r,
                dF_dS=dF_dS,
                carry_rate=info.carry_rate,
            )
            c.iv = eff_iv
            c.delta = delta
            c.gamma = gamma
            c.theta = theta
            c.vega = vega
            c.volga = volga
            c.vanna = vanna

        converged_opts = [o for o in opts if o.iv_converged] or opts
        min_k_dist = min(abs(o.strike - info.forward) for o in converged_opts)
        atm_opts = [o for o in converged_opts if abs(abs(o.strike - info.forward) - min_k_dist) < 1e-6]
        info.atm_iv = float(np.mean([o.iv for o in atm_opts]))

    return curve, contracts


# =============================================================================
# 4. PER-EXPIRATION CUMULATIVE DEFINED-RISK & BROKER BPR ENGINE
# =============================================================================

def verify_cumulative_defined_risk(
    legs: Sequence[Tuple[OptionContract, int]],
) -> Tuple[bool, List[dict]]:
    """
    Strictly verifies defined risk across EVERY expiration E_1 < E_2 < ... < E_m:
      sum_{exp_i >= E_k, right == 'C'} q_i >= 0
      sum_{exp_i >= E_k, right == 'P'} q_i >= 0
    Bans naked reverse calendars where an earlier-expiring long leg covers a back-month short.
    """
    if not legs:
        return True, []

    exp_dte_map: Dict[str, float] = {}
    for c, q in legs:
        if q != 0:
            exp_dte_map[c.expiration] = c.dte

    sorted_exps = sorted(exp_dte_map.keys(), key=lambda e: (exp_dte_map[e], e))
    diagnostics = []
    all_ok = True

    for ek in sorted_exps:
        dte_k = exp_dte_map[ek]
        cum_calls = sum(
            q for c, q in legs if q != 0 and c.right == "C" and (c.dte > dte_k + 1e-6 or c.expiration >= ek)
        )
        cum_puts = sum(
            q for c, q in legs if q != 0 and c.right == "P" and (c.dte > dte_k + 1e-6 or c.expiration >= ek)
        )
        if cum_calls < 0 or cum_puts < 0:
            all_ok = False
        diagnostics.append(
            {
                "expiration": ek,
                "dte": round(dte_k, 2),
                "cum_calls": int(cum_calls),
                "cum_puts": int(cum_puts),
                "ok": cum_calls >= 0 and cum_puts >= 0,
            }
        )

    return all_ok, diagnostics


def _pair_spread_width_by_exp(
    legs: Sequence[Tuple[OptionContract, int]], right: str
) -> Tuple[Optional[Dict[str, float]], float]:
    """
    Matches every short leg from latest expiration backwards with a covering long leg
    whose expiration >= short leg's expiration.
    Returns (same_exp_width_by_exp, cross_exp_penalty), or (None, 1e9) if uncovered.
    """
    shorts: List[OptionContract] = []
    longs: List[OptionContract] = []
    for c, q in legs:
        if c.right != right or q == 0:
            continue
        if q < 0:
            shorts.extend([c] * (-q))
        else:
            longs.extend([c] * q)

    if not shorts:
        return {}, 0.0

    if right == "C":
        shorts.sort(key=lambda c: (-c.dte, c.strike))
        avail_longs = sorted(longs, key=lambda c: (c.dte, c.strike))
    else:
        shorts.sort(key=lambda c: (-c.dte, -c.strike))
        avail_longs = sorted(longs, key=lambda c: (c.dte, -c.strike))

    same_exp_widths: Dict[str, float] = {}
    cross_exp_penalty = 0.0

    for sc in shorts:
        candidates = [
            (idx, lc)
            for idx, lc in enumerate(avail_longs)
            if lc.dte + 1e-6 >= sc.dte and lc.expiration >= sc.expiration
        ]
        if not candidates:
            return None, 1e9

        best_idx, best_lc = min(
            candidates,
            key=lambda item: (
                0 if item[1].expiration == sc.expiration else 1,
                max(0.0, (item[1].strike - sc.strike) if right == "C" else (sc.strike - item[1].strike)),
                abs(item[1].strike - sc.strike),
            ),
        )
        avail_longs.pop(best_idx)

        if right == "C":
            width_diff = (best_lc.strike - sc.strike) * 100.0
        else:
            width_diff = (sc.strike - best_lc.strike) * 100.0

        if best_lc.expiration == sc.expiration:
            same_exp_widths[sc.expiration] = same_exp_widths.get(sc.expiration, 0.0) + width_diff
        else:
            cross_exp_penalty += max(0.0, width_diff)

    clamped_same = {exp: max(0.0, w) for exp, w in same_exp_widths.items()}
    return clamped_same, cross_exp_penalty


def _pair_spread_width_penalty(
    legs: Sequence[Tuple[OptionContract, int]], right: str
) -> float:
    same_by_exp, cross_pen = _pair_spread_width_by_exp(legs, right)
    if same_by_exp is None:
        return 1e9
    return sum(same_by_exp.values()) + cross_pen


@dataclass
class CapitalBreakdown:
    is_defined_risk: bool
    net_debit: float
    estimated_broker_bpr: Optional[float]
    modelled_worst_loss: Optional[float]
    stress_loss_12pct_crush: Optional[float]
    capital: Optional[float]
    theoretical_max_loss: Optional[float] = None


def compute_capital_breakdown(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: Optional[ForwardCurve] = None,
) -> CapitalBreakdown:
    """
    Enforces strict per-expiration cumulative defined risk AND reports:
      - net_debit: mid-based entry debit/credit in USD
      - estimated_broker_bpr: net_debit + sum_E max(call_width_E, put_width_E) + cross_exp_penalties
        (uses max(call, put) ONLY within the same expiration; sums across distinct expirations!)
      - modelled_worst_loss: pathwise worst loss evaluated across EVERY distinct leg expiration
      - stress_loss_12pct_crush: same multi-expiry stress with -12% IV crush on surviving longs
      - theoretical_max_loss: conservative pathwise upper bound across all expirations/paths
      - capital: max(estimated_broker_bpr, theoretical_max_loss, max(net_debit, 0), 50.0)
      - Returns None for capital/BPR/losses when is_defined_risk is False (never fabricates finite risk).
    """
    active = [(c, int(q)) for c, q in legs if int(q) != 0]
    net_debit = sum(c.mid * q for c, q in active) * 100.0
    if not active:
        return CapitalBreakdown(True, 0.0, 0.0, 0.0, 0.0, 50.0, 0.0)

    is_defined, _ = verify_cumulative_defined_risk(active)
    if not is_defined:
        return CapitalBreakdown(False, round(net_debit, 2), None, None, None, None, None)

    call_same_by_exp, call_cross = _pair_spread_width_by_exp(active, "C")
    put_same_by_exp, put_cross = _pair_spread_width_by_exp(active, "P")
    if call_same_by_exp is None or put_same_by_exp is None:
        return CapitalBreakdown(False, round(net_debit, 2), None, None, None, None, None)

    # Within the same expiration, calls and puts cannot both finish ITM simultaneously;
    # across DISTINCT expirations, spot can hit call max-loss at E1 and put max-loss at E2 -> SUM!
    all_exps = sorted(set(call_same_by_exp.keys()) | set(put_same_by_exp.keys()))
    same_exp_collateral_map: Dict[str, float] = {
        e: max(call_same_by_exp.get(e, 0.0), put_same_by_exp.get(e, 0.0)) for e in all_exps
    }
    spread_collateral = sum(same_exp_collateral_map.values()) + call_cross + put_cross

    # Dense stress grid including all leg strikes + extreme crashes and melt-ups
    strike_pts = np.array(sorted({c.strike for c, _ in active}), dtype=float)
    S_grid = np.unique(
        np.concatenate(
            [
                np.array([max(0.5, spot * 0.15), spot * 0.40, spot * 0.65]),
                np.linspace(spot * 0.75, spot * 1.25, 101),
                np.array([spot * 1.45, spot * 1.80, spot * 2.50]),
                strike_pts,
            ]
        )
    )

    r = curve.risk_free_rate if curve else RISK_FREE_RATE
    distinct_exps = sorted(
        list({(c.dte, c.expiration) for c, _ in active}),
        key=lambda x: (x[0], x[1]),
    )

    # Precompute worst single-expiry intrinsic liability for legs expiring strictly before horizon t_k
    worst_loss_base = 0.0
    worst_loss_crush = 0.0

    for idx_e, (eval_dte, _eval_exp) in enumerate(distinct_exps):
        # Cumulative worst same-expiry settlement liability from strictly earlier expirations.
        # Front shorts paired with surviving back longs (calendars/diagonals) are already hedged
        # at idx_e=0 and bounded by call_cross + put_cross; they cannot settle unhedged at 2.5*spot.
        prior_expired_liability = sum(
            same_exp_collateral_map.get(p_exp, 0.0) for _, p_exp in distinct_exps[:idx_e]
        )

        val_base = np.zeros_like(S_grid)
        val_crush = np.zeros_like(S_grid)

        for c, q in active:
            if c.dte < eval_dte - 1e-6:
                continue  # Already settled at its earlier expiration
            rem_dte = max(c.dte - eval_dte, 0.0)
            rem_T = rem_dte / 365.0
            F_grid = (
                curve.project_forward(c.expiration, S_grid, eval_dte)
                if curve is not None
                else S_grid * math.exp(r * rem_T)
            )
            k_arr = np.full_like(S_grid, c.strike)
            t_arr = np.full_like(S_grid, rem_T)
            is_c = np.full_like(S_grid, c.right == "C", dtype=bool)

            sig_base = np.full_like(S_grid, max(c.iv, 0.04))
            p_base = black76_price_vec(F_grid, k_arr, t_arr, sig_base, is_c, r)
            val_base += q * p_base * 100.0

            if rem_T > 0.0 and q > 0:
                sig_crush = np.full_like(S_grid, max(c.iv * 0.88, 0.04))
                p_crush = black76_price_vec(F_grid, k_arr, t_arr, sig_crush, is_c, r)
                val_crush += q * p_crush * 100.0
            else:
                val_crush += q * p_base * 100.0

        loss_base_k = max(0.0, float(-np.min(val_base - prior_expired_liability - net_debit)))
        loss_crush_k = max(0.0, float(-np.min(val_crush - prior_expired_liability - net_debit)))
        worst_loss_base = max(worst_loss_base, loss_base_k)
        worst_loss_crush = max(worst_loss_crush, loss_crush_k)

    estimated_broker_bpr = max(0.0, net_debit + spread_collateral, max(net_debit, 0.0))
    theoretical_max_loss = max(
        estimated_broker_bpr,
        worst_loss_base,
        worst_loss_crush,
        max(net_debit, 0.0),
    )
    capital = max(theoretical_max_loss, 50.0)
    return CapitalBreakdown(
        is_defined_risk=True,
        net_debit=round(net_debit, 2),
        estimated_broker_bpr=round(estimated_broker_bpr, 2),
        modelled_worst_loss=round(worst_loss_base, 2),
        stress_loss_12pct_crush=round(worst_loss_crush, 2),
        capital=round(capital, 2),
        theoretical_max_loss=round(theoretical_max_loss, 2),
    )


def estimate_defined_risk_capital(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: Optional[ForwardCurve] = None,
) -> Tuple[Optional[float], bool]:
    """
    Enforces strict per-expiration cumulative defined risk AND accurate broker BPR.
    Returns (capital, is_defined_risk); capital is None when undefined risk.
    """
    bd = compute_capital_breakdown(legs, spot, curve)
    return bd.capital, bd.is_defined_risk


# =============================================================================
# 5. VECTORIZED STRUCTURE PRICING (SPOT-VOL + TERM TILT + PER-LEG IV)
# =============================================================================

def price_structure_grid(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    S_grid: np.ndarray,
    days_forward: float,
    curve: Optional[ForwardCurve] = None,
    spot_vol_beta: float = -1.2,
    manual_iv_shift: float = 0.0,
    term_tilt: float = 0.0,
    per_leg_iv_offsets: Optional[Dict[str, float]] = None,
    entry_slippage_frac: float = 0.30,
    exit_slippage_frac: float = 0.15,
    custom_entry_cost: Optional[float] = None,
    trading_hours_only: bool = False,
    time_anchor: Optional[datetime] = None,
    front_iv_shift: float = 0.0,
    back_iv_shift: float = 0.0,
    put_iv_shift: float = 0.0,
    call_iv_shift: float = 0.0,
    front_ref: Optional[Tuple[float, float]] = None,
    commission_per_contract: Optional[float] = None,
) -> np.ndarray:
    """
    Computes realistic P&L across S_grid at T + days_forward using Implied-Forward Black-76.
    `front_ref=(front_dte, front_atm_iv)` pins the forward-variance reference so that a single
    leg's P&L column is EXACTLY the additive contribution it makes inside a larger structure
    (used by the MILP to build linear scenario rows that match `evaluate_candidate`).
    Details:
      - Per-expiration forward projection F_e(S, days_forward) accounting for crossed dividends
      - Spot-vol correlation beta scaled by min(1.6, sqrt(30 / max(DTE, 5)))
      - Optional term-structure tilt, tenor twist (front/back IV shifts), and skew (put/call IV shifts)
      - Entry/exit bid-ask slippage + realistic commissions ($0.65/contract/side when slippage enabled)
    """
    frictionless = entry_slippage_frac <= 0.0 and exit_slippage_frac <= 0.0
    comm_side = (
        0.0
        if (commission_per_contract is None and frictionless)
        else (COMMISSION_PER_CONTRACT if commission_per_contract is None else max(0.0, float(commission_per_contract)))
    )

    if custom_entry_cost is not None:
        entry_cost = custom_entry_cost
    else:
        entry_cost = 0.0
        for c, q in legs:
            if q == 0:
                continue
            half_sp = max(0.0, (c.ask - c.bid) * 0.5)
            fill = c.mid + (entry_slippage_frac * half_sp if q > 0 else -entry_slippage_frac * half_sp)
            entry_cost += q * fill * 100.0 + abs(q) * comm_side

    rel_move = (S_grid - spot) / max(spot, 1e-4)
    total_val = np.zeros_like(S_grid, dtype=float)
    r = curve.risk_free_rate if curve else RISK_FREE_RATE

    dtes = [c.dte for c, q in legs if q != 0]
    min_dte = min(dtes) if dtes else 1.0
    max_dte = max(dtes) if dtes else 30.0
    dte_span = max(max_dte - min_dte, 1.0)
    multi_exp = len(set(dtes)) > 1
    if front_ref is not None:
        front_dte, front_atm_iv = front_ref
    else:
        front_dte, front_atm_iv = front_reference(legs, curve, per_leg_iv_offsets)

    for c, q in legs:
        if q == 0:
            continue
        eff_days_fwd = effective_decay_days(days_forward, c.dte, trading_hours_only, time_anchor)
        rem_dte = max(c.dte - eff_days_fwd, 0.0)
        rem_T = rem_dte / 365.0
        F_grid = (
            curve.project_forward(c.expiration, S_grid, days_forward)
            if curve is not None
            else S_grid * math.exp(r * rem_T)
        )

        term_mult = min(1.6, math.sqrt(30.0 / max(c.dte, 5.0)))
        w_exp = (c.dte - min_dte) / dte_span if multi_exp else 0.0
        # Term tilt: +tilt raises front-month IV and lowers back-month IV linearly across structure span
        tilt_weight = 1.0 - 2.0 * w_exp if multi_exp else 0.0
        tenor_shift = (front_iv_shift * (1.0 - w_exp) + back_iv_shift * w_exp) if multi_exp else 0.0
        skew_shift = put_iv_shift if c.right == "P" else call_iv_shift

        leg_offset = per_leg_iv_offsets.get(c.symbol, 0.0) if per_leg_iv_offsets else 0.0
        back_atm_iv = (
            curve.by_exp[c.expiration].atm_iv
            if (curve is not None and c.expiration in curve.by_exp and curve.by_exp[c.expiration].atm_iv > 0)
            else None
        )
        base_iv = forward_variance_conserved_iv(
            c.iv + leg_offset,
            c.dte,
            front_dte,
            front_atm_iv,
            eff_days_fwd,
            back_atm_iv=back_atm_iv,
        )

        iv_delta = (
            (spot_vol_beta * rel_move) * term_mult
            + manual_iv_shift
            + term_tilt * tilt_weight
            + tenor_shift
            + skew_shift
        )
        sig_grid = np.clip(base_iv + iv_delta, 0.01, 2.50)

        is_c = np.full_like(S_grid, c.right == "C", dtype=bool)
        p = black76_price_vec(
            F_grid,
            np.full_like(S_grid, c.strike),
            np.full_like(S_grid, rem_T),
            sig_grid,
            is_c,
            r,
        )
        exit_drag = max(0.0, (c.ask - c.bid) * exit_slippage_frac) if rem_dte > 1e-6 else 0.0
        exit_comm = abs(q) * comm_side if rem_dte > 1e-6 else 0.0
        p_adj = np.maximum(0.0, p - exit_drag if q > 0 else p + exit_drag)
        total_val += q * p_adj * 100.0 - exit_comm

    return total_val - entry_cost


def _make_structure_scalar_and_grid_eval(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    days_forward: float,
    curve: Optional[ForwardCurve] = None,
    spot_vol_beta: float = -1.2,
    manual_iv_shift: float = 0.0,
    term_tilt: float = 0.0,
    entry_slippage_frac: float = 0.30,
    exit_slippage_frac: float = 0.15,
    front_iv_shift: float = 0.0,
    back_iv_shift: float = 0.0,
    put_iv_shift: float = 0.0,
    call_iv_shift: float = 0.0,
    trading_hours_only: bool = False,
    time_anchor: Optional[datetime] = None,
    commission_per_contract: Optional[float] = None,
):
    """Precomputes leg invariants for ultra-fast scalar Brent root-finding & vectorized evaluation."""
    r = curve.risk_free_rate if curve else RISK_FREE_RATE
    active = [(c, int(q)) for c, q in legs if int(q) != 0]
    dtes = [c.dte for c, _ in active]
    min_dte = min(dtes) if dtes else 1.0
    max_dte = max(dtes) if dtes else 30.0
    dte_span = max(max_dte - min_dte, 1.0)
    multi_exp = len(set(dtes)) > 1
    front_dte, front_atm_iv = front_reference(active, curve)

    frictionless = entry_slippage_frac <= 0.0 and exit_slippage_frac <= 0.0
    comm_side = (
        0.0
        if (commission_per_contract is None and frictionless)
        else (COMMISSION_PER_CONTRACT if commission_per_contract is None else max(0.0, float(commission_per_contract)))
    )

    entry_cost = 0.0
    leg_pre = []
    for c, q in active:
        half_sp = max(0.0, (c.ask - c.bid) * 0.5)
        fill = c.mid + (entry_slippage_frac * half_sp if q > 0 else -entry_slippage_frac * half_sp)
        entry_cost += q * fill * 100.0 + abs(q) * comm_side

        eff_days_fwd = effective_decay_days(days_forward, c.dte, trading_hours_only, time_anchor)
        rem_dte = max(c.dte - eff_days_fwd, 0.0)
        rem_T = rem_dte / 365.0
        term_mult = min(1.6, math.sqrt(30.0 / max(c.dte, 5.0)))
        w_exp = (c.dte - min_dte) / dte_span if multi_exp else 0.0
        tilt_weight = 1.0 - 2.0 * w_exp if multi_exp else 0.0
        tenor_shift = (front_iv_shift * (1.0 - w_exp) + back_iv_shift * w_exp) if multi_exp else 0.0
        skew_shift = put_iv_shift if c.right == "P" else call_iv_shift
        back_atm_iv = (
            curve.by_exp[c.expiration].atm_iv
            if (curve is not None and c.expiration in curve.by_exp and curve.by_exp[c.expiration].atm_iv > 0)
            else None
        )
        base_iv = forward_variance_conserved_iv(
            c.iv, c.dte, front_dte, front_atm_iv, eff_days_fwd, back_atm_iv=back_atm_iv
        )
        const_shift = manual_iv_shift + term_tilt * tilt_weight + tenor_shift + skew_shift
        exit_drag = max(0.0, (c.ask - c.bid) * exit_slippage_frac) if rem_dte > 1e-6 else 0.0
        exit_comm = abs(q) * comm_side if rem_dte > 1e-6 else 0.0
        leg_pre.append((c, q, rem_T, term_mult, base_iv, const_shift, exit_drag, exit_comm))

    inv_spot = 1.0 / max(spot, 1e-4)

    def eval_scalar(S: float) -> float:
        rel_move = (S - spot) * inv_spot
        total_val = 0.0
        for c, q, rem_T, term_mult, base_iv, const_shift, exit_drag, exit_comm in leg_pre:
            F = (
                float(curve.project_forward(c.expiration, S, days_forward))
                if curve is not None
                else S * math.exp(r * rem_T)
            )
            sig = min(2.50, max(0.01, base_iv + (spot_vol_beta * rel_move) * term_mult + const_shift))
            p = black76_price_scalar(F, c.strike, rem_T, sig, c.right, r)
            p_adj = max(0.0, p - exit_drag if q > 0 else p + exit_drag)
            total_val += q * p_adj * 100.0 - exit_comm
        return total_val - entry_cost

    def eval_grid(S_grid: np.ndarray) -> np.ndarray:
        return price_structure_grid(
            active,
            spot,
            S_grid,
            days_forward,
            curve=curve,
            spot_vol_beta=spot_vol_beta,
            manual_iv_shift=manual_iv_shift,
            term_tilt=term_tilt,
            entry_slippage_frac=entry_slippage_frac,
            exit_slippage_frac=exit_slippage_frac,
            custom_entry_cost=entry_cost,
            trading_hours_only=trading_hours_only,
            time_anchor=time_anchor,
            front_iv_shift=front_iv_shift,
            back_iv_shift=back_iv_shift,
            put_iv_shift=put_iv_shift,
            call_iv_shift=call_iv_shift,
            commission_per_contract=comm_side,
        )

    return eval_scalar, eval_grid


# =============================================================================
# 5B. EXACT BRENT ROOT-FINDING, TWO-SIDED ATM GEOMETRY, SCENARIOS & QUADRATURE
# =============================================================================

def brent_root(
    fn,
    a: float,
    b: float,
    fa: float,
    fb: float,
    tol: float = 1e-4,
    max_iter: int = 36,
) -> float:
    """Safeguarded Brent-Dekker root finder on bracket [a, b] where fa * fb <= 0."""
    if abs(fa) <= 1e-12:
        return float(a)
    if abs(fb) <= 1e-12:
        return float(b)
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c = a
    fc = fa
    mflag = True
    d = b - a
    for _ in range(max_iter):
        if abs(fb) <= 1e-9 or abs(b - a) <= tol:
            return float(b)
        if fa != fc and fb != fc:
            s = (
                (a * fb * fc) / ((fa - fb) * (fa - fc))
                + (b * fa * fc) / ((fb - fa) * (fb - fc))
                + (c * fa * fb) / ((fc - fa) * (fc - fb))
            )
        else:
            s = b - fb * (b - a) / (fb - fa)

        cond1 = not ((3.0 * a + b) / 4.0 < s < b or b < s < (3.0 * a + b) / 4.0)
        cond2 = mflag and abs(s - b) >= abs(b - c) * 0.5
        cond3 = (not mflag) and abs(s - b) >= abs(c - d) * 0.5
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol
        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False

        fs = float(fn(s))
        d = c
        c = b
        fc = fb
        if fa * fs < 0.0:
            b = s
            fb = fs
        else:
            a = s
            fa = fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa
    return float(b)


def find_atm_profit_interval(
    eval_fn,
    spot: float,
    lo_init: float,
    hi_init: float,
    n_side: int = 48,
    grid_eval_fn=None,
    strikes: Optional[Sequence[float]] = None,
) -> dict:
    """
    Finds the connected profitable interval [L, U] containing spot using bracketed Brent root-finding.
    Inserts leg strikes as extra sampling knots so narrow loss pockets around strikes are never skipped.
    If PnL(spot) <= 0, returns zero buffers (never picks a remote green island).
    If a boundary stays positive past [lo_init, hi_init], expands the domain once; if still
    positive, marks lower_censored / upper_censored = True rather than faking a breakeven.
    """
    atm_pnl = float(eval_fn(spot))
    if atm_pnl <= 0.0:
        return {
            "atm_profitable": False,
            "atm_pnl": atm_pnl,
            "lower_be": None,
            "upper_be": None,
            "lower_censored": False,
            "upper_censored": False,
            "lower_bound": spot,
            "upper_bound": spot,
            "downside_buffer_pct": 0.0,
            "upside_buffer_pct": 0.0,
            "symmetric_atm_buffer_pct": 0.0,
            "total_width_pct": 0.0,
            "buffer_asymmetry": 0.0,
        }

    lo_clamped = max(0.25, min(lo_init, spot * 0.99))
    hi_clamped = max(hi_init, spot * 1.01)

    extra_left = sorted(
        {float(k) for k in (strikes or []) if lo_clamped < float(k) < spot},
        reverse=True,
    )
    extra_right = sorted(
        {float(k) for k in (strikes or []) if spot < float(k) < hi_clamped}
    )

    left_raw = np.concatenate([np.linspace(spot, lo_clamped, n_side + 1), np.array(extra_left, dtype=float)])
    left_pts = np.sort(np.unique(left_raw))[::-1]
    right_raw = np.concatenate([np.linspace(spot, hi_clamped, n_side + 1), np.array(extra_right, dtype=float)])
    right_pts = np.sort(np.unique(right_raw))

    if grid_eval_fn is not None:
        left_vals = grid_eval_fn(left_pts[1:])
        right_vals = grid_eval_fn(right_pts[1:])
    else:
        left_vals = np.array([eval_fn(float(x)) for x in left_pts[1:]], dtype=float)
        right_vals = np.array([eval_fn(float(x)) for x in right_pts[1:]], dtype=float)

    # Walk left from spot
    lower_be: Optional[float] = None
    lower_censored = False
    lower_bound = lo_clamped
    prev_x = spot
    prev_f = atm_pnl
    for x, fx in zip(left_pts[1:], left_vals):
        xf = float(x)
        fxf = float(fx)
        if fxf <= 0.0:
            lower_be = brent_root(eval_fn, xf, prev_x, fxf, prev_f)
            lower_bound = lower_be
            break
        prev_x, prev_f = xf, fxf

    if lower_be is None:
        lo_exp = max(0.25, min(lo_clamped * 0.5, spot - 2.0 * (spot - lo_clamped)))
        if lo_exp < lo_clamped - 1e-4:
            exp_pts = np.linspace(lo_clamped, lo_exp, 17)[1:]
            exp_vals = grid_eval_fn(exp_pts) if grid_eval_fn is not None else [eval_fn(float(x)) for x in exp_pts]
            prev_x = lo_clamped
            prev_f = float(left_vals[-1])
            for x, fx in zip(exp_pts, exp_vals):
                xf, fxf = float(x), float(fx)
                if fxf <= 0.0:
                    lower_be = brent_root(eval_fn, xf, prev_x, fxf, prev_f)
                    lower_bound = lower_be
                    break
                prev_x, prev_f = xf, fxf
        if lower_be is None:
            lower_censored = True
            lower_bound = lo_exp

    # Walk right from spot
    upper_be: Optional[float] = None
    upper_censored = False
    upper_bound = hi_clamped
    prev_x = spot
    prev_f = atm_pnl
    for x, fx in zip(right_pts[1:], right_vals):
        xf = float(x)
        fxf = float(fx)
        if fxf <= 0.0:
            upper_be = brent_root(eval_fn, prev_x, xf, prev_f, fxf)
            upper_bound = upper_be
            break
        prev_x, prev_f = xf, fxf

    if upper_be is None:
        hi_exp = max(hi_clamped * 1.5, spot + 2.0 * (hi_clamped - spot))
        exp_pts = np.linspace(hi_clamped, hi_exp, 17)[1:]
        exp_vals = grid_eval_fn(exp_pts) if grid_eval_fn is not None else [eval_fn(float(x)) for x in exp_pts]
        prev_x = hi_clamped
        prev_f = float(right_vals[-1])
        for x, fx in zip(exp_pts, exp_vals):
            xf, fxf = float(x), float(fx)
            if fxf <= 0.0:
                upper_be = brent_root(eval_fn, prev_x, xf, prev_f, fxf)
                upper_bound = upper_be
                break
            prev_x, prev_f = xf, fxf
        if upper_be is None:
            upper_censored = True
            upper_bound = hi_exp

    downside_buf = max(0.0, (spot - lower_bound) / spot * 100.0)
    upside_buf = max(0.0, (upper_bound - spot) / spot * 100.0)
    sym_buf = min(downside_buf, upside_buf)
    total_w = downside_buf + upside_buf
    asym = abs(upside_buf - downside_buf) / max(total_w, 1e-9)

    return {
        "atm_profitable": True,
        "atm_pnl": atm_pnl,
        "lower_be": lower_be,
        "upper_be": upper_be,
        "lower_censored": lower_censored,
        "upper_censored": upper_censored,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "downside_buffer_pct": downside_buf,
        "upside_buffer_pct": upside_buf,
        "symmetric_atm_buffer_pct": sym_buf,
        "total_width_pct": total_w,
        "buffer_asymmetry": asym,
    }


def extract_green_intervals_and_breakevens(
    eval_fn,
    S_grid: np.ndarray,
    pnl_grid: np.ndarray,
    spot: float,
    atm_info: dict,
) -> Tuple[List[dict], List[float]]:
    """
    Finds all disjoint positive profit intervals and Brent-refined breakevens across S_grid.
    Uncrossed outer boundaries are marked lower_censored/upper_censored rather than emitted as breakevens.
    """
    n = len(S_grid)
    if n < 2:
        return [], []

    roots: List[float] = []
    for i in range(n - 1):
        y1 = float(pnl_grid[i])
        y2 = float(pnl_grid[i + 1])
        if (y1 <= 0.0 and y2 > 0.0) or (y1 >= 0.0 and y2 < 0.0):
            r = brent_root(eval_fn, float(S_grid[i]), float(S_grid[i + 1]), y1, y2)
            if not roots or abs(r - roots[-1]) > 1e-3:
                roots.append(r)

    # Check left/right outer boundaries if grid starts or ends positive
    left_root: Optional[float] = None
    left_censored = False
    if float(pnl_grid[0]) > 0.0:
        if atm_info.get("atm_profitable") and (not roots or spot <= roots[0]):
            left_root = atm_info["lower_be"]
            left_censored = bool(atm_info["lower_censored"])
        else:
            lo_start = float(S_grid[0])
            lo_exp = max(0.25, min(lo_start * 0.5, spot - 2.0 * (spot - lo_start)))
            if lo_exp < lo_start - 1e-4:
                prev_x, prev_f = lo_start, float(pnl_grid[0])
                for x in np.linspace(lo_start, lo_exp, 17)[1:]:
                    xf = float(x)
                    fxf = float(eval_fn(xf))
                    if fxf <= 0.0:
                        left_root = brent_root(eval_fn, xf, prev_x, fxf, prev_f)
                        break
                    prev_x, prev_f = xf, fxf
            if left_root is None:
                left_censored = True

    right_root: Optional[float] = None
    right_censored = False
    if float(pnl_grid[-1]) > 0.0:
        if atm_info.get("atm_profitable") and (not roots or spot >= roots[-1]):
            right_root = atm_info["upper_be"]
            right_censored = bool(atm_info["upper_censored"])
        else:
            hi_start = float(S_grid[-1])
            hi_exp = max(hi_start * 1.5, spot + 2.0 * (hi_start - spot))
            prev_x, prev_f = hi_start, float(pnl_grid[-1])
            for x in np.linspace(hi_start, hi_exp, 17)[1:]:
                xf = float(x)
                fxf = float(eval_fn(xf))
                if fxf <= 0.0:
                    right_root = brent_root(eval_fn, prev_x, xf, prev_f, fxf)
                    break
                prev_x, prev_f = xf, fxf
            if right_root is None:
                right_censored = True

    all_roots = sorted(
        ([left_root] if left_root is not None else [])
        + roots
        + ([right_root] if right_root is not None else [])
    )
    dedup_roots: List[float] = []
    for r in all_roots:
        if not dedup_roots or abs(r - dedup_roots[-1]) > 1e-3:
            dedup_roots.append(r)

    # Reconstruct disjoint positive intervals using midpoint sign checks
    lo_edge = min(float(S_grid[0]), dedup_roots[0] - 1.0) if dedup_roots else float(S_grid[0])
    hi_edge = max(float(S_grid[-1]), dedup_roots[-1] + 1.0) if dedup_roots else float(S_grid[-1])
    pts = [lo_edge] + dedup_roots + [hi_edge]
    green_intervals: List[dict] = []
    for idx in range(len(pts) - 1):
        a, b = pts[idx], pts[idx + 1]
        if b - a <= 1e-5:
            continue
        mid_x = 0.5 * (a + b)
        if float(eval_fn(mid_x)) > 0.0:
            is_left_open = idx == 0 and left_censored
            is_right_open = idx == len(pts) - 2 and right_censored
            lo_val = None if is_left_open else a
            hi_val = None if is_right_open else b
            contains = (lo_val is None or lo_val <= spot) and (hi_val is None or spot <= hi_val)
            green_intervals.append(
                {
                    "lower": round(lo_val, 4) if lo_val is not None else None,
                    "upper": round(hi_val, 4) if hi_val is not None else None,
                    "lower_censored": is_left_open,
                    "upper_censored": is_right_open,
                    "contains_spot": contains,
                }
            )

    return green_intervals, [round(r, 4) for r in dedup_roots]


def compute_scenario_matrix(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: Optional[ForwardCurve],
    eval_days: float,
    spot_vol_beta: Optional[float],
    sd1_move: float,
    lo_init: float,
    hi_init: float,
    symbol: str = "",
    robust_policy: str = "iv_robust",
    trading_hours_only: bool = False,
    time_anchor: Optional[datetime] = None,
) -> dict:
    """
    Evaluates 10 factorized surface & execution stress scenarios individually and computes
    the Robust ATM Profit Interval Intersection [max_j L_j, min_j U_j].
    Preserves explicit spot_vol_beta == 0.0 (only falls back to default when None).
    For joint spot/vol scenarios (`spot_dn_vol_up`, `spot_up_vol_dn`), applies the joint
    IV shock ONCE with beta=0.0 so spot-vol beta is never double-counted.
    """
    eff_beta = default_spot_vol_beta(symbol) if spot_vol_beta is None else float(spot_vol_beta)
    # Signed joint IV shock for a -1sigma spot move: positive when beta < 0, negative when beta > 0, 0 when beta == 0
    shock_vol = -eff_beta * 0.015
    leg_strikes = [c.strike for c, q in legs if q != 0]

    specs = [
        ("baseline", "Baseline", dict(beta=eff_beta, iv=0.0, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot)),
        ("iv_up_3", "IV +3%", dict(beta=eff_beta, iv=0.03, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot)),
        ("iv_dn_3", "IV -3%", dict(beta=eff_beta, iv=-0.03, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot)),
        ("twist_front_up", "Twist +3F/-1B", dict(beta=eff_beta, iv=0.0, f_iv=0.03, b_iv=-0.01, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot)),
        ("twist_front_dn", "Twist -3F/+1B", dict(beta=eff_beta, iv=0.0, f_iv=-0.03, b_iv=0.01, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot)),
        ("skew_steepen", "Skew Steepen", dict(beta=eff_beta, iv=0.0, f_iv=0.0, b_iv=0.0, p_iv=0.02, c_iv=-0.01, ent=0.30, ext=0.15, s_eval=spot)),
        ("skew_flatten", "Skew Flatten", dict(beta=eff_beta, iv=0.0, f_iv=0.0, b_iv=0.0, p_iv=-0.02, c_iv=0.01, ent=0.30, ext=0.15, s_eval=spot)),
        ("spot_dn_vol_up", "Spot -1σ / IV Up", dict(beta=0.0, iv=shock_vol, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=max(0.5, spot - sd1_move))),
        ("spot_up_vol_dn", "Spot +1σ / IV Dn", dict(beta=0.0, iv=-shock_vol, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.30, ext=0.15, s_eval=spot + sd1_move)),
        ("exec_cost_stress", "Exec Cost 50/25", dict(beta=eff_beta, iv=0.0, f_iv=0.0, b_iv=0.0, p_iv=0.0, c_iv=0.0, ent=0.50, ext=0.25, s_eval=spot)),
    ]

    scenarios: List[dict] = []
    baseline_atm_pnl: Optional[float] = None
    raw_intervals: List[dict] = []

    for sid, label, p in specs:
        fn_s, fn_g = _make_structure_scalar_and_grid_eval(
            legs=legs,
            spot=spot,
            days_forward=eval_days,
            curve=curve,
            spot_vol_beta=p["beta"],
            manual_iv_shift=p["iv"],
            entry_slippage_frac=p["ent"],
            exit_slippage_frac=p["ext"],
            front_iv_shift=p["f_iv"],
            back_iv_shift=p["b_iv"],
            put_iv_shift=p["p_iv"],
            call_iv_shift=p["c_iv"],
            trading_hours_only=trading_hours_only,
            time_anchor=time_anchor,
        )
        ivl = find_atm_profit_interval(fn_s, spot, lo_init, hi_init, n_side=48, grid_eval_fn=fn_g, strikes=leg_strikes)
        if baseline_atm_pnl is None:
            baseline_atm_pnl = ivl["atm_pnl"]
        scen_pnl = ivl["atm_pnl"] if abs(p["s_eval"] - spot) < 1e-9 else float(fn_s(p["s_eval"]))
        raw_intervals.append(ivl)
        scenarios.append(
            {
                "id": sid,
                "label": label,
                "atm_pnl": round(ivl["atm_pnl"], 2),
                "delta_from_baseline": round(ivl["atm_pnl"] - baseline_atm_pnl, 2),
                "scenario_pnl": round(scen_pnl, 2),
                "shock_spot": round(p["s_eval"], 2),
                "lower_be": round(ivl["lower_be"], 2) if ivl["lower_be"] is not None else None,
                "upper_be": round(ivl["upper_be"], 2) if ivl["upper_be"] is not None else None,
                "lower_censored": bool(ivl["lower_censored"]),
                "upper_censored": bool(ivl["upper_censored"]),
                "downside_buffer_pct": round(ivl["downside_buffer_pct"], 2),
                "upside_buffer_pct": round(ivl["upside_buffer_pct"], 2),
                "symmetric_buffer_pct": round(ivl["symmetric_atm_buffer_pct"], 2),
                "passes_atm": bool(ivl["atm_profitable"]),
            }
        )

    # Intersection across all scenarios where ATM must remain profitable
    if all(s["passes_atm"] for s in scenarios):
        l_robust = max(ivl["lower_bound"] for ivl in raw_intervals)
        u_robust = min(ivl["upper_bound"] for ivl in raw_intervals)
        if l_robust < spot < u_robust:
            rob_l_cens = all(ivl["lower_censored"] for ivl in raw_intervals)
            rob_u_cens = all(ivl["upper_censored"] for ivl in raw_intervals)
            raw_dn = (spot - l_robust) / spot * 100.0
            raw_up = (u_robust - spot) / spot * 100.0
            rob_dn = min(raw_dn, 15.0) if rob_l_cens else raw_dn
            rob_up = min(raw_up, 15.0) if rob_u_cens else raw_up
            rob_sym = min(rob_dn, rob_up)
            rob_l_be = None if rob_l_cens else round(l_robust, 2)
            rob_u_be = None if rob_u_cens else round(u_robust, 2)
        else:
            rob_dn = rob_up = rob_sym = 0.0
            rob_l_cens = rob_u_cens = False
            rob_l_be = rob_u_be = None
    else:
        rob_dn = rob_up = rob_sym = 0.0
        rob_l_cens = rob_u_cens = False
        rob_l_be = rob_u_be = None

    return {
        "scenarios": scenarios,
        "robust_policy": robust_policy,
        "robust_atm_buffer_pct": round(rob_sym, 2),
        "robust_downside_buffer_pct": round(rob_dn, 2),
        "robust_upside_buffer_pct": round(rob_up, 2),
        "robust_lower_be": rob_l_be,
        "robust_upper_be": rob_u_be,
        "robust_lower_censored": rob_l_cens,
        "robust_upper_censored": rob_u_cens,
        "scenarios_passing_atm": sum(1 for s in scenarios if s["passes_atm"]),
    }


def integrate_distribution_metrics(
    S_grid: np.ndarray,
    pnl_grid: np.ndarray,
    spot: float,
    sigma_dist: float,
    T_eval: float,
    green_intervals: List[dict],
    drift: float = 0.0,
    distribution: str = "skew_t",
    df: float = VRP_STUDENT_T_DF,
    skew: float = VRP_STUDENT_T_SKEW,
) -> dict:
    """
    Integrates expected value (Composite Simpson quadrature), modelled POP (exact analytical CDF
    across Brent-refined green intervals), and 5% Expected Shortfall (tail CVaR).
      - `distribution == "skew_t"` (default): Fat-Tailed Skewed Student-t (df=5, left skew=-0.35)
        for realistic SPX VRP Physical_EV / Win_Pct without Gaussian tail blindness.
      - `distribution == "lognormal"`: Standard risk-neutral lognormal for Fair_EV_RN bug checks.
    """
    n = len(S_grid)
    sig = max(sigma_dist, 0.03)
    sqrt_T = math.sqrt(max(T_eval, 1e-6))
    sig_sqrt_T = sig * sqrt_T

    dS = (float(S_grid[-1]) - float(S_grid[0])) / max(n - 1, 1)
    simp_w = np.ones(n, dtype=float)
    if n >= 3 and n % 2 == 1:
        simp_w[1:-1:2] = 4.0
        simp_w[2:-2:2] = 2.0
    elif n >= 2:
        simp_w[1:-1] = 2.0
    simp_w *= dS / (3.0 if (n >= 3 and n % 2 == 1) else 2.0)

    z = (np.log(S_grid / spot) - (drift - 0.5 * sig * sig) * T_eval) / sig_sqrt_T
    use_skew_t = distribution == "skew_t"
    dens = skew_t_pdf(z, df=df, skew=skew) if use_skew_t else norm_pdf(z)
    pdf = dens / (S_grid * sig_sqrt_T)
    raw_mass = simp_w * pdf
    mass_sum = float(np.sum(raw_mass))
    probs = raw_mass / mass_sum if mass_sum > 0 else np.full(n, 1.0 / n)

    ev = float(np.sum(probs * pnl_grid))

    # Analytical CDF across exact green intervals
    pop_prob = 0.0
    for ivl in green_intervals:
        lo_v = ivl.get("lower")
        hi_v = ivl.get("upper")
        if ivl.get("lower_censored") or lo_v is None:
            cdf_lo = 0.0
        else:
            z_lo = (math.log(max(lo_v, 1e-6) / spot) - (drift - 0.5 * sig * sig) * T_eval) / sig_sqrt_T
            cdf_lo = skew_t_cdf_scalar(z_lo, df=df, skew=skew) if use_skew_t else norm_cdf_scalar(z_lo)
        if ivl.get("upper_censored") or hi_v is None:
            cdf_hi = 1.0
        else:
            z_hi = (math.log(max(hi_v, 1e-6) / spot) - (drift - 0.5 * sig * sig) * T_eval) / sig_sqrt_T
            cdf_hi = skew_t_cdf_scalar(z_hi, df=df, skew=skew) if use_skew_t else norm_cdf_scalar(z_hi)
        pop_prob += max(0.0, cdf_hi - cdf_lo)
    pop_pct = min(99.99, max(0.0, pop_prob * 100.0))

    # 5% Expected Shortfall (tail CVaR)
    order = np.argsort(pnl_grid)
    sorted_pnl = pnl_grid[order]
    sorted_p = probs[order]
    alpha = 0.05
    cum_p = 0.0
    tail_sum = 0.0
    for val, p in zip(sorted_pnl, sorted_p):
        if cum_p + p <= alpha:
            tail_sum += float(val) * float(p)
            cum_p += float(p)
        else:
            rem_p = alpha - cum_p
            if rem_p > 0.0:
                tail_sum += float(val) * rem_p
                cum_p = alpha
            break
    es_5pct = tail_sum / cum_p if cum_p > 1e-9 else float(sorted_pnl[0])

    return {
        "ev": ev,
        "pop_pct": pop_pct,
        "expected_shortfall_5pct": es_5pct,
    }


# =============================================================================
# 6. AUTOMATED 7-GATE "TRUTH AUDIT" ENGINE
# =============================================================================

def run_truth_audit(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: ForwardCurve,
    capital: float,
    iv_shock_dollars: float,
    max_profit: float,
    pnl_atm: float,
    buffer_pct: float,
    lower_trigger: Optional[float],
    upper_trigger: Optional[float],
    symmetric_atm_buffer_pct: Optional[float] = None,
    robust_atm_buffer_pct: Optional[float] = None,
    physical_ev: Optional[float] = None,
    fair_ev_rn: Optional[float] = None,
    expected_shortfall_5pct: Optional[float] = None,
    rv_iv_ratio: float = 0.80,
    scenario_matrix: Optional[Sequence[dict]] = None,
    net_volga: float = 0.0,
    net_vanna: float = 0.0,
    net_wvega: float = 0.0,
    robust_policy: str = "iv_robust",
    min_buf_pct: float = 0.75,
    green_sigma_sym: Optional[float] = None,
) -> dict:
    """
    Runs the 7 mandatory quantitative truth gates (v3.3 calibrated for live SPX/SPY wide-tent trading):
      - Defined Risk: 100% cumulative per-expiration PASS
      - Parity Integrity: <= $0.50 PASS (+ Fair_EV_RN no-arbitrage mirage sanity check; NEVER requires Fair_EV_RN > 0)
      - ATM Core & Symmetric Buffer: PnL(S0) > 0 AND (Sym_Buf_SD >= 1.0σ OR >= 1.5%) PASS
      - Expectancy: Physical_EV > 0 (after realistic slippage + commissions) under fat-tailed VRP density PASS
      - Vol Resilience: BOTH -3% IV and +3% IV at ATM > $0 PASS, only one > $0 WARN, both red FAIL
      - Dividend Safe: no short call ex-dividend assignment trap
      - Liquidity & Quote Freshness: live RTH quotes with bid-ask drag < 35% of realistic target profit PASS
    """
    gates: List[dict] = []
    cap_denom = max(capital, 50.0)

    # 1. Defined Risk: Cumulative Call & Put qty >= 0 at EVERY expiration milestone
    def_ok, def_diag = verify_cumulative_defined_risk(legs)
    if def_ok:
        dr_status = "PASS"
        dr_val = f"{len(def_diag)}/{len(def_diag)} Exps"
        dr_detail = "Cumulative remaining Call & Put quantities stay >= 0 across every expiration milestone."
    else:
        bad = [d for d in def_diag if not d["ok"]]
        first_bad = bad[0]
        dr_status = "FAIL"
        dr_val = f"Naked @ {first_bad['expiration']}"
        dr_detail = (
            f"Uncovered back-month risk at/after {first_bad['expiration']} "
            f"(remaining Calls={first_bad['cum_calls']}, Puts={first_bad['cum_puts']})."
        )
    gates.append(
        {
            "id": "defined_risk",
            "label": "Defined Risk",
            "status": dr_status,
            "value": dr_val,
            "detail": dr_detail,
        }
    )

    # 2. Independent Put-Call-Forward Parity & Quote Integrity Gate
    # Checks: (a) raw chain put-call-forward parity |C - P - df*(F - K)| at each leg's strike,
    #         (b) direct paired C/P legs in the structure,
    #         (c) no-arbitrage intrinsic/upper bounds & IV convergence,
    #         (d) T+0 model-vs-mid consistency (catches post-calibration quote corruption).
    S_spot = np.array([spot], dtype=float)
    t0_mid_pnl = float(
        price_structure_grid(
            legs,
            spot,
            S_spot,
            days_forward=0.0,
            curve=curve,
            spot_vol_beta=0.0,
            manual_iv_shift=0.0,
            entry_slippage_frac=0.0,
            exit_slippage_frac=0.0,
        )[0]
    )
    t0_model_err = abs(t0_mid_pnl)

    chain_pcp_err_dollars = 0.0
    no_arb_err_dollars = 0.0
    unconverged_count = 0
    r_rate = curve.risk_free_rate if curve else RISK_FREE_RATE

    # Check paired legs directly in structure for |C - P - df*(F - K)|
    legs_by_exp_k: Dict[Tuple[str, float], Dict[str, OptionContract]] = {}
    for c, q in legs:
        if q == 0:
            continue
        legs_by_exp_k.setdefault((c.expiration, round(c.strike, 4)), {})[c.right] = c
        info = curve.by_exp.get(c.expiration) if curve is not None else None
        F_leg = info.forward if info is not None else (c.forward if c.forward > 0 else spot * math.exp(r_rate * max(c.dte, 1e-4) / 365.0))
        T_leg = info.T if info is not None else max(c.dte, 1e-4) / 365.0
        disc_leg = math.exp(-r_rate * T_leg)
        intr_disc = disc_leg * (max(F_leg - c.strike, 0.0) if c.right == "C" else max(c.strike - F_leg, 0.0))
        upper_b = disc_leg * (F_leg if c.right == "C" else c.strike)
        if c.mid < intr_disc - 1e-4:
            no_arb_err_dollars = max(no_arb_err_dollars, (intr_disc - c.mid) * abs(q) * 100.0)
        if c.mid > upper_b + 1e-4:
            no_arb_err_dollars = max(no_arb_err_dollars, (c.mid - upper_b) * abs(q) * 100.0)
        if not getattr(c, "iv_converged", True) or "iv_unconverged" in (c.quote_flags or []):
            unconverged_count += 1
        if info is not None and info.parity_residuals:
            res_ps = info.parity_residuals.get(f"{round(c.strike, 4):g}", 0.0)
            chain_pcp_err_dollars = max(chain_pcp_err_dollars, res_ps * abs(q) * 100.0)

    leg_pcp_err_dollars = 0.0
    for (exp_k, strike_k), pair in legs_by_exp_k.items():
        if "C" in pair and "P" in pair:
            info = curve.by_exp.get(exp_k) if curve is not None else None
            T_k = info.T if info is not None else max(pair["C"].dte, 1e-4) / 365.0
            F_k = info.forward if info is not None else spot * math.exp(r_rate * T_k)
            disc_k = math.exp(-r_rate * T_k)
            pcp_ps = abs((pair["C"].mid - pair["P"].mid) - disc_k * (F_k - strike_k))
            leg_pcp_err_dollars = max(leg_pcp_err_dollars, pcp_ps * 100.0)

    pcp_per_share = max(chain_pcp_err_dollars, leg_pcp_err_dollars) / 100.0
    # Fair_EV_RN no-arbitrage bug sanity check: flags impossible contango/backwardation mirage ONLY if huge positive
    rn_mirage_warn = fair_ev_rn is not None and fair_ev_rn > max(25.0, 0.15 * cap_denom)

    if unconverged_count > 0 or no_arb_err_dollars > 1.50 or pcp_per_share > 1.00 or t0_model_err > 1.50:
        p_status = "FAIL"
        p_detail = (
            f"Parity/quote integrity violation: T+0 model err=${t0_model_err:.2f}, "
            f"put-call-forward parity err=${pcp_per_share:.3f}/sh, "
            f"no-arb bound err=${no_arb_err_dollars:.2f}, unconverged={unconverged_count}."
        )
    elif pcp_per_share > 0.50 or t0_model_err > 0.50 or no_arb_err_dollars > 0.50 or rn_mirage_warn:
        p_status = "WARN"
        mirage_bit = f"; RN sanity check Fair_EV_RN=+${fair_ev_rn:.2f} (>15% cap)" if rn_mirage_warn else ""
        p_detail = (
            f"Minor parity discrepancy: T+0 model err=${t0_model_err:.2f}, "
            f"put-call-forward parity err=${pcp_per_share:.3f}/sh{mirage_bit}."
        )
    else:
        p_status = "PASS"
        rn_bit = f", RN bug-check=${fair_ev_rn:+.2f}" if fair_ev_rn is not None else ""
        p_detail = (
            f"Put-call-forward parity (${pcp_per_share:.3f}/sh <= $0.50) and "
            f"T+0 model consistency (${t0_model_err:.2f} <= $0.50{rn_bit}) verified."
        )
    gates.append(
        {
            "id": "parity_integrity",
            "label": "Parity",
            "status": p_status,
            "value": f"${max(t0_model_err, pcp_per_share):.2f}",
            "detail": p_detail,
        }
    )

    # 3. Two-Sided ATM Core & Symmetric Buffer (PnL(S0) > 0 AND Sym_Buf_SD >= 1.0σ or >= 1.5%)
    sym_buf = symmetric_atm_buffer_pct if symmetric_atm_buffer_pct is not None else (0.5 * buffer_pct if pnl_atm > 0 else 0.0)
    rob_buf = robust_atm_buffer_pct if robust_atm_buffer_pct is not None else sym_buf
    sym_sd = float(green_sigma_sym) if green_sigma_sym is not None else None
    meets_pass_buf = (sym_sd is not None and sym_sd >= 1.0 - 1e-6) or sym_buf >= 1.50
    meets_warn_buf = (sym_sd is not None and sym_sd >= 0.65 - 1e-6) or sym_buf >= min_buf_pct

    if pnl_atm <= 0.0 or not meets_warn_buf:
        atm_status = "FAIL"
        sd_str = f" / ±{sym_sd:.2f}σ" if sym_sd is not None else ""
        atm_detail = (
            f"Red ATM core (${pnl_atm:.0f}) or narrow smaller-side buffer ({sym_buf:.2f}%{sd_str})."
        )
    elif not meets_pass_buf:
        atm_status = "WARN"
        sd_str = f" (±{sym_sd:.2f}σ < 1.0σ)" if sym_sd is not None else ""
        atm_detail = (
            f"Positive ATM core (+${pnl_atm:.0f}) but tight symmetric buffer ({sym_buf:.2f}%{sd_str}; "
            f"target >= 1.0σ or 1.5%)."
        )
    else:
        atm_status = "PASS"
        sd_str = f" (±{sym_sd:.2f}σ)" if sym_sd is not None else ""
        atm_detail = (
            f"Positive ATM core (+${pnl_atm:.0f}), symmetric buffer {sym_buf:.2f}%{sd_str}, "
            f"robust intersection {rob_buf:.2f}%."
        )
    gates.append(
        {
            "id": "atm_core_buffer",
            "label": "ATM Core",
            "status": atm_status,
            "value": f"±{sym_sd:.2f}σ" if sym_sd is not None else f"{sym_buf:.1f}% Min",
            "detail": atm_detail,
        }
    )

    # 4. Expectancy Gate (Physical_EV > 0 after realistic slippage + fees under fat-tailed VRP; NEVER gates on Fair_EV_RN)
    ev_val = physical_ev if physical_ev is not None else 0.0
    rn_val = fair_ev_rn if fair_ev_rn is not None else 0.0
    ev_roc = (ev_val / cap_denom) * 100.0
    es_txt = f" | Tail ES5%: ${expected_shortfall_5pct:.0f}" if expected_shortfall_5pct is not None else ""
    if physical_ev is None:
        ev_status = "WARN"
        ev_badge = "N/A"
        ev_detail = "Net expectancy not supplied."
    elif ev_val <= 0.0:
        ev_status = "FAIL"
        ev_badge = f"-${abs(ev_val):.0f}"
        ev_detail = (
            f"Negative net VRP Physical EV (${ev_val:.2f} at RV/IV={rv_iv_ratio:.2f}, t_5 skew=-0.35; "
            f"RN check=${rn_val:.2f}{es_txt}). Negative EV cannot pass."
        )
    else:
        ev_status = "PASS"
        ev_badge = f"+${ev_val:.0f}"
        ev_detail = (
            f"Positive net VRP Physical EV (+${ev_val:.2f}, {ev_roc:.2f}% ROC at RV/IV={rv_iv_ratio:.2f}, "
            f"t_5 skew=-0.35; RN check=${rn_val:.2f}{es_txt})."
        )
    gates.append(
        {
            "id": "expectancy_gate",
            "label": "Expectancy",
            "status": ev_status,
            "value": ev_badge,
            "detail": ev_detail,
        }
    )

    # 5. Vol Resilience (BOTH -3% IV and +3% IV at ATM > $0 -> PASS; only one > $0 -> WARN; both red -> FAIL)
    if scenario_matrix:
        vol_ids = {"iv_up_3", "iv_dn_3", "twist_front_up", "twist_front_dn", "skew_steepen", "skew_flatten"}
        vol_scens = [s for s in scenario_matrix if s.get("id") in vol_ids]
        by_id = {s.get("id"): s for s in vol_scens}
        n_vol_pass = sum(1 for s in vol_scens if s.get("passes_atm"))
        iv_up_s = by_id.get("iv_up_3", {})
        iv_dn_s = by_id.get("iv_dn_3", {})
        iv_up_ok = bool(iv_up_s.get("passes_atm", False))
        iv_dn_ok = bool(iv_dn_s.get("passes_atm", False))
        iv_up_pnl = float(iv_up_s.get("atm_pnl", 0.0))
        iv_dn_pnl = float(iv_dn_s.get("atm_pnl", 0.0))

        if iv_up_ok and iv_dn_ok:
            vr_status = "PASS"
            vr_val = "±3% IV OK" if robust_policy != "long_vol_convexity" else f"Vg {net_volga:+.1f}"
        elif iv_up_ok or iv_dn_ok:
            vr_status = "WARN"
            vr_val = "1/2 ±3% IV"
        else:
            vr_status = "FAIL"
            vr_val = "0/2 ±3% IV"

        vr_detail = (
            f"Dual-direction IV survival: +3% IV=${iv_up_pnl:+.0f} ({'OK' if iv_up_ok else 'RED'}), "
            f"-3% IV=${iv_dn_pnl:+.0f} ({'OK' if iv_dn_ok else 'RED'}), "
            f"{n_vol_pass}/{len(vol_scens)} vol scenarios ATM>0, Volga={net_volga:+.2f}, Vanna={net_vanna:+.2f}."
        )
    else:
        iv_span_pct = (iv_shock_dollars / cap_denom) * 100.0
        if iv_span_pct <= 15.0:
            vr_status = "PASS"
            vr_detail = f"+/-2% parallel IV shift moves P&L by ${iv_shock_dollars:.0f} ({iv_span_pct:.1f}% of capital <= 15%)."
        elif iv_span_pct <= 30.0:
            vr_status = "WARN"
            vr_detail = f"Moderate vega exposure: +/-2% IV shift moves P&L by ${iv_shock_dollars:.0f} ({iv_span_pct:.1f}% of capital)."
        else:
            vr_status = "FAIL"
            vr_detail = f"Hidden vega bomb: +/-2% IV shift swings P&L by ${iv_shock_dollars:.0f} ({iv_span_pct:.1f}% of capital > 30%)."
        vr_val = f"{iv_span_pct:.1f}% Cap"

    gates.append(
        {
            "id": "vol_robustness",
            "label": "Vol Robust",
            "status": vr_status,
            "value": vr_val,
            "detail": vr_detail,
        }
    )

    # 6. Dividend Assignment Guard
    div_traps_fail = []
    div_traps_warn = []
    for c, q in legs:
        if c.right == "C" and q < 0 and c.strike <= spot * 1.02:
            info = curve.by_exp.get(c.expiration)
            cum_div = info.cumulative_div_amount if info else 0.0
            if cum_div > 0.05:
                intrinsic = max(0.0, spot - c.strike)
                extrinsic = max(0.0, c.mid - intrinsic)
                if extrinsic <= cum_div:
                    div_traps_fail.append(
                        f"Short {c.expiration} {c.strike:g}C extrinsic (${extrinsic:.2f}) <= upcoming div (${cum_div:.2f})"
                    )
                elif extrinsic <= cum_div * 1.40:
                    div_traps_warn.append(
                        f"Short {c.expiration} {c.strike:g}C extrinsic (${extrinsic:.2f}) near upcoming div (${cum_div:.2f})"
                    )

    if div_traps_fail:
        dg_status = "FAIL"
        dg_val = "Ex-Div Trap"
        dg_detail = "; ".join(div_traps_fail)
    elif div_traps_warn:
        dg_status = "WARN"
        dg_val = "Watch Ex-Div"
        dg_detail = "; ".join(div_traps_warn)
    else:
        total_divs = sum(d.amount for d in curve.dividends)
        dg_status = "PASS"
        dg_val = "Div Safe" if total_divs > 0 else "No Ex-Div"
        dg_detail = (
            f"Checked against ${total_divs:.2f} implied ex-dividend schedule; no short call assignment traps."
            if total_divs > 0
            else "No discrete ex-dividend drop detected across active expirations."
        )
    gates.append(
        {
            "id": "dividend_guard",
            "label": "Div Safe",
            "status": dg_status,
            "value": dg_val,
            "detail": dg_detail,
        }
    )

    # 7. Liquidity & Quote Freshness (realistic bid-ask drag < 35% of realistic target profit)
    total_ba_dollars = sum(abs(q) * max(0.0, c.ask - c.bid) * 100.0 for c, q in legs if q != 0)
    entry_slip_dollars = 0.5 * 0.30 * total_ba_dollars
    low_oi_legs = [f"{c.strike:g}{c.right} (OI {c.oi})" for c, q in legs if q != 0 and c.oi < 50]
    one_sided_legs = [
        f"{c.strike:g}{c.right} (0 bid)"
        for c, q in legs
        if q != 0 and (c.one_sided or c.bid == 0.0 or "one_sided" in c.quote_flags)
    ]
    stale_legs = [
        f"{c.strike:g}{c.right} (stale)"
        for c, q in legs
        if q != 0 and "stale" in c.quote_flags
    ]
    # Only flag truly broken spreads on non-penny legs (cheap protective wings naturally have higher % spread)
    very_wide_legs = [
        f"{c.strike:g}{c.right} (${c.bid:.2f}/${c.ask:.2f})"
        for c, q in legs
        if q != 0 and c.mid >= 1.00 and (c.ask - c.bid) > 0.50 and ((c.ask - c.bid) / c.mid) > 0.40
    ]
    ba_vs_maxp = (total_ba_dollars / max(max_profit, 1.0)) * 100.0 if max_profit > 0 else 999.0

    if max_profit <= 0 or very_wide_legs or ba_vs_maxp > 75.0:
        lq_status = "FAIL"
        lq_val = f"{min(ba_vs_maxp, 999):.0f}% B/A"
        fail_bits = []
        if max_profit <= 0:
            fail_bits.append("Non-positive max profit")
        if very_wide_legs:
            fail_bits.append("Broken wide spread (>40% & >$0.50): " + ", ".join(very_wide_legs))
        if ba_vs_maxp > 75.0:
            fail_bits.append(
                f"Full bid-ask width (${total_ba_dollars:.0f}, entry slip ~${entry_slip_dollars:.0f}) consumes {ba_vs_maxp:.0f}% of target profit"
            )
        lq_detail = "; ".join(fail_bits)
    elif low_oi_legs or one_sided_legs or stale_legs or ba_vs_maxp >= 35.0:
        lq_status = "WARN"
        lq_val = f"{ba_vs_maxp:.0f}% B/A"
        reasons = []
        if one_sided_legs:
            reasons.append("One-sided quote: " + ", ".join(one_sided_legs))
        if stale_legs:
            reasons.append("Stale quote: " + ", ".join(stale_legs))
        if low_oi_legs:
            reasons.append("Low OI: " + ", ".join(low_oi_legs))
        if ba_vs_maxp >= 35.0:
            reasons.append(f"Total bid-ask drag is {ba_vs_maxp:.0f}% (>= 35%) of realistic target profit")
        lq_detail = "; ".join(reasons)
    else:
        lq_status = "PASS"
        lq_val = f"{ba_vs_maxp:.0f}% B/A"
        lq_detail = f"Live liquid spreads (${total_ba_dollars:.0f} total B/A, {ba_vs_maxp:.0f}% < 35% of target profit) and OI >= 50 on all legs."
    gates.append(
        {
            "id": "liquidity_quality",
            "label": "Liquidity",
            "status": lq_status,
            "value": lq_val,
            "detail": lq_detail,
        }
    )

    statuses = [g["status"] for g in gates]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    pass_count = sum(1 for s in statuses if s == "PASS")
    return {
        "overall": overall,
        "pass_count": pass_count,
        "warn_count": sum(1 for s in statuses if s == "WARN"),
        "fail_count": sum(1 for s in statuses if s == "FAIL"),
        "gates": gates,
    }


# =============================================================================
# 7. CANDIDATE SCORING & FULL METRIC PACKAGING
# =============================================================================

def resolve_reference_atm_iv_and_drift(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: Optional[ForwardCurve],
    eval_days: float,
) -> Tuple[float, float]:
    """
    Resolves canonical front-expiration ATM IV (never an OTM leg's skewed IV when curve is available)
    and exact forward-implied risk-neutral log-drift to `eval_days` accounting for residual carry
    and discrete dividends crossed within (0, eval_days].
    Matches `resolveReferenceAtmIvAndDrift` in `frontend/src/math/black76.ts` identically.
    """
    active = [(c, int(q)) for c, q in legs if int(q) != 0]
    r = curve.risk_free_rate if curve else RISK_FREE_RATE
    T_eval = max(eval_days, 0.05) / 365.0
    if not active:
        return 0.20, r

    front_dte = min(c.dte for c, _ in active)
    front_legs = sorted(
        [c for c, _ in active if abs(c.dte - front_dte) < 1e-6],
        key=lambda c: (abs(c.strike - spot), c.symbol),
    )
    front_exp = front_legs[0].expiration
    info = curve.by_exp.get(front_exp) if curve is not None else None

    if info is not None and info.atm_iv > 1e-6:
        raw_iv = info.atm_iv
    else:
        atm_contracts = sorted(active, key=lambda x: (abs(x[0].strike - spot), x[0].dte, x[0].symbol))
        raw_iv = atm_contracts[0][0].iv
    sigma_ref = max(0.08, min(0.75, float(raw_iv)))

    if curve is not None and info is not None:
        carry = info.carry_rate
        pv_div_in_eval = sum(
            d.amount * math.exp(-r * d.T)
            for d in curve.dividends
            if d.dte <= eval_days + 1e-6
        )
        expected_spot_rn = max(1e-4, (spot - pv_div_in_eval) * math.exp(carry * T_eval))
        rn_drift = math.log(expected_spot_rn / max(spot, 1e-4)) / T_eval
    else:
        rn_drift = r

    return sigma_ref, rn_drift


def resolve_optimal_hold_days(
    legs: Sequence[Tuple[OptionContract, int]],
    spot: float,
    curve: ForwardCurve,
    spot_vol_beta: float,
    rv_iv_ratio: float,
    capital: float,
) -> Tuple[float, float, float]:
    """
    Automatically finds the most favorable tent horizon (`optimal_hold_days`) across the front
    expiration lifecycle (sweeping 35%, 55%, 72%, 88%, 100% of front_dte).
    Returns (best_days, best_atm_pnl, best_sym_sd).
    """
    active = [(c, int(q)) for c, q in legs if int(q) != 0]
    if not active:
        return 1.0, 0.0, 0.0
    front_dte = min(c.dte for c, _ in active)
    if front_dte <= 0.5:
        atm0 = float(price_structure_grid(active, spot, np.array([spot]), front_dte, curve=curve, spot_vol_beta=spot_vol_beta)[0])
        return front_dte, atm0, 0.0

    fracs = (0.25, 0.40, 0.55, 0.72, 0.88, 1.00)
    cand_days = sorted({min(front_dte, max(0.5, round(front_dte * f, 3))) for f in fracs})
    cap_d = max(capital, 50.0)
    leg_strikes = [c.strike for c, _ in active]
    best_obj = -1e18
    best_tuple = (cand_days[-1], 0.0, 0.0)
    S_spot = np.array([spot], dtype=float)

    for hd in cand_days:
        sigma_ref, _ = resolve_reference_atm_iv_and_drift(active, spot, curve, hd)
        sd_move = spot * sigma_ref * math.sqrt(max(hd, 0.05) / 365.0)
        sd_pct = max((sd_move / max(spot, 1e-6)) * 100.0, 1e-6)
        lo_h = max(0.5, spot - 4.0 * sd_move)
        hi_h = spot + 4.0 * sd_move
        sc_fn, gd_fn = _make_structure_scalar_and_grid_eval(
            active, spot, hd, curve=curve, spot_vol_beta=spot_vol_beta
        )
        geom = find_atm_profit_interval(sc_fn, spot, lo_h, hi_h, n_side=24, grid_eval_fn=gd_fn, strikes=leg_strikes)
        atm_p = float(geom["atm_pnl"])
        sym_sd = min(float(geom["symmetric_atm_buffer_pct"]) / sd_pct, 5.0) if geom["atm_profitable"] else 0.0
        iv_up = float(price_structure_grid(active, spot, S_spot, hd, curve=curve, spot_vol_beta=spot_vol_beta, manual_iv_shift=+0.03)[0])
        iv_dn = float(price_structure_grid(active, spot, S_spot, hd, curve=curve, spot_vol_beta=spot_vol_beta, manual_iv_shift=-0.03)[0])
        both_iv = iv_up > 0.0 and iv_dn > 0.0
        # Favor horizons where the tent is wide, positive at ATM, survives +-3% IV, and reaches strong ROC
        obj = (
            (18.0 if both_iv else (4.0 if (iv_up > 0.0 or iv_dn > 0.0) else -10.0))
            + 20.0 * min(sym_sd, 2.5)
            + 120.0 * max(-0.20, min(0.35, atm_p / cap_d))
            + (3.0 if (0.50 * front_dte <= hd <= 0.90 * front_dte) else 0.0)
        )
        if obj > best_obj:
            best_obj = obj
            best_tuple = (hd, atm_p, sym_sd)

    return best_tuple


def evaluate_candidate(
    name: str,
    family: str,
    legs: List[Tuple[OptionContract, int]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float],
    spot_vol_beta: float,
    max_capital: float = 0.0,
    rv_iv_ratio: float = 0.80,
    robust_policy: str = "iv_robust",
) -> Optional[dict]:
    """
    Evaluates a multi-leg candidate under Implied-Forward Black-76 (v3.3), enforcing:
      - Strict per-expiration cumulative defined risk
      - Auto peak-tent horizon selection when `hold_days is None or hold_days <= 0`
      - Exact Brent root-finding & two-sided ATM buffer geometry (no censored edge mirages)
      - 10-scenario surface/execution stress matrix & robust ATM interval intersection
      - Fat-Tailed Skewed Student-t (df=5, skew=-0.35) Physical_EV / POP / ES5% vs zero-slippage RN Fair_EV_RN
      - Structured Exit Plan (25% profit target + peak tent horizon + breakeven proximity exit levels)
      - Analytical portfolio Volga & Vanna & full 7-Gate Truth Audit attachment
    """
    clean_legs = [(c, int(q)) for c, q in legs if int(q) != 0]
    if not clean_legs:
        return None

    cap_bd = compute_capital_breakdown(clean_legs, spot, curve)
    if not cap_bd.is_defined_risk or cap_bd.capital is None:
        return None
    capital = cap_bd.capital
    if max_capital > 0 and capital > max_capital:
        return None

    front_dte = min(c.dte for c, _ in clean_legs)
    auto_hold = hold_days is None or float(hold_days) <= 0.0
    if auto_hold:
        peak_days, peak_atm_est, peak_sym_sd_est = resolve_optimal_hold_days(
            clean_legs, spot, curve, spot_vol_beta, rv_iv_ratio, capital
        )
        eval_days = min(max(peak_days, 0.05), front_dte)
    else:
        eval_days = min(max(float(hold_days), 0.05), front_dte)
        peak_days, peak_atm_est, peak_sym_sd_est = eval_days, 0.0, 0.0

    # Canonical +-6.0 SD decision domain (odd N=241 for exact Simpson quadrature)
    sigma_ref, rn_drift = resolve_reference_atm_iv_and_drift(clean_legs, spot, curve, eval_days)
    sigma_phys = min(1.50, max(0.04, sigma_ref * max(0.25, rv_iv_ratio)))
    sigma_span = max(sigma_ref, sigma_phys)
    T_eval = max(eval_days, 0.05) / 365.0
    sd_move = spot * sigma_ref * math.sqrt(T_eval)
    lo_canon = max(
        0.5,
        min(
            spot * math.exp(-6.0 * sigma_span * math.sqrt(T_eval)),
            spot - max(spot * 0.10, 6.0 * sd_move),
            min(c.strike for c, _ in clean_legs) - 1.5 * sd_move,
        ),
    )
    hi_canon = max(
        spot * math.exp(6.0 * sigma_span * math.sqrt(T_eval)),
        spot + max(spot * 0.10, 6.0 * sd_move),
        max(c.strike for c, _ in clean_legs) + 1.5 * sd_move,
    )

    S_grid = np.linspace(lo_canon, hi_canon, 241)
    base_scalar, base_grid = _make_structure_scalar_and_grid_eval(
        clean_legs, spot, eval_days, curve=curve, spot_vol_beta=spot_vol_beta
    )
    pnl_real = base_grid(S_grid)
    # Fair_EV_RN: strict no-arbitrage bug check (RV=IV, beta=0, ZERO slippage & ZERO commissions)
    pnl_rn = price_structure_grid(
        clean_legs,
        spot,
        S_grid,
        eval_days,
        curve=curve,
        spot_vol_beta=0.0,
        manual_iv_shift=0.0,
        entry_slippage_frac=0.0,
        exit_slippage_frac=0.0,
        commission_per_contract=0.0,
    )
    pnl_t0 = price_structure_grid(
        clean_legs, spot, S_grid, 0.0, curve=curve, spot_vol_beta=spot_vol_beta, manual_iv_shift=0.0
    )
    pnl_iv_up = price_structure_grid(
        clean_legs, spot, S_grid, eval_days, curve=curve, spot_vol_beta=spot_vol_beta, manual_iv_shift=+0.02
    )
    pnl_iv_dn = price_structure_grid(
        clean_legs, spot, S_grid, eval_days, curve=curve, spot_vol_beta=spot_vol_beta, manual_iv_shift=-0.02
    )

    # Exact Brent ATM profit interval + all disjoint green intervals (with strike-knot refinement)
    leg_strikes = [c.strike for c, _ in clean_legs]
    atm_geom = find_atm_profit_interval(
        base_scalar, spot, lo_canon, hi_canon, n_side=48, grid_eval_fn=base_grid, strikes=leg_strikes
    )
    green_intervals, breakevens = extract_green_intervals_and_breakevens(
        base_scalar, S_grid, pnl_real, spot, atm_geom
    )

    # Dual distribution metrics:
    #   - Fair_EV_RN: Risk-neutral lognormal on zero-slippage beta=0 curve (no-arbitrage bug check only).
    #   - Physical_EV / modelled_pop / ES5%: Fat-Tailed Skewed Student-t (df=5, left skew=-0.35)
    #     with volatility scaled by rv_iv_ratio on realistic curve (slippage + commissions + beta).
    rn_metrics = integrate_distribution_metrics(
        S_grid,
        pnl_rn,
        spot,
        sigma_ref,
        T_eval,
        green_intervals,
        drift=rn_drift,
        distribution="lognormal",
    )
    phys_metrics = integrate_distribution_metrics(
        S_grid,
        pnl_real,
        spot,
        sigma_phys,
        T_eval,
        green_intervals,
        drift=rn_drift,
        distribution="skew_t",
    )

    fair_ev_rn = rn_metrics["ev"]
    physical_ev = phys_metrics["ev"]
    modelled_pop = phys_metrics["pop_pct"]
    expected_shortfall_5pct = phys_metrics["expected_shortfall_5pct"]

    pop = modelled_pop
    ev = physical_ev
    roc_ev = (ev / capital) * 100.0
    max_profit = float(np.max(pnl_real))
    worst_in_grid = float(np.min(pnl_real))

    idx_dn1 = int(np.argmin(np.abs(S_grid - (spot - sd_move))))
    idx_up1 = int(np.argmin(np.abs(S_grid - (spot + sd_move))))
    idx_atm = int(np.argmin(np.abs(S_grid - spot)))
    pnl_atm = float(atm_geom["atm_pnl"])
    pnl_dn1 = float(pnl_real[idx_dn1])
    pnl_up1 = float(pnl_real[idx_up1])

    downside_buffer_pct = (
        min(float(atm_geom["downside_buffer_pct"]), 15.0)
        if atm_geom["lower_censored"]
        else float(atm_geom["downside_buffer_pct"])
    )
    upside_buffer_pct = (
        min(float(atm_geom["upside_buffer_pct"]), 15.0)
        if atm_geom["upper_censored"]
        else float(atm_geom["upside_buffer_pct"])
    )
    symmetric_atm_buffer_pct = min(downside_buffer_pct, upside_buffer_pct) if atm_geom["atm_profitable"] else 0.0
    total_width_pct = (downside_buffer_pct + upside_buffer_pct) if atm_geom["atm_profitable"] else 0.0
    buffer_asymmetry = float(atm_geom["buffer_asymmetry"])
    # Never report censored search bounds or spot as a real breakeven root!
    lower_be = round(float(atm_geom["lower_be"]), 2) if atm_geom["lower_be"] is not None else None
    upper_be = round(float(atm_geom["upper_be"]), 2) if atm_geom["upper_be"] is not None else None
    lower_search_bound = round(float(atm_geom["lower_bound"]), 2) if atm_geom["atm_profitable"] else None
    upper_search_bound = round(float(atm_geom["upper_bound"]), 2) if atm_geom["atm_profitable"] else None
    buffer_pct = total_width_pct

    # Sigma-denominated green band: how many standard deviations (front ATM IV, selected hold
    # horizon) the CONNECTED profitable zone around spot extends on each side. Evaluated at the
    # selected horizon AND at half of it so the band is shown to "roll" with time.
    sd_move_pct = max(sd_move / max(spot, 1e-9) * 100.0, 1e-9)
    green_sigma_down = min(downside_buffer_pct / sd_move_pct, 6.0)
    green_sigma_up = min(upside_buffer_pct / sd_move_pct, 6.0)
    green_sigma_sym = min(symmetric_atm_buffer_pct / sd_move_pct, 6.0)
    if abs(spot_vol_beta) > 1e-6:
        b0_scalar, b0_grid = _make_structure_scalar_and_grid_eval(
            clean_legs, spot, eval_days, curve=curve, spot_vol_beta=0.0
        )
        b0_geom = find_atm_profit_interval(
            b0_scalar, spot, lo_canon, hi_canon, n_side=48, grid_eval_fn=b0_grid, strikes=leg_strikes
        )
        beta0_green_sigma_sym = min(b0_geom["symmetric_atm_buffer_pct"] / sd_move_pct, 6.0)
    else:
        beta0_green_sigma_sym = green_sigma_sym
    rolling_green: List[dict] = [
        {"hold_frac": 1.0, "days": round(eval_days, 4), "sd_pct": round(sd_move_pct, 3),
         "green_sigma_sym": round(green_sigma_sym, 3)}
    ]
    h_half = max(eval_days * 0.5, 0.05)
    if h_half < eval_days - 1e-6:
        sc_half, grid_half = _make_structure_scalar_and_grid_eval(
            clean_legs, spot, h_half, curve=curve, spot_vol_beta=spot_vol_beta
        )
        geom_half = find_atm_profit_interval(
            sc_half, spot, lo_canon, hi_canon, n_side=48, grid_eval_fn=grid_half, strikes=leg_strikes
        )
        sd_half_pct = max(sigma_ref * math.sqrt(h_half / 365.0) * 100.0, 1e-9)
        rolling_green.insert(
            0,
            {"hold_frac": 0.5, "days": round(h_half, 4), "sd_pct": round(sd_half_pct, 3),
             "green_sigma_sym": round(min(geom_half["symmetric_atm_buffer_pct"] / sd_half_pct, 6.0), 3)},
        )

    # 10-Scenario Factorized Matrix & Robust ATM Interval Intersection
    sym_guess = clean_legs[0][0].symbol.split("_")[0] if "_" in clean_legs[0][0].symbol else ""
    scen_summary = compute_scenario_matrix(
        legs=clean_legs,
        spot=spot,
        curve=curve,
        eval_days=eval_days,
        spot_vol_beta=spot_vol_beta,
        sd1_move=sd_move,
        lo_init=lo_canon,
        hi_init=hi_canon,
        symbol=sym_guess,
        robust_policy=robust_policy,
    )

    # Stop-loss / danger trigger levels where realistic P&L breaches -5% of capital (min $35)
    stop_thresh = -max(35.0, 0.05 * capital)
    left_side = np.where((S_grid < spot) & (pnl_real <= stop_thresh))[0]
    right_side = np.where((S_grid > spot) & (pnl_real <= stop_thresh))[0]
    lower_trigger = float(S_grid[left_side[-1]]) if len(left_side) > 0 else None
    upper_trigger = float(S_grid[right_side[0]]) if len(right_side) > 0 else None

    # Core P&L span across +-2% parallel IV shock (retained for backward compatibility)
    core_mask = (S_grid >= spot - sd_move) & (S_grid <= spot + sd_move)
    if np.any(core_mask):
        iv_shock_span = float(np.mean(np.abs(pnl_iv_up[core_mask] - pnl_iv_dn[core_mask])))
        t0_core_min = float(np.min(pnl_t0[core_mask]))
        t0_std = float(np.std(pnl_t0[core_mask]))
    else:
        iv_shock_span = abs(float(pnl_iv_up[idx_atm]) - float(pnl_iv_dn[idx_atm]))
        t0_core_min = 0.0
        t0_std = 999.0

    iv_sensitivity = iv_shock_span / max(capital, 100.0)

    # Net position Greeks
    net_delta = sum(c.delta * q for c, q in clean_legs) * 100.0
    net_gamma = sum(c.gamma * q for c, q in clean_legs) * 100.0
    net_theta = sum(c.theta * q for c, q in clean_legs) * 100.0
    net_vega = sum(c.vega * q for c, q in clean_legs) * 100.0
    net_wvega = sum(c.weighted_vega * q for c, q in clean_legs) * 100.0
    net_volga = sum(c.volga * q for c, q in clean_legs) * 100.0
    net_vanna = sum(c.vanna * q for c, q in clean_legs) * 100.0
    net_debit = cap_bd.net_debit

    audit = run_truth_audit(
        legs=clean_legs,
        spot=spot,
        curve=curve,
        capital=capital,
        iv_shock_dollars=iv_shock_span,
        max_profit=max_profit,
        pnl_atm=pnl_atm,
        buffer_pct=buffer_pct,
        lower_trigger=lower_trigger,
        upper_trigger=upper_trigger,
        symmetric_atm_buffer_pct=symmetric_atm_buffer_pct,
        robust_atm_buffer_pct=scen_summary["robust_atm_buffer_pct"],
        physical_ev=physical_ev,
        fair_ev_rn=fair_ev_rn,
        expected_shortfall_5pct=expected_shortfall_5pct,
        rv_iv_ratio=rv_iv_ratio,
        scenario_matrix=scen_summary["scenarios"],
        net_volga=net_volga,
        net_vanna=net_vanna,
        net_wvega=net_wvega,
        robust_policy=robust_policy,
        green_sigma_sym=green_sigma_sym,
    )

    # Structured Exit Plan aligned with live tent management:
    #   1) 25% profit take (of core tent peak profit inside +-1.5 sigma) + estimated days at ATM to hit it
    #   2) Peak / most favorable tent horizon (auto-discovered optimal hold days)
    #   3) Breakeven proximity exit guards (80% of distance from spot to lower/upper BE)
    tent_core_mask = (S_grid >= spot - 1.5 * sd_move) & (S_grid <= spot + 1.5 * sd_move)
    tent_peak_profit = float(np.max(pnl_real[tent_core_mask])) if np.any(tent_core_mask) else max_profit
    target_25_usd = max(0.0, 0.25 * max(tent_peak_profit, pnl_atm, 0.0))
    est_days_to_25: Optional[float] = None
    if target_25_usd > 1.0 and front_dte > 0.1:
        S_spot_arr = np.array([spot], dtype=float)
        prev_t = 0.0
        prev_p = float(
            price_structure_grid(
                clean_legs, spot, S_spot_arr, 0.0, curve=curve, spot_vol_beta=spot_vol_beta
            )[0]
        )
        n_probes = 12
        for step_i in range(1, n_probes + 1):
            t_probe = front_dte * (step_i / n_probes)
            p_probe = float(
                price_structure_grid(
                    clean_legs, spot, S_spot_arr, t_probe, curve=curve, spot_vol_beta=spot_vol_beta
                )[0]
            )
            if p_probe >= target_25_usd:
                if p_probe > prev_p + 1e-6 and prev_p < target_25_usd:
                    frac = (target_25_usd - prev_p) / (p_probe - prev_p)
                    est_days_to_25 = prev_t + frac * (t_probe - prev_t)
                else:
                    est_days_to_25 = t_probe
                break
            prev_t, prev_p = t_probe, p_probe
    exit_plan = {
        "mode": "auto_peak_tent" if auto_hold else "fixed_hold",
        "optimal_hold_days": round(eval_days, 2),
        "front_dte": round(front_dte, 2),
        "profit_target_25_usd": round(target_25_usd, 2),
        "profit_target_25_roc_pct": round((target_25_usd / max(capital, 50.0)) * 100.0, 2),
        "est_days_to_25pct": round(est_days_to_25, 2) if est_days_to_25 is not None else None,
        "peak_tent_pnl_atm": round(pnl_atm if auto_hold else max(pnl_atm, peak_atm_est), 2),
        "peak_tent_sigma_sym": round(green_sigma_sym if auto_hold else max(green_sigma_sym, peak_sym_sd_est), 2),
        "breakeven_exit_lower": round(spot - 0.80 * (spot - lower_be), 2) if lower_be is not None else None,
        "breakeven_exit_upper": round(spot + 0.80 * (upper_be - spot), 2) if upper_be is not None else None,
        "lower_be": lower_be,
        "upper_be": upper_be,
    }

    audit_bonus = (
        14.0 if audit["overall"] == "PASS" else (0.0 if audit["overall"] == "WARN" else -35.0)
    )
    one_sided_count = sum(
        1 for c, q in clean_legs if q != 0 and (c.one_sided or c.bid == 0.0 or "one_sided" in c.quote_flags)
    )
    stale_count = sum(1 for c, q in clean_legs if q != 0 and "stale" in c.quote_flags)

    score = (
        pop * 1.35
        + min(symmetric_atm_buffer_pct, 8.0) * 6.5
        + min(scen_summary["robust_atm_buffer_pct"], 8.0) * 3.5
        + float(np.clip(roc_ev, -15.0, 25.0)) * 4.5
        + (12.0 if pnl_dn1 > 0 else -6.0)
        + (12.0 if pnl_up1 > 0 else -6.0)
        + (10.0 if pnl_atm > 0 else -18.0)
        + audit_bonus
        - iv_sensitivity * 42.0
        - (abs(net_wvega) / max(capital, 100.0)) * 18.0
        - (abs(t0_core_min) / max(capital, 100.0)) * 35.0
        - (t0_std / max(capital, 100.0)) * 22.0
        - 8.0 * one_sided_count
        - 6.0 * stale_count
    )

    exps_used = sorted(list({c.expiration for c, _ in clean_legs}))
    sig_str = "|".join(f"{c.symbol}:{q}" for c, q in sorted(clean_legs, key=lambda x: x[0].symbol))
    cid = f"{family}_{hashlib.sha256(sig_str.encode('utf-8')).hexdigest()[:12]}"

    return {
        "id": cid,
        "name": name,
        "family": family,
        "num_exps": len(exps_used),
        "expirations": exps_used,
        "data_source": classify_data_source([c.data_source for c, _ in clean_legs]),
        "legs": [
            {
                "symbol": c.symbol,
                "expiration": c.expiration,
                "dte": round(c.dte, 4),
                "strike": round(c.strike, 2),
                "right": c.right,
                "qty": int(q),
                "bid": round(c.bid, 2),
                "ask": round(c.ask, 2),
                "mid": round(c.mid, 4),
                "entry_price": round(
                    c.mid + (0.30 * (c.ask - c.bid) * 0.5 if q > 0 else -0.30 * (c.ask - c.bid) * 0.5),
                    4,
                ),
                "iv": round(c.iv * 100.0, 4),
                "delta": round(c.delta, 4),
                "gamma": round(c.gamma, 5),
                "theta": round(c.theta, 4),
                "vega": round(c.vega, 4),
                "volga": round(c.volga, 5),
                "vanna": round(c.vanna, 5),
                "weighted_vega": round(c.weighted_vega, 4),
                "oi": int(c.oi),
                "volume": int(c.volume),
                "forward": round(c.forward, 4),
                "quote_ts": c.quote_ts,
                "underlying_ts": c.underlying_ts,
                "quote_age_sec": round(c.quote_age_sec, 3) if c.quote_age_sec is not None else None,
                "data_source": c.data_source,
                "one_sided": bool(c.one_sided),
                "quote_flags": list(c.quote_flags),
            }
            for c, q in clean_legs
        ],
        "capital": round(capital, 2),
        "estimated_broker_bpr": cap_bd.estimated_broker_bpr,
        "theoretical_max_loss": cap_bd.theoretical_max_loss,
        "modelled_worst_loss": cap_bd.modelled_worst_loss,
        "stress_loss_12pct_crush": cap_bd.stress_loss_12pct_crush,
        "net_debit": round(net_debit, 2),
        "pop": round(pop, 1),
        "modelled_pop": round(modelled_pop, 1),
        "ev": round(ev, 2),
        "physical_ev": round(physical_ev, 2),
        "fair_ev_rn": round(fair_ev_rn, 2),
        "expected_shortfall_5pct": round(expected_shortfall_5pct, 2),
        "rv_iv_ratio": round(rv_iv_ratio, 3),
        "robust_policy": robust_policy,
        "roc_ev": round(roc_ev, 2),
        "max_profit": round(max_profit, 2),
        "worst_grid": round(worst_in_grid, 2),
        "pnl_atm": round(pnl_atm, 2),
        "pnl_dn1": round(pnl_dn1, 2),
        "pnl_up1": round(pnl_up1, 2),
        "lower_be": lower_be,
        "upper_be": upper_be,
        "lower_search_bound": lower_search_bound,
        "upper_search_bound": upper_search_bound,
        "atm_lower_be": round(atm_geom["lower_be"], 2) if atm_geom["lower_be"] is not None else None,
        "atm_upper_be": round(atm_geom["upper_be"], 2) if atm_geom["upper_be"] is not None else None,
        "lower_censored": bool(atm_geom["lower_censored"]),
        "upper_censored": bool(atm_geom["upper_censored"]),
        "downside_buffer_pct": round(downside_buffer_pct, 2),
        "upside_buffer_pct": round(upside_buffer_pct, 2),
        "symmetric_atm_buffer_pct": round(symmetric_atm_buffer_pct, 2),
        "total_width_pct": round(total_width_pct, 2),
        "buffer_asymmetry": round(buffer_asymmetry, 3),
        "buffer_pct": round(buffer_pct, 2),
        "sd_move_pct": round(sd_move_pct, 3),
        "green_sigma_down": round(green_sigma_down, 3),
        "green_sigma_up": round(green_sigma_up, 3),
        "green_sigma_sym": round(green_sigma_sym, 3),
        "beta0_green_sigma_sym": round(beta0_green_sigma_sym, 3),
        "rolling_green": rolling_green,
        "green_intervals": green_intervals,
        "breakevens": breakevens,
        "robust_atm_buffer_pct": scen_summary["robust_atm_buffer_pct"],
        "robust_downside_buffer_pct": scen_summary["robust_downside_buffer_pct"],
        "robust_upside_buffer_pct": scen_summary["robust_upside_buffer_pct"],
        "robust_lower_be": scen_summary["robust_lower_be"],
        "robust_upper_be": scen_summary["robust_upper_be"],
        "scenarios": scen_summary["scenarios"],
        "lower_trigger": round(lower_trigger, 2) if lower_trigger else None,
        "upper_trigger": round(upper_trigger, 2) if upper_trigger else None,
        "iv_shock_span": round(iv_shock_span, 2),
        "net_delta": round(net_delta, 2),
        "net_gamma": round(net_gamma, 3),
        "net_theta": round(net_theta, 2),
        "net_vega": round(net_vega, 2),
        "net_volga": round(net_volga, 3),
        "net_vanna": round(net_vanna, 3),
        "net_wvega": round(net_wvega, 2),
        "score": round(float(score), 2),
        "eval_days": round(eval_days, 4),
        "auto_hold": bool(auto_hold),
        "exit_plan": exit_plan,
        "audit": audit,
        "_raw_legs": clean_legs,
    }
