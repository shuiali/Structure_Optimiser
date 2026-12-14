"""
UPGRADE v3.3 — True SPX VRP-MILP Wide-Tent Engine & 3-Exp Desk Family Discovery.

Discovers and benchmarks defined-risk multi-expiration neutral wide-tent structures:
  1. **True SPX VRP-MILP Engine (HiGHS)**:
     - Optimizes directly on the Fat-Tailed Skewed Student-t SPX VRP distribution
       (df=5, left skew=-0.35, two-way forward-variance conservation, realistic slippage +
       commissions, and asset-class spot-vol beta).
     - Clean 36-48 contract grid across 3 expirations (T1 ~3-14d / T2 ~18-25d / T3 ~30-45d,
       6-8 strikes per side spanning +-2.5 sigma).
     - 4 to 8 legs (q in {0, 1, 2}), strict per-expiration cumulative defined risk.
     - Hard constraints: |Net_Delta| <= 6 shares, Net_Volga >= 0 preference, hard wide core
       floor >= +0.5% of max_loss_cap across +-1.4 sigma, hard dual-direction +-3% IV survival
       at ATM, and max stress loss cap (user max_capital or 2.0x ATM straddle width).
  2. **3-Exp IC + Dual-Calendar (8 legs, T1/T2/T3)** & **3-Exp Dual-BWB** Desk Families
     competing head-to-head with VRP-MILP, Flyagonal, Flydagonal, and Double Diagonals.
  3. **Auto Peak-Tent Horizon**: When `hold_days` is omitted or <= 0, automatically targets
     front DTE 3-14d and selects the most favorable tent horizon per candidate alongside
     structured 25% profit target, peak tent, and breakeven-proximity exit rules.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pricing import (
    ForwardCurve,
    OptionContract,
    evaluate_candidate,
    price_structure_grid,
    resolve_reference_atm_iv_and_drift,
    skew_t_pdf,
    verify_cumulative_defined_risk,
)

AUDIT_TIER = {"PASS": 0, "WARN": 1, "FAIL": 2}
ELIGIBILITY_TIER = {"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}
VALID_RANK_MODES = ("balanced", "buffer", "expectancy", "score")

DELTA_LIMIT_SHARES = 6.0  # Strict neutrality: |Net_Delta| <= 6 shares (+-0.06/sh)
SIGMA_LADDER = (1.4, 1.2, 1.0, 0.75)
MIN_LEGS = 4
MAX_LEGS = 8
MAX_LEG_QTY_DEFAULT = 2
MAX_TOTAL_CONTRACTS = 12
MIN_MARGIN_USD = 2.0

# Symmetric spot grid in units of sd_eval = spot * sigma_ref * sqrt(eval_days / 365)
_U_BAND = np.round(np.linspace(-2.0, 2.0, 15), 6)
_U_TAIL = np.array([-4.5, -3.0, 3.0, 4.5])
U_ALL = np.unique(np.concatenate([_U_BAND, _U_TAIL]))
_U_HALF = np.round(np.linspace(-1.2, 1.2, 5), 6)
IV_SHOCK = 0.03

# 7 strikes per side across +-2.5 sigma -> up to 14 contracts/exp x 3 exps = 42 contracts (in 36-48 target)
_STRIKE_SD_OFFSETS = (0.0, 0.40, 0.85, 1.25, 1.65, 2.05, 2.50)


# =============================================================================
# 0. SMALL HELPERS
# =============================================================================

def canonical_legs_signature(legs: Sequence) -> Tuple[Tuple[str, int], ...]:
    """Canonical hashable key for a leg list: sorted (option_symbol, non-zero qty) pairs."""
    agg: Dict[str, int] = {}
    for item in legs:
        if isinstance(item, dict):
            sym = str(item.get("symbol") or item.get("option_symbol") or "")
            qty = int(item.get("qty", 0))
        else:
            c, q = item
            sym = str(c.symbol)
            qty = int(q)
        if sym and qty != 0:
            agg[sym] = agg.get(sym, 0) + qty
    return tuple(sorted((sym, qty) for sym, qty in agg.items() if qty != 0))


def group_by_exp(contracts: Sequence[OptionContract]) -> Dict[str, List[OptionContract]]:
    out: Dict[str, List[OptionContract]] = {}
    for c in contracts:
        out.setdefault(c.expiration, []).append(c)
    return dict(sorted(out.items(), key=lambda kv: (kv[1][0].dte, kv[0])))


def merge_legs(raw: Sequence[Tuple[OptionContract, int]]) -> List[Tuple[OptionContract, int]]:
    qty_map: Dict[str, Tuple[OptionContract, int]] = {}
    for c, q in raw:
        qi = int(q)
        if qi == 0:
            continue
        if c.symbol in qty_map:
            qty_map[c.symbol] = (c, qty_map[c.symbol][1] + qi)
        else:
            qty_map[c.symbol] = (c, qi)
    return [(c, q) for c, q in qty_map.values() if q != 0]


def new_search_diagnostics(expirations_loaded: int = 0) -> dict:
    """Coverage + solver telemetry for the VRP-MILP & desk-family engine."""
    return {
        "expirations_loaded": int(expirations_loaded),
        "windows": [],
        "families_tested": {},
        "candidates_generated": 0,
        "candidates_evaluated": 0,
        "rejected_by_reason": {},
        "milp_status": [],
        "milp_summary": {
            "runs": 0,
            "optimal": 0,
            "time_limit": 0,
            "infeasible": 0,
            "accepted": 0,
            "max_mip_gap": None,
            "hit_time_limit": False,
            "budget_exhausted": False,
        },
        "band_feasibility": {},
        "eligibility_counts": {"qualified": 0, "warn": 0, "rejected": 0, "pareto": 0},
    }


def _bump_reason(diagnostics: Optional[dict], bucket: str, reason: str, count: int = 1) -> None:
    if diagnostics is None:
        return
    tbl = diagnostics.setdefault(bucket, {})
    tbl[reason] = int(tbl.get(reason, 0)) + count


# =============================================================================
# 1. CLASSIFICATION & CONSTRAINT-FIRST RANKING
# =============================================================================

HARD_AUDIT_GATES = {
    "defined_risk": "naked_risk",
    "parity_integrity": "parity_fail",
    "expectancy_gate": "negative_ev",
}


def enrich_and_classify_candidate(
    cand: dict,
    delta_limit: float = DELTA_LIMIT_SHARES,
    min_band_sigma: float = 1.0,
) -> dict:
    """
    Attaches derived metrics and an explicit constraint-first verdict:
      QUALIFIED : ATM green, positive Fat-Tailed VRP Physical_EV, two-sided green band >= `min_band_sigma`
                  (and flat-IV beta=0 band >= 0.75 * min_band_sigma — never a spot-vol mirage),
                  delta neutral (<= delta_limit), modelled POP >= 55%, and Truth Audit PASS.
      WARN      : valid defined-risk positive-ATM structure missing a soft criterion.
      REJECTED  : red ATM core, negative Physical_EV, or hard audit FAIL.
    """
    cap = max(float(cand.get("capital", 0.0)), 50.0)
    phys_ev = float(cand.get("physical_ev", cand.get("ev", 0.0)))
    pnl_atm = float(cand.get("pnl_atm", 0.0))
    net_delta = float(cand.get("net_delta", 0.0))
    band = float(cand.get("green_sigma_sym", 0.0))
    band_b0 = float(cand.get("beta0_green_sigma_sym", band))
    pop = float(cand.get("modelled_pop", cand.get("pop", 0.0)))
    audit = cand.get("audit") or {"overall": "FAIL", "gates": []}
    audit_overall = str(audit.get("overall", "FAIL"))
    scenarios = cand.get("scenarios") or []

    vol_ids = {"iv_up_3", "iv_dn_3", "twist_front_up", "twist_front_dn", "skew_steepen", "skew_flatten"}
    vol_scens = [s for s in scenarios if s.get("id") in vol_ids]
    if vol_scens:
        worst = min(float(s.get("delta_from_baseline", 0.0)) for s in vol_scens)
        iv_det_pct = max(0.0, (-worst / cap) * 100.0)
    else:
        iv_det_pct = (float(cand.get("iv_shock_span", 0.0)) / cap) * 100.0

    reasons: List[str] = []
    hard = False
    if pnl_atm <= 0.0:
        reasons.append("red_atm_core")
        hard = True
    if phys_ev <= 0.0:
        reasons.append("negative_ev")
        hard = True
    for g in audit.get("gates") or []:
        if g.get("status") == "FAIL":
            gid = str(g.get("id", ""))
            mapped = HARD_AUDIT_GATES.get(gid, f"{gid}_fail" if gid else "audit_fail")
            if mapped not in reasons:
                reasons.append(mapped)
            hard = True
    if abs(net_delta) > delta_limit + 1e-6:
        reasons.append("delta_exceeded")
    if band + 1e-9 < min_band_sigma:
        reasons.append("narrow_band")
    if band_b0 + 1e-9 < min_band_sigma * 0.75:
        reasons.append("beta_mirage")
    if pop < 55.0:
        reasons.append("low_pop")

    if hard or audit_overall == "FAIL":
        eligibility = "REJECTED"
    elif audit_overall == "PASS" and not reasons:
        eligibility = "QUALIFIED"
    else:
        eligibility = "WARN"

    cand["delta_limit"] = float(delta_limit)
    cand["iv_deterioration"] = round(iv_det_pct, 2)
    cand["scenarios_passing_atm"] = int(sum(1 for s in scenarios if s.get("passes_atm")))
    cand["ev_roc"] = round((phys_ev / cap) * 100.0, 2)
    cand["rejection_reasons"] = reasons
    cand["eligibility"] = eligibility
    cand.setdefault("pareto_optimal", False)
    return cand


def _composite(r: dict) -> float:
    cap = max(float(r.get("capital", 0.0)), 50.0)
    band = min(float(r.get("green_sigma_sym", 0.0)), 3.0)
    band_b0 = min(float(r.get("beta0_green_sigma_sym", band)), 3.0)
    eff_band = min(band, band_b0)
    roll = [float(x.get("green_sigma_sym", 0.0)) for x in (r.get("rolling_green") or [])]
    roll_min = min(min(roll), 2.5) if roll else 0.0
    pop = float(r.get("modelled_pop", r.get("pop", 0.0)))
    ev_roc = float(np.clip((float(r.get("physical_ev", r.get("ev", 0.0))) / cap) * 100.0, -20.0, 40.0))
    iv_det = float(r.get("iv_deterioration", 0.0))
    volga_bonus = 2.5 if float(r.get("net_volga", 0.0)) >= 0.0 else -1.5
    multi_exp_bonus = 4.5 if int(r.get("num_exps", 1)) >= 3 else (2.0 if int(r.get("num_exps", 1)) >= 2 else 0.0)
    cap_pen = 4.0 * max(0.0, math.log10(cap / 500.0))
    return (
        38.0 * eff_band
        + 12.0 * roll_min
        + 0.45 * pop
        + 2.8 * ev_roc
        + volga_bonus
        + multi_exp_bonus
        - 0.7 * iv_det
        - cap_pen
    )


def rank_candidates(results: Sequence[dict], sort_mode: str = "balanced") -> List[dict]:
    """Eligibility tier first (QUALIFIED > WARN > REJECTED, fallback to audit tier), then objective."""
    mode = sort_mode if sort_mode in VALID_RANK_MODES else "balanced"

    def _key(r: dict) -> tuple:
        if "eligibility" in r:
            tier = ELIGIBILITY_TIER.get(str(r.get("eligibility")), 2)
        else:
            tier = AUDIT_TIER.get(str((r.get("audit") or {}).get("overall", "FAIL")), 2)
        cap = max(float(r.get("capital", 0.0)), 50.0)
        ev_cap = float(r.get("physical_ev", r.get("ev", 0.0))) / cap
        band = min(float(r.get("green_sigma_sym", 0.0)), float(r.get("beta0_green_sigma_sym", 99.0)))
        comp = _composite(r)
        sc = float(r.get("score", 0.0))
        if mode == "score":
            return (tier, -sc)
        if mode == "buffer":
            return (tier, -round(min(band, 4.0), 2), -comp, -sc)
        if mode == "expectancy":
            return (tier, -ev_cap, -band, -sc)
        return (tier, -comp, -sc)

    return sorted(results, key=_key)


def mark_pareto_front(candidates: List[dict]) -> List[dict]:
    """Non-dominated set over (dual-surface green band σ, EV/cap, POP, -iv_det) within best tier."""
    for c in candidates:
        c["pareto_optimal"] = False
    if not candidates:
        return candidates
    pool = candidates
    for tier_name in ("QUALIFIED", "WARN", "REJECTED"):
        sub = [c for c in candidates if c.get("eligibility") == tier_name]
        if sub:
            pool = sub
            break
    objs = []
    for c in pool:
        cap = max(float(c.get("capital", 0.0)), 50.0)
        band = min(float(c.get("green_sigma_sym", 0.0)), float(c.get("beta0_green_sigma_sym", 99.0)))
        objs.append(
            (
                band,
                float(c.get("physical_ev", 0.0)) / cap,
                float(c.get("modelled_pop", 0.0)),
                -float(c.get("iv_deterioration", 0.0)),
            )
        )
    eps = 1e-9
    for i, oi in enumerate(objs):
        dominated = any(
            all(oj[k] >= oi[k] - eps for k in range(4)) and any(oj[k] > oi[k] + eps for k in range(4))
            for j, oj in enumerate(objs)
            if j != i
        )
        pool[i]["pareto_optimal"] = not dominated
    return candidates


# =============================================================================
# 2. 3-EXPIRATION WINDOWS & 36-48 CONTRACT +-2.5 SIGMA STRIKE POOLS
# =============================================================================

def _closest_exp_by_dte(exps: Sequence[str], dte_map: Dict[str, float], target_dte: float, min_dte: float = 0.0) -> Optional[str]:
    elig = [e for e in exps if dte_map[e] >= min_dte]
    if not elig:
        return None
    return min(elig, key=lambda e: abs(dte_map[e] - target_dte))


def _select_windows(
    exps: List[str],
    by_exp: Dict[str, List[OptionContract]],
    hold_days: Optional[float],
) -> List[List[str]]:
    """
    Constructs clean 3-expiration (T1 / T2 / T3) windows prioritizing front expirations
    in the 3-14 DTE sweet spot (~4-7d and ~10-14d) paired with mid (~18-25d) and back (~30-45d)
    expirations, falling back gracefully to available expirations within user Min/Max DTE.
    """
    dte = {e: by_exp[e][0].dte for e in exps}
    auto_mode = hold_days is None or float(hold_days) <= 0.0
    min_front = 2.5 if auto_mode else max(1.5, float(hold_days))
    viable = [e for e in exps if dte[e] >= min_front] or list(exps)
    viable = sorted(viable, key=lambda e: dte[e])
    front_pool = ([e for e in viable if 2.5 <= dte[e] <= 14.5] if auto_mode else viable) or viable
    n = len(viable)

    windows: List[List[str]] = []
    seen: set = set()

    def add(w: List[Optional[str]]) -> None:
        cleaned = [e for e in w if e is not None]
        ordered = sorted(list(dict.fromkeys(cleaned)), key=lambda e: (dte[e], e))
        key = tuple(ordered)
        if ordered and key not in seen:
            seen.add(key)
            windows.append(ordered)

    if n >= 3:
        # Canonical SPX VRP 3-exp triad: ~10d / ~20d / ~35-42d
        t1_std = _closest_exp_by_dte(front_pool, dte, 10.0, min_dte=min_front)
        t2_std = _closest_exp_by_dte(viable, dte, 21.0, min_dte=(dte[t1_std] + 3.0) if t1_std else min_front)
        t3_std = _closest_exp_by_dte(viable, dte, 38.0, min_dte=(dte[t2_std] + 4.0) if t2_std else min_front)
        add([t1_std, t2_std, t3_std])

        # Fast-front 3-exp triad in 3-14d window: ~5-7d / ~14-18d / ~28-35d
        t1_fast = _closest_exp_by_dte(front_pool, dte, 5.5, min_dte=min_front)
        t2_fast = _closest_exp_by_dte(viable, dte, 16.0, min_dte=(dte[t1_fast] + 3.0) if t1_fast else min_front)
        t3_fast = _closest_exp_by_dte(viable, dte, 32.0, min_dte=(dte[t2_fast] + 4.0) if t2_fast else min_front)
        add([t1_fast, t2_fast, t3_fast])

        # Swing 3-exp triad: ~14d / ~25d / furthest
        t1_sw = _closest_exp_by_dte(front_pool, dte, 14.0, min_dte=min_front)
        t2_sw = _closest_exp_by_dte(viable, dte, 25.0, min_dte=(dte[t1_sw] + 3.0) if t1_sw else min_front)
        add([t1_sw, t2_sw, viable[-1]])

        # Guarantee at least 3 distinct windows even on compact chains
        if len(windows) < 3:
            add([viable[0], viable[n // 2], viable[-1]])
        if len(windows) < 3:
            add([viable[0], viable[min(1, n - 1)], viable[-1]])
        if len(windows) < 3:
            add([viable[0], viable[-1]])
    elif n == 2:
        add([viable[0], viable[1]])
    else:
        add(viable)

    return windows[:4]


def _liquid_opts(opts: Sequence[OptionContract]) -> List[OptionContract]:
    good = [
        c
        for c in opts
        if c.bid > 0.0
        and c.ask >= c.bid
        and c.oi >= 50
        and not (c.mid >= 1.0 and (c.ask - c.bid) > 0.50 and (c.ask - c.bid) / c.mid > 0.40)
    ]
    return good or [c for c in opts if c.bid > 0.0 and c.ask >= c.bid]


def _pick_strike(
    opts: Sequence[OptionContract],
    right: str,
    target_strike: float,
) -> Optional[OptionContract]:
    side = [c for c in opts if c.right == right]
    if not side:
        return None
    return min(side, key=lambda c: (abs(c.strike - target_strike), abs(c.ask - c.bid)))


def _build_pool(
    by_exp: Dict[str, List[OptionContract]],
    window: List[str],
    spot: float,
    curve: ForwardCurve,
) -> List[OptionContract]:
    """
    Builds a clean 36-48 contract grid across the window's expirations:
    6-8 strikes per side spanning +-2.5 sigma around forward/spot.
    """
    pool: List[OptionContract] = []
    seen: set = set()
    # Adjust strikes per side so 3-exp windows stay cleanly in 36-48 contracts
    offsets = _STRIKE_SD_OFFSETS if len(window) <= 3 else _STRIKE_SD_OFFSETS[:6]

    for e in window:
        opts = _liquid_opts(by_exp[e])
        if not opts:
            continue
        info = curve.by_exp.get(e)
        dte = max(opts[0].dte, 0.5)
        atm_iv = info.atm_iv if (info is not None and info.atm_iv > 0.02) else float(np.mean([c.iv for c in opts]))
        sd_exp = max(spot * atm_iv * math.sqrt(dte / 365.0), spot * 0.008)
        ref_center = info.forward if (info is not None and info.forward > 0) else spot

        for right, sign in (("C", +1.0), ("P", -1.0)):
            side = [c for c in opts if c.right == right]
            if not side:
                continue
            for m in offsets:
                tgt_k = max(0.5, ref_center + sign * m * sd_exp)
                best = min(side, key=lambda c: abs(c.strike - tgt_k))
                if best.symbol not in seen:
                    seen.add(best.symbol)
                    pool.append(best)

    return pool


def _unit_columns(
    pool: Sequence[OptionContract],
    spot: float,
    curve: ForwardCurve,
    S: np.ndarray,
    h: float,
    beta: float,
    front_ref: Tuple[float, float],
    iv_shift: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact single-leg P&L columns (buy / sell) from the canonical pricer (incl. slippage + commissions)."""
    n = len(pool)
    m_buy = np.empty((len(S), n))
    m_sell = np.empty((len(S), n))
    for i, c in enumerate(pool):
        for sign, out in ((1, m_buy), (-1, m_sell)):
            out[:, i] = price_structure_grid(
                [(c, sign)],
                spot,
                S,
                h,
                curve=curve,
                spot_vol_beta=beta,
                manual_iv_shift=iv_shift,
                front_ref=front_ref,
            )
    return m_buy, m_sell


# =============================================================================
# 3. TRUE SPX VRP-MILP WIDE-TENT ENGINE (HIGHS)
# =============================================================================

def _status_str(code: int) -> str:
    return {0: "OPTIMAL", 1: "TIME_LIMIT", 2: "INFEASIBLE"}.get(code, "OTHER")


def search_milp_structures(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float],
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 0.80,
    robust_policy: str = "iv_robust",
    max_leg_qty: int = MAX_LEG_QTY_DEFAULT,
    max_total_contracts: int = MAX_TOTAL_CONTRACTS,
    diagnostics: Optional[dict] = None,
    min_band_sigma: float = 1.0,
    rank_mode: str = "balanced",
    time_budget_sec: float = 16.0,
    per_solve_sec: float = 4.0,
    mip_gap: float = 0.03,
    sigma_ladder: Sequence[float] = SIGMA_LADDER,
) -> List[dict]:
    exps = list(by_exp.keys())
    if not exps:
        return []

    t_start = time.perf_counter()
    deadline = t_start + float(time_budget_sec)
    # Section 3: q in {0, 1, 2} for VRP-MILP (respecting lower user cap if 1)
    q_max = max(1, min(2, int(max_leg_qty)))
    auto_hold = hold_days is None or float(hold_days) <= 0.0
    enforce_dual_surface = abs(beta) > 1e-6
    windows = _select_windows(exps, by_exp, hold_days)

    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    seen_sigs: set = set()

    for w_idx, win in enumerate(windows):
        now_t = time.perf_counter()
        if now_t > deadline:
            if diagnostics is not None:
                diagnostics["milp_summary"]["budget_exhausted"] = True
            break
        rem_wins = max(1, len(windows) - w_idx)
        win_deadline = min(deadline, now_t + max(1.2, (deadline - now_t) / rem_wins))

        pool = _build_pool(by_exp, win, spot, curve)
        N = len(pool)
        if N < 6:
            continue

        front_exp = win[0]
        front_cs = [c for c in pool if c.expiration == front_exp]
        if not front_cs:
            continue
        front_c = min(front_cs, key=lambda c: abs(c.strike - spot))
        front_dte = front_c.dte
        if auto_hold:
            # Target mature tent (~78% of front DTE, or expiry on very short <=4d fronts)
            eval_days = front_dte if front_dte <= 4.0 else min(front_dte, max(2.5, 0.78 * front_dte))
        else:
            eval_days = min(max(float(hold_days), 0.25), front_dte)

        info_f = curve.by_exp.get(front_exp)
        front_atm = (
            info_f.atm_iv
            if (info_f is not None and info_f.atm_iv > 1e-6)
            else float(np.mean([c.iv for c in front_cs]))
        )
        front_ref = (front_dte, front_atm)

        # Sensible Max Stress Loss Cap: user max_capital OR 2.0x ATM straddle width when unlimited
        front_all_c = [c for c in by_exp[front_exp] if c.right == "C"]
        front_all_p = [c for c in by_exp[front_exp] if c.right == "P"]
        atm_c = min(front_all_c, key=lambda c: abs(c.strike - spot)) if front_all_c else front_c
        atm_p = min(front_all_p, key=lambda c: abs(c.strike - spot)) if front_all_p else front_c
        straddle_usd = max((atm_c.mid + atm_p.mid) * 100.0, spot * 0.015 * 100.0)
        loss_cap = float(max_cap) if max_cap > 0 else max(600.0, 2.0 * straddle_usd)
        # Hard Wide Core Floor: +0.5% of max_loss_cap (with safe minimum $2)
        core_floor_usd = max(MIN_MARGIN_USD, 0.005 * loss_cap)

        sigma_ref, rn_drift = resolve_reference_atm_iv_and_drift([(front_c, 1)], spot, curve, eval_days)
        sigma_phys = float(min(1.5, max(0.04, sigma_ref * max(0.25, rv_iv_ratio))))
        T_eval = max(eval_days, 0.05) / 365.0
        sd_eval = spot * sigma_ref * math.sqrt(T_eval)

        S_all = np.maximum(0.5, spot + U_ALL * sd_eval)
        K = len(S_all)
        idx_atm = int(np.argmin(np.abs(S_all - spot)))

        h_half = max(eval_days * 0.5, 0.05)
        sd_half = spot * sigma_ref * math.sqrt(h_half / 365.0)
        S_half = np.maximum(0.5, spot + _U_HALF * sd_half)
        Kh = len(S_half)

        # Exact single-leg columns for realistic beta (with slippage + commissions) & flat-IV beta=0
        Mb_r, Ms_r = _unit_columns(pool, spot, curve, S_all, eval_days, beta, front_ref)
        if enforce_dual_surface:
            Mb_0, Ms_0 = _unit_columns(pool, spot, curve, S_all, eval_days, 0.0, front_ref)
        else:
            Mb_0, Ms_0 = Mb_r, Ms_r
        Mb_h, Ms_h = _unit_columns(pool, spot, curve, S_half, h_half, beta, front_ref)

        # Fat-Tailed Skewed Student-t SPX VRP distribution weights (df=5, left skew=-0.35)
        zz = (np.log(S_all / spot) - (rn_drift - 0.5 * sigma_phys**2) * T_eval) / (
            sigma_phys * math.sqrt(T_eval)
        )
        # Trapezoidal integration spacing on non-uniform U_ALL grid
        dS_w = np.gradient(S_all)
        pw = np.maximum(0.0, dS_w * skew_t_pdf(zz) / (S_all * sigma_phys * math.sqrt(T_eval)))
        pw_sum = float(np.sum(pw))
        pw = pw / pw_sum if pw_sum > 0 else np.full(K, 1.0 / K)
        # Optimize directly on realistic Fat-Tailed SPX VRP distribution
        ev_b = pw @ Mb_r
        ev_s = pw @ Ms_r

        # Dual-direction +-3% parallel IV columns at ATM (and +-1 sigma for soft resilience)
        S_iv = np.array([max(0.5, spot - sd_eval), spot, spot + sd_eval], dtype=float)
        Mb_up, Ms_up = _unit_columns(pool, spot, curve, S_iv, eval_days, beta, front_ref, iv_shift=+IV_SHOCK)
        Mb_dn, Ms_dn = _unit_columns(pool, spot, curve, S_iv, eval_days, beta, front_ref, iv_shift=-IV_SHOCK)

        # Variables: qp(N), qm(N), zb(N), zs(N), t(1), L(1), u_volga(1), u_h(Kh), u_iv(6)
        nv = 4 * N + 3 + Kh + 6
        iqp, iqm = slice(0, N), slice(N, 2 * N)
        izb, izs = slice(2 * N, 3 * N), slice(3 * N, 4 * N)
        it, iL, iuvolga = 4 * N, 4 * N + 1, 4 * N + 2
        iuh = slice(4 * N + 3, 4 * N + 3 + Kh)
        iuiv = slice(4 * N + 3 + Kh, nv)

        integrality = np.zeros(nv)
        integrality[: 4 * N] = 1
        lb = np.zeros(nv)
        ub = np.full(nv, np.inf)
        ub[iqp] = float(q_max)
        ub[iqm] = float(q_max)
        ub[izb] = 1.0
        ub[izs] = 1.0
        lb[it] = MIN_MARGIN_USD
        ub[iL] = loss_cap

        base_rows: List[np.ndarray] = []
        base_lb: List[float] = []
        base_ub: List[float] = []

        def add_row(row: np.ndarray, lo: float, hi: float) -> None:
            base_rows.append(row)
            base_lb.append(lo)
            base_ub.append(hi)

        # 1. Exact mutual exclusion & active-leg indicators
        for i in range(N):
            r = np.zeros(nv); r[i] = 1.0; r[2 * N + i] = -float(q_max); add_row(r, -np.inf, 0.0)
            r = np.zeros(nv); r[i] = 1.0; r[2 * N + i] = -1.0; add_row(r, 0.0, np.inf)
            r = np.zeros(nv); r[N + i] = 1.0; r[3 * N + i] = -float(q_max); add_row(r, -np.inf, 0.0)
            r = np.zeros(nv); r[N + i] = 1.0; r[3 * N + i] = -1.0; add_row(r, 0.0, np.inf)
            r = np.zeros(nv); r[2 * N + i] = 1.0; r[3 * N + i] = 1.0; add_row(r, -np.inf, 1.0)

        # 2. Legs & Qty: 4 to 8 legs, at least 1 long & 1 short, total contracts <= max_total_contracts
        r = np.zeros(nv); r[izb] = 1.0; r[izs] = 1.0; add_row(r, float(MIN_LEGS), float(MAX_LEGS))
        r = np.zeros(nv); r[izb] = 1.0; add_row(r, 1.0, np.inf)
        r = np.zeros(nv); r[izs] = 1.0; add_row(r, 1.0, np.inf)
        r_tot = np.zeros(nv); r_tot[iqp] = 1.0; r_tot[iqm] = 1.0
        add_row(r_tot, float(MIN_LEGS), float(max(8, int(max_total_contracts))))

        # 3. Genuine multi-expiration structure when window has >= 2 expiries (front short + back long)
        if len(win) >= 2:
            rf_s = np.zeros(nv)
            rb_l = np.zeros(nv)
            for i, c in enumerate(pool):
                if c.expiration == front_exp:
                    rf_s[3 * N + i] = 1.0
                else:
                    rb_l[2 * N + i] = 1.0
            add_row(rf_s, 1.0, np.inf)
            add_row(rb_l, 1.0, np.inf)

        # 4. Strict per-expiration cumulative defined risk (cum_C >= 0, cum_P >= 0 at EVERY expiration)
        for idx_e, e in enumerate(win):
            rc = np.zeros(nv)
            rp = np.zeros(nv)
            for i, c in enumerate(pool):
                if c.expiration >= e:
                    tgt = rc if c.right == "C" else rp
                    tgt[i] = 1.0
                    tgt[N + i] = -1.0
            add_row(rc, 0.0, 2.0 if idx_e == 0 else np.inf)
            add_row(rp, 0.0, 2.0 if idx_e == 0 else np.inf)

        # 5. Strict Neutrality: |Net_Delta| <= 6.0 shares (+-0.06 per share)
        rd = np.zeros(nv)
        for i, c in enumerate(pool):
            rd[i], rd[N + i] = c.delta * 100.0, -c.delta * 100.0
        add_row(rd, -DELTA_LIMIT_SHARES, DELTA_LIMIT_SHARES)

        # 6. Positive Vol Convexity preference: Net_Volga + u_volga >= 0 (heavily penalized if negative)
        rvg = np.zeros(nv)
        for i, c in enumerate(pool):
            rvg[i], rvg[N + i] = c.volga * 100.0, -c.volga * 100.0
        rvg[iuvolga] = 1.0
        add_row(rvg, 0.0, np.inf)

        # Optional debit bound against loss_cap
        r_deb = np.zeros(nv)
        for i, c in enumerate(pool):
            r_deb[i] = c.mid * 100.0
            r_deb[N + i] = -c.mid * 100.0
        add_row(r_deb, -np.inf, loss_cap)

        # 7. Max Stress Loss Cap epigraph across BOTH surfaces: PnL_k + L_max >= 0
        for k in range(K):
            r1 = np.zeros(nv); r1[iqp] = Mb_r[k]; r1[iqm] = Ms_r[k]; r1[iL] = 1.0; add_row(r1, 0.0, np.inf)
            if enforce_dual_surface:
                r2 = np.zeros(nv); r2[iqp] = Mb_0[k]; r2[iqm] = Ms_0[k]; r2[iL] = 1.0; add_row(r2, 0.0, np.inf)

        # 8. Soft rolling half-hold shortfall rows
        for k in range(Kh):
            r = np.zeros(nv); r[iqp] = Mb_h[k]; r[iqm] = Ms_h[k]; r[4 * N + 3 + k] = 1.0; add_row(r, 0.0, np.inf)

        # 9. Soft +-3% IV shortfall rows around +-1 sigma & ATM
        for idx_s, (Mbv, Msv) in enumerate(((Mb_up, Ms_up), (Mb_dn, Ms_dn))):
            for j in range(3):
                r = np.zeros(nv)
                r[iqp] = Mbv[j]
                r[iqm] = Msv[j]
                r[4 * N + 3 + Kh + idx_s * 3 + j] = 1.0
                add_row(r, 0.0, np.inf)

        A_base = np.vstack(base_rows)
        lb_base = np.array(base_lb)
        ub_base = np.array(base_ub)

        # Hard Dual-Direction IV Survival rows at ATM: PnL(ATM, +3% IV) >= 1.0 AND PnL(ATM, -3% IV) >= 1.0
        r_iv_up_atm = np.zeros(nv); r_iv_up_atm[iqp] = Mb_up[1]; r_iv_up_atm[iqm] = Ms_up[1]
        r_iv_dn_atm = np.zeros(nv); r_iv_dn_atm[iqp] = Mb_dn[1]; r_iv_dn_atm[iqm] = Ms_dn[1]

        win_label = "+".join(f"{by_exp[e][0].dte:.0f}d" for e in win)
        if diagnostics is not None:
            diagnostics["windows"].append({"window": win_label, "pool": N, "eval_days": round(eval_days, 3)})

        # ---- Descend sigma ladder starting at +-1.4 sigma (Hard Wide Core Floor + Hard +-3% IV) ----
        prior_supports: List[List[int]] = []
        iv_weight_mult = 0.35 if robust_policy == "long_vol_convexity" else 1.0
        volga_pen = 8.0 if robust_policy == "long_vol_convexity" else 3.5

        for z in sigma_ladder:
            if time.perf_counter() > win_deadline:
                if time.perf_counter() > deadline and diagnostics is not None:
                    diagnostics["milp_summary"]["budget_exhausted"] = True
                break

            sel = np.where(np.abs(U_ALL) <= z + 1e-9)[0]
            brows: List[np.ndarray] = []
            blb: List[float] = []
            for k in sel:
                # Hard Wide Core Floor on realistic surface: PnL_k >= t
                r1 = np.zeros(nv); r1[iqp] = Mb_r[k]; r1[iqm] = Ms_r[k]; r1[it] = -1.0
                brows.append(r1); blb.append(0.0)
                if enforce_dual_surface:
                    # Dual-surface anti-mirage guard on beta=0 surface (non-negative inside core)
                    r2 = np.zeros(nv); r2[iqp] = Mb_0[k]; r2[iqm] = Ms_0[k]
                    brows.append(r2); blb.append(0.0)

            # Enforce hard dual-direction +-3% IV survival at ATM
            brows.append(r_iv_up_atm); blb.append(1.0)
            brows.append(r_iv_dn_atm); blb.append(1.0)

            A_band = np.vstack([A_base, np.vstack(brows)])
            lb_band = np.concatenate([lb_base, np.array(blb)])
            ub_band = np.concatenate([ub_base, np.full(len(brows), np.inf)])

            # Target +0.5% of loss_cap floor on primary +-1.4 sigma pass; gracefully relax floor if needed on narrow bands
            lb_z = lb.copy()
            lb_z[it] = core_floor_usd if z >= 1.2 else MIN_MARGIN_USD

            profiles = [
                ("VRP-WideTent", 1.35, 0.85, 0.8, 0.45 * iv_weight_mult, 0.08, False),
                ("VRP-3Exp", 1.10, 0.65, 1.0, 0.65 * iv_weight_mult, 0.08, len(win) >= 3),
            ]
            hit_z = False
            for prof_name, w_ev, w_t, w_h, w_iv, w_L, force_3e in profiles:
                if time.perf_counter() > win_deadline:
                    break
                if prof_name != "VRP-WideTent" and not hit_z:
                    break

                co = np.zeros(nv)
                co[iqp] = -w_ev * ev_b
                co[iqm] = -w_ev * ev_s
                co[it] = -w_t
                co[iL] = w_L
                co[iuvolga] = volga_pen
                co[iuh] = w_h / Kh
                co[iuiv] = w_iv
                co[izb] = 0.6
                co[izs] = 0.6

                ex_r: List[np.ndarray] = []
                ex_l: List[float] = []
                ex_u: List[float] = []
                if force_3e:
                    for ek in win:
                        r = np.zeros(nv)
                        for i, c in enumerate(pool):
                            if c.expiration == ek:
                                r[2 * N + i] = 1.0
                                r[3 * N + i] = 1.0
                        ex_r.append(r); ex_l.append(1.0); ex_u.append(np.inf)
                for sup in prior_supports[-2:]:
                    r = np.zeros(nv)
                    for idx in sup:
                        r[2 * N + idx] = 1.0
                        r[3 * N + idx] = 1.0
                    ex_r.append(r); ex_l.append(-np.inf); ex_u.append(float(max(1, len(sup) - 2)))

                if ex_r:
                    Au = np.vstack([A_band, np.vstack(ex_r)])
                    lbu = np.concatenate([lb_band, ex_l])
                    ubu = np.concatenate([ub_band, ex_u])
                else:
                    Au, lbu, ubu = A_band, lb_band, ub_band

                t0 = time.perf_counter()
                rem_win = max(0.35, win_deadline - t0)
                rem_budget = min(float(per_solve_sec), rem_win)
                if prof_name == "VRP-WideTent" and z >= 1.4 and len(sigma_ladder) > 1:
                    # Reserve half of this window's slice in case z=1.4 needs to descend to z=1.2/1.0
                    rem_budget = min(rem_budget, max(0.55, 0.55 * rem_win))
                sol = milp(
                    c=co,
                    integrality=integrality,
                    bounds=Bounds(lb_z, ub),
                    constraints=LinearConstraint(Au, lbu, ubu),
                    options={
                        "time_limit": rem_budget,
                        "mip_rel_gap": float(mip_gap),
                        "presolve": True,
                        "disp": False,
                    },
                )
                status_code = int(getattr(sol, "status", -1))
                status = _status_str(status_code)
                raw_gap = getattr(sol, "mip_gap", None)
                gap = float(raw_gap) if raw_gap is not None and math.isfinite(float(raw_gap)) else None
                has_x = sol.x is not None

                # Only retry relaxed floor if proven INFEASIBLE (never double-spend TIME_LIMIT)
                if (not has_x) and status == "INFEASIBLE" and lb_z[it] > MIN_MARGIN_USD + 1e-6 and time.perf_counter() < win_deadline:
                    lb_rel = lb_z.copy()
                    lb_rel[it] = MIN_MARGIN_USD
                    rem_b2 = max(0.35, min(float(per_solve_sec) * 0.4, win_deadline - time.perf_counter()))
                    sol = milp(
                        c=co,
                        integrality=integrality,
                        bounds=Bounds(lb_rel, ub),
                        constraints=LinearConstraint(Au, lbu, ubu),
                        options={
                            "time_limit": rem_b2,
                            "mip_rel_gap": float(mip_gap),
                            "presolve": True,
                            "disp": False,
                        },
                    )
                    status_code = int(getattr(sol, "status", -1))
                    status = _status_str(status_code)
                    raw_gap = getattr(sol, "mip_gap", None)
                    gap = float(raw_gap) if raw_gap is not None and math.isfinite(float(raw_gap)) else None
                    has_x = sol.x is not None

                if diagnostics is not None:
                    ms_ = diagnostics["milp_summary"]
                    ms_["runs"] += 1
                    if status == "OPTIMAL":
                        ms_["optimal"] += 1
                    elif status == "TIME_LIMIT":
                        ms_["time_limit"] += 1
                        ms_["hit_time_limit"] = True
                    elif status == "INFEASIBLE":
                        ms_["infeasible"] += 1
                    if gap is not None:
                        ms_["max_mip_gap"] = round(max(gap, ms_["max_mip_gap"] or 0.0), 5)
                    if has_x:
                        ms_["accepted"] += 1
                    diagnostics["milp_status"].append(
                        {
                            "window": win_label,
                            "sigma": z,
                            "objective": prof_name,
                            "status": status,
                            "mip_gap": round(gap, 5) if gap is not None else None,
                            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "accepted": bool(has_x),
                        }
                    )
                    if prof_name == "VRP-WideTent":
                        zb = diagnostics["band_feasibility"].setdefault(f"{z:g}", {"solves": 0, "feasible": 0})
                        zb["solves"] += 1
                        zb["feasible"] += 1 if has_x else 0

                if not has_x:
                    continue
                hit_z = True

                qp = np.round(sol.x[iqp]).astype(int)
                qm = np.round(sol.x[iqm]).astype(int)
                net = qp - qm
                active = [i for i in range(N) if net[i] != 0]
                legs = merge_legs([(pool[i], int(net[i])) for i in active])
                if len(legs) < 2:
                    continue
                prior_supports.append(active)
                if diagnostics is not None:
                    diagnostics["candidates_generated"] += 1
                sig = canonical_legs_signature(legs)
                if sig in seen_sigs:
                    _bump_reason(diagnostics, "rejected_by_reason", "duplicate")
                    continue
                seen_sigs.add(sig)
                n_e = len({c.expiration for c, _ in legs})
                dtes_u = "/".join(f"{int(round(d))}d" for d in sorted({c.dte for c, _ in legs}))
                proposals.append((f"MILP {n_e}-Exp ±{z:g}σ {prof_name} ({dtes_u})", "milp", legs))

            if hit_z:
                break

    # ---- Stage 2: canonical nonlinear re-pricing ----
    evaluated: Dict[Tuple[Tuple[str, int], ...], dict] = {}
    for name, family, legs in proposals:
        res = evaluate_candidate(
            name=name,
            family=family,
            legs=legs,
            spot=spot,
            curve=curve,
            hold_days=hold_days,
            spot_vol_beta=beta,
            max_capital=max_cap,
            rv_iv_ratio=rv_iv_ratio,
            robust_policy=robust_policy,
        )
        if diagnostics is not None:
            diagnostics["candidates_evaluated"] += 1
        if res is None:
            _bump_reason(diagnostics, "rejected_by_reason", "capital_or_undefined_risk")
            continue
        enrich_and_classify_candidate(res, min_band_sigma=min_band_sigma)
        evaluated[canonical_legs_signature(legs)] = res

    return rank_candidates(list(evaluated.values()), sort_mode=rank_mode)


# =============================================================================
# 4. 3-EXP IC + DUAL-CALENDAR, 3-EXP DUAL-BWB & DESK COMPETITORS
# =============================================================================

def _resolve_t1_t2_t3_triads(
    by_exp: Dict[str, List[OptionContract]],
    hold_days: Optional[float],
) -> List[Tuple[str, str, str]]:
    """Selects T1 (3-14d, preferring 8-14d) / T2 (18-25d) / T3 (30-45d) triads for 3-exp desk families."""
    exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)
    if len(exps) < 3:
        return []
    dte = {e: by_exp[e][0].dte for e in exps}
    auto_mode = hold_days is None or float(hold_days) <= 0.0
    min_f = 2.5 if auto_mode else max(1.5, float(hold_days))
    viable = [e for e in exps if dte[e] >= min_f] or exps
    front_pool = ([e for e in viable if 2.5 <= dte[e] <= 14.5] if auto_mode else viable) or viable

    triads: List[Tuple[str, str, str]] = []
    seen: set = set()
    for t1_tgt, t2_tgt, t3_tgt in ((10.5, 21.0, 36.0), (7.0, 18.0, 32.0), (14.0, 24.0, 42.0)):
        e1 = _closest_exp_by_dte(front_pool, dte, t1_tgt, min_dte=min_f)
        if e1 is None:
            continue
        e2 = _closest_exp_by_dte(viable, dte, t2_tgt, min_dte=dte[e1] + 3.0)
        if e2 is None:
            continue
        e3 = _closest_exp_by_dte(viable, dte, t3_tgt, min_dte=dte[e2] + 4.0)
        if e3 is None:
            continue
        key = (e1, e2, e3)
        if key not in seen:
            seen.add(key)
            triads.append(key)

    if not triads and len(viable) >= 3:
        triads.append((viable[0], viable[len(viable) // 2], viable[-1]))
    return triads


def generate_3exp_ic_dual_calendar(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float] = None,
) -> List[Tuple[str, str, List[Tuple[OptionContract, int]]]]:
    """
    Dedicated 3-Exp IC + Dual-Calendar generator (8 legs, T1/T2/T3):
      - T1 (8-14d, or 3-14d): Wide Iron Condor (+-1.2 sigma to +-1.6 sigma shorts + outer wings)
        harvesting front-week VRP.
      - T2 / T3 (18-25d / 30-45d): Long OTM Put Calendar (-T2 / +T3 near lower IC short strike)
        + Long OTM Call Calendar (-T2 / +T3 near upper IC short strike) as vol-convex tail & IV cushions.
    """
    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    triads = _resolve_t1_t2_t3_triads(by_exp, hold_days)

    for e1, e2, e3 in triads[:2]:
        o1, o2, o3 = _liquid_opts(by_exp[e1]), _liquid_opts(by_exp[e2]), _liquid_opts(by_exp[e3])
        if not o1 or not o2 or not o3:
            continue
        d1, d2, d3 = o1[0].dte, o2[0].dte, o3[0].dte
        info1 = curve.by_exp.get(e1)
        iv1 = info1.atm_iv if (info1 is not None and info1.atm_iv > 0.02) else 0.18
        sd1 = max(spot * iv1 * math.sqrt(max(d1, 1.0) / 365.0), spot * 0.01)

        for short_sd in (1.2, 1.4, 1.6):
            for wing_sd in (0.7, 1.1):
                for ic_qty in (1, 2):
                    p_short = _pick_strike(o1, "P", spot - short_sd * sd1)
                    p_long = _pick_strike(o1, "P", spot - (short_sd + wing_sd) * sd1)
                    c_short = _pick_strike(o1, "C", spot + short_sd * sd1)
                    c_long = _pick_strike(o1, "C", spot + (short_sd + wing_sd) * sd1)
                    if not (p_short and p_long and c_short and c_long):
                        continue
                    if not (p_long.strike < p_short.strike < c_short.strike < c_long.strike):
                        continue

                    kp_cal = p_short.strike
                    kc_cal = c_short.strike
                    p_cal_s = _pick_strike(o2, "P", kp_cal)
                    p_cal_l = _pick_strike(o3, "P", p_cal_s.strike if p_cal_s else kp_cal)
                    c_cal_s = _pick_strike(o2, "C", kc_cal)
                    c_cal_l = _pick_strike(o3, "C", c_cal_s.strike if c_cal_s else kc_cal)
                    if not (p_cal_s and p_cal_l and c_cal_s and c_cal_l):
                        continue

                    legs = merge_legs(
                        [
                            (p_long, ic_qty),
                            (p_short, -ic_qty),
                            (c_short, -ic_qty),
                            (c_long, ic_qty),
                            (p_cal_s, -1),
                            (p_cal_l, 1),
                            (c_cal_s, -1),
                            (c_cal_l, 1),
                        ]
                    )
                    if len(legs) == 8 and verify_cumulative_defined_risk(legs)[0]:
                        ratio_tag = f"{ic_qty}xIC+1xCal" if ic_qty > 1 else "IC+Dual-Cal"
                        lbl = f"3-Exp {ratio_tag} ±{short_sd:g}σ/{wing_sd:g}w ({int(round(d1))}/{int(round(d2))}/{int(round(d3))}d)"
                        proposals.append((lbl, "ic_dual_calendar", legs))

    return proposals


def generate_3exp_dual_bwb(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float] = None,
) -> List[Tuple[str, str, List[Tuple[OptionContract, int]]]]:
    """
    3-Exp Dual Broken-Wing Butterfly (T1/T2/T3):
      - Front T1 short bodies (-2 Put at -body_sd, -2 Call at +body_sd) harvesting front VRP
      - Mid T2 inner longs (+1 Put, +1 Call) + Back T3 outer protective wings (+1 Put, +1 Call)
        providing positive volga convexity and 100% cumulative defined risk at every expiry.
    """
    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    triads = _resolve_t1_t2_t3_triads(by_exp, hold_days)

    for e1, e2, e3 in triads[:2]:
        o1, o2, o3 = _liquid_opts(by_exp[e1]), _liquid_opts(by_exp[e2]), _liquid_opts(by_exp[e3])
        if not o1 or not o2 or not o3:
            continue
        d1, d2, d3 = o1[0].dte, o2[0].dte, o3[0].dte
        info1 = curve.by_exp.get(e1)
        iv1 = info1.atm_iv if (info1 is not None and info1.atm_iv > 0.02) else 0.18
        sd1 = max(spot * iv1 * math.sqrt(max(d1, 1.0) / 365.0), spot * 0.01)

        for body_sd in (1.0, 1.3):
            for inner_w, outer_w in ((0.45, 0.90), (0.60, 1.20)):
                p_mid = _pick_strike(o1, "P", spot - body_sd * sd1)
                p_in = _pick_strike(o2, "P", spot - max(0.15, body_sd - inner_w) * sd1)
                p_out = _pick_strike(o3, "P", spot - (body_sd + outer_w) * sd1)
                c_mid = _pick_strike(o1, "C", spot + body_sd * sd1)
                c_in = _pick_strike(o2, "C", spot + max(0.15, body_sd - inner_w) * sd1)
                c_out = _pick_strike(o3, "C", spot + (body_sd + outer_w) * sd1)
                if not (p_mid and p_in and p_out and c_mid and c_in and c_out):
                    continue
                if not (p_out.strike < p_mid.strike < p_in.strike < c_in.strike < c_mid.strike < c_out.strike):
                    continue
                legs = merge_legs(
                    [
                        (p_in, 1),
                        (p_mid, -2),
                        (p_out, 1),
                        (c_in, 1),
                        (c_mid, -2),
                        (c_out, 1),
                    ]
                )
                if len(legs) >= 6 and verify_cumulative_defined_risk(legs)[0]:
                    lbl = f"3-Exp Dual-BWB ±{body_sd:g}σ ({int(round(d1))}/{int(round(d2))}/{int(round(d3))}d)"
                    proposals.append((lbl, "dual_bwb_3exp", legs))

    return proposals


def generate_desk_competitors(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float] = None,
) -> List[Tuple[str, str, List[Tuple[OptionContract, int]]]]:
    """
    Classic defined-risk neutral desk structures competing head-to-head with VRP-MILP
    and 3-Exp IC + Dual-Calendar:
      - Double Diagonals (4 legs, T1/T2)
      - Flyagonal (5 legs, T1/T2: Call BWB + Put Diagonal)
      - Flydagonal (6-8 legs, T1/T2/T3: Dual BWB / Double Diagonal hybrid)
    """
    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)
    if len(exps) < 2:
        return proposals
    dte = {e: by_exp[e][0].dte for e in exps}
    auto_mode = hold_days is None or float(hold_days) <= 0.0
    min_f = 2.5 if auto_mode else max(1.5, float(hold_days))
    viable = [e for e in exps if dte[e] >= min_f] or exps
    front_pool = ([e for e in viable if 2.5 <= dte[e] <= 14.5] if auto_mode else viable) or viable

    # Build 2-exp pairs (T1 in 3-14d, T2 ~21-35d)
    pairs: List[Tuple[str, str]] = []
    seen_p: set = set()
    for t1_tgt, t2_tgt in ((10.0, 28.0), (7.0, 21.0), (14.0, 35.0)):
        e1 = _closest_exp_by_dte(front_pool, dte, t1_tgt, min_dte=min_f)
        if not e1:
            continue
        e2 = _closest_exp_by_dte(viable, dte, t2_tgt, min_dte=dte[e1] + 4.0)
        if e2 and (e1, e2) not in seen_p:
            seen_p.add((e1, e2))
            pairs.append((e1, e2))
    if not pairs and len(viable) >= 2:
        pairs.append((viable[0], viable[-1]))

    for e1, e2 in pairs[:2]:
        o1, o2 = _liquid_opts(by_exp[e1]), _liquid_opts(by_exp[e2])
        if not o1 or not o2:
            continue
        d1, d2 = o1[0].dte, o2[0].dte
        info1 = curve.by_exp.get(e1)
        iv1 = info1.atm_iv if (info1 is not None and info1.atm_iv > 0.02) else 0.18
        sd1 = max(spot * iv1 * math.sqrt(max(d1, 1.0) / 365.0), spot * 0.01)

        # 1. Double Diagonals
        for s_sd, l_sd in ((1.0, 1.4), (1.2, 1.6), (1.4, 1.9)):
            ps = _pick_strike(o1, "P", spot - s_sd * sd1)
            cs = _pick_strike(o1, "C", spot + s_sd * sd1)
            pl = _pick_strike(o2, "P", spot - l_sd * sd1)
            cl = _pick_strike(o2, "C", spot + l_sd * sd1)
            if ps and cs and pl and cl and pl.strike <= ps.strike < cs.strike <= cl.strike:
                legs = merge_legs([(ps, -1), (cs, -1), (pl, 1), (cl, 1)])
                if len(legs) == 4 and verify_cumulative_defined_risk(legs)[0]:
                    proposals.append(
                        (f"Double Diagonal ±{s_sd:g}σ ({int(round(d1))}/{int(round(d2))}d)", "double_diagonal", legs)
                    )

        # 2. Flyagonal (Call BWB on T1 + Put Diagonal -T1/+T2)
        for c_body, p_s_sd in ((0.9, 1.0), (1.2, 1.3)):
            c_in = _pick_strike(o1, "C", spot + max(0.2, c_body - 0.5) * sd1)
            c_mid = _pick_strike(o1, "C", spot + c_body * sd1)
            c_out = _pick_strike(o1, "C", spot + (c_body + 0.85) * sd1)
            p_s = _pick_strike(o1, "P", spot - p_s_sd * sd1)
            p_l = _pick_strike(o2, "P", spot - (p_s_sd + 0.5) * sd1)
            if c_in and c_mid and c_out and p_s and p_l and c_in.strike < c_mid.strike < c_out.strike and p_l.strike <= p_s.strike:
                legs = merge_legs([(c_in, 1), (c_mid, -2), (c_out, 1), (p_s, -1), (p_l, 1)])
                if len(legs) >= 5 and verify_cumulative_defined_risk(legs)[0]:
                    proposals.append(
                        (f"Flyagonal ±{c_body:g}σ ({int(round(d1))}/{int(round(d2))}d)", "flyagonal", legs)
                    )

    # 3. Flydagonal (6-8 legs across T1/T2/T3: T1 Put+Call Butterfly core + T2/T3 Diagonal tail wings)
    for e1, e2, e3 in _resolve_t1_t2_t3_triads(by_exp, hold_days)[:1]:
        o1, o2, o3 = _liquid_opts(by_exp[e1]), _liquid_opts(by_exp[e2]), _liquid_opts(by_exp[e3])
        if not o1 or not o2 or not o3:
            continue
        d1, d2, d3 = o1[0].dte, o2[0].dte, o3[0].dte
        info1 = curve.by_exp.get(e1)
        iv1 = info1.atm_iv if (info1 is not None and info1.atm_iv > 0.02) else 0.18
        sd1 = max(spot * iv1 * math.sqrt(max(d1, 1.0) / 365.0), spot * 0.01)

        for body_sd in (1.1, 1.4):
            c_in = _pick_strike(o1, "C", spot + 0.35 * sd1)
            c_mid = _pick_strike(o1, "C", spot + body_sd * sd1)
            c_out = _pick_strike(o2, "C", spot + (body_sd + 0.85) * sd1)
            p_in = _pick_strike(o1, "P", spot - 0.35 * sd1)
            p_mid = _pick_strike(o1, "P", spot - body_sd * sd1)
            p_out = _pick_strike(o3, "P", spot - (body_sd + 0.85) * sd1)
            if c_in and c_mid and c_out and p_in and p_mid and p_out:
                if p_out.strike < p_mid.strike < p_in.strike < c_in.strike < c_mid.strike < c_out.strike:
                    legs = merge_legs(
                        [(c_in, 1), (c_mid, -2), (c_out, 1), (p_in, 1), (p_mid, -2), (p_out, 1)]
                    )
                    if len(legs) >= 6 and verify_cumulative_defined_risk(legs)[0]:
                        proposals.append(
                            (
                                f"Flydagonal 3-Exp ±{body_sd:g}σ ({int(round(d1))}/{int(round(d2))}/{int(round(d3))}d)",
                                "flydagonal",
                                legs,
                            )
                        )

    return proposals


# =============================================================================
# 5. TOP-LEVEL DISCOVERY ENTRY POINT (HEAD-TO-HEAD MILP + DESK FAMILIES)
# =============================================================================

def run_discovery_scan(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: Optional[float],
    beta: float,
    max_cap: float = 0.0,
    rv_iv_ratio: float = 0.80,
    robust_policy: str = "iv_robust",
    rank_mode: str = "balanced",
    max_leg_qty: int = MAX_LEG_QTY_DEFAULT,
    min_band_sigma: float = 1.0,
    max_results: int = 36,
    qualified_only: bool = False,
    time_budget_sec: float = 16.0,
) -> Tuple[List[dict], dict]:
    """
    Runs the SPX VRP-MILP Wide-Tent engine head-to-head against the 3-Exp IC + Dual-Calendar,
    3-Exp Dual-BWB, Flyagonal, Flydagonal, and Double Diagonal desk families; returns `(ranked, stats)`.
    """
    diagnostics = new_search_diagnostics(expirations_loaded=len(by_exp))

    # 1. VRP-MILP Engine (allocating primary budget to HiGHS)
    milp_results = search_milp_structures(
        by_exp,
        spot,
        curve,
        hold_days,
        beta,
        max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        max_leg_qty=max_leg_qty,
        diagnostics=diagnostics,
        min_band_sigma=min_band_sigma,
        rank_mode=rank_mode,
        time_budget_sec=max(2.0, time_budget_sec - 1.5),
    )

    evaluated: Dict[Tuple[Tuple[str, int], ...], dict] = {
        canonical_legs_signature(r["legs"]): r for r in milp_results
    }
    diagnostics["families_tested"]["milp"] = len(milp_results)

    # 2. Head-to-head Desk Families: 3-Exp IC + Dual-Calendar, 3-Exp Dual-BWB, Flyagonal, Flydagonal, Double Diagonal
    desk_proposals = (
        generate_3exp_ic_dual_calendar(by_exp, spot, curve, hold_days=hold_days)
        + generate_3exp_dual_bwb(by_exp, spot, curve, hold_days=hold_days)
        + generate_desk_competitors(by_exp, spot, curve, hold_days=hold_days)
    )

    for name, family, legs in desk_proposals:
        sig = canonical_legs_signature(legs)
        if sig in evaluated:
            continue
        diagnostics["candidates_generated"] += 1
        diagnostics["families_tested"][family] = diagnostics["families_tested"].get(family, 0) + 1
        res = evaluate_candidate(
            name=name,
            family=family,
            legs=legs,
            spot=spot,
            curve=curve,
            hold_days=hold_days,
            spot_vol_beta=beta,
            max_capital=max_cap,
            rv_iv_ratio=rv_iv_ratio,
            robust_policy=robust_policy,
        )
        diagnostics["candidates_evaluated"] += 1
        if res is None:
            _bump_reason(diagnostics, "rejected_by_reason", "capital_or_undefined_risk")
            continue
        enrich_and_classify_candidate(res, min_band_sigma=min_band_sigma)
        evaluated[sig] = res

    results = list(evaluated.values())
    for r in results:
        for reason in r.get("rejection_reasons") or []:
            _bump_reason(diagnostics, "rejected_by_reason", reason)

    pool = list(results)
    if qualified_only:
        pool = [r for r in pool if r.get("eligibility") == "QUALIFIED"]
    else:
        visible = [r for r in pool if r.get("eligibility") != "REJECTED"]
        pool = visible if visible else pool[:6]
    mark_pareto_front(pool)
    ranked = rank_candidates(pool, sort_mode=rank_mode)[:max_results]

    diagnostics["eligibility_counts"] = {
        "qualified": sum(1 for r in ranked if r.get("eligibility") == "QUALIFIED"),
        "warn": sum(1 for r in ranked if r.get("eligibility") == "WARN"),
        "rejected": sum(1 for r in ranked if r.get("eligibility") == "REJECTED"),
        "pareto": sum(1 for r in ranked if r.get("pareto_optimal")),
    }
    return ranked, diagnostics
