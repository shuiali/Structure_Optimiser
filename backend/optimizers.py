"""
Band-First Dual-Surface MILP Discovery Engine.

Goal: discover defined-risk option structures whose connected profit zone around ATM is GREEN on
BOTH sides out to +-1 sigma (ideally +-2 sigma) of the front-expiry ATM implied move, at the
selected hold horizon AND at earlier horizons so the green band rolls with time.

Anti-Mirage Guarantee
---------------------
For fixed market inputs the P&L of any structure at scenario (S_k, horizon h, spot-vol beta) is
EXACTLY LINEAR in the signed leg quantities:

    PnL_k = sum_i  qp_i * M_buy[k, i]  +  qm_i * M_sell[k, i]

where `M_buy` / `M_sell` are single-leg P&L columns produced by the SAME pricing function the rest
of the app uses (`price_structure_grid`, with forward-variance reference pinned to the window's
front expiry).

Crucially, band rows are enforced under BOTH `beta = spot_vol_beta` (realistic skew-vol dynamics)
AND `beta = 0.0` (constant IV / flat vol). That makes it mathematically impossible for the MILP to
game linear spot-vol beta by loading up deep OTM puts to fabricate a fake profit band: every
discovered structure must be genuinely green across +-z sigma under BOTH surfaces AND across
rolling time horizons (t/2 and t).
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pricing import (
    ForwardCurve,
    OptionContract,
    evaluate_candidate,
    norm_pdf,
    price_structure_grid,
    resolve_reference_atm_iv_and_drift,
)

AUDIT_TIER = {"PASS": 0, "WARN": 1, "FAIL": 2}
ELIGIBILITY_TIER = {"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}
VALID_RANK_MODES = ("balanced", "buffer", "expectancy", "score")

DELTA_LIMIT_SHARES = 10.0  # |net delta| in shares of underlying (per 100-multiplier lots)
SIGMA_LADDER = (2.0, 1.5, 1.25, 1.0, 0.75, 0.5)
MAX_LEGS = 6
MIN_MARGIN_USD = 2.0

# Scenario universe in units of sd_h = spot * sigma_ref * sqrt(h / 365)
_U_BAND = np.round(np.linspace(-2.0, 2.0, 25), 6)
_U_TAIL = np.array([-6.0, -4.5, -3.5, -2.75, 2.75, 3.5, 4.5, 6.0])
U_ALL = np.unique(np.concatenate([_U_BAND, _U_TAIL]))
_U_IV = np.round(np.linspace(-1.0, 1.0, 7), 6)
_U_EV = np.linspace(-4.5, 4.5, 51)
IV_SHOCK = 0.03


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
    """Coverage + solver telemetry for the MILP engine."""
    return {
        "expirations_loaded": int(expirations_loaded),
        "windows": [],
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


def _merge_diagnostics(dst: dict, parts: List[dict]) -> None:
    for d in parts:
        dst["windows"].extend(d["windows"])
        dst["candidates_generated"] += d["candidates_generated"]
        dst["milp_status"].extend(d["milp_status"])
        for k, v in d["rejected_by_reason"].items():
            _bump_reason(dst, "rejected_by_reason", k, v)
        sm, ds = dst["milp_summary"], d["milp_summary"]
        for k in ("runs", "optimal", "time_limit", "infeasible", "accepted"):
            sm[k] += ds[k]
        sm["hit_time_limit"] = sm["hit_time_limit"] or ds["hit_time_limit"]
        sm["budget_exhausted"] = sm["budget_exhausted"] or ds["budget_exhausted"]
        if ds["max_mip_gap"] is not None:
            sm["max_mip_gap"] = max(sm["max_mip_gap"] or 0.0, ds["max_mip_gap"])
        for z, v in d["band_feasibility"].items():
            t = dst["band_feasibility"].setdefault(z, {"solves": 0, "feasible": 0})
            t["solves"] += v["solves"]
            t["feasible"] += v["feasible"]
    dst["windows"].sort(key=lambda w: w["window"])


# =============================================================================
# 1. CLASSIFICATION (constraint-first, honest anti-mirage reasons)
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
      QUALIFIED : ATM green, positive physical EV, green band >= `min_band_sigma` on BOTH sides
                  (and flat-IV beta=0 band >= 0.75 * min_band_sigma — never a spot-vol mirage),
                  delta neutral, modelled POP >= 55%, and Truth Audit != FAIL.
      WARN      : positive ATM & EV with valid risk, but misses a soft target (reasons listed).
      REJECTED  : red ATM core, negative EV, or hard audit FAIL.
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
    n_legs = len(r.get("legs") or [])
    cap_pen = 6.0 * max(0.0, math.log10(cap / 500.0))
    leg_pen = 1.0 * max(0, n_legs - 4)
    return (
        36.0 * eff_band
        + 14.0 * roll_min
        + 0.45 * pop
        + 2.2 * ev_roc
        - 0.8 * iv_det
        - cap_pen
        - leg_pen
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
        band = float(r.get("green_sigma_sym", 0.0))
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
# 2. EXPIRY WINDOWS & STRIKE POOLS
# =============================================================================

def _select_windows(exps: List[str], by_exp: Dict[str, List[OptionContract]], hold_days: float) -> List[List[str]]:
    """Diverse single, pair, and triple expiry windows spanning the whole loaded chain."""
    dte = {e: by_exp[e][0].dte for e in exps}
    viable = [e for e in exps if dte[e] >= max(1.0, hold_days)] or list(exps)
    viable = sorted(viable, key=lambda e: dte[e])
    windows: List[List[str]] = []
    seen: set = set()

    def add(w: List[str]) -> None:
        key = tuple(w)
        if key not in seen:
            seen.add(key)
            windows.append(list(w))

    # Front singles (iron condors / butterflies / broken-wing structures)
    for e in viable[:3]:
        add([e])

    # Diverse 2-expiration calendars/diagonals/double-diagonals across front, mid, and far back legs
    n = len(viable)
    for i in range(min(4, n)):
        f = viable[i]
        # Pick near back, mid back, and far back
        backs = [b for b in viable[i + 1 :] if dte[b] >= dte[f] + 2.0]
        if backs:
            picks = [backs[0]]
            if len(backs) >= 3:
                picks.append(backs[len(backs) // 2])
            if len(backs) >= 2:
                picks.append(backs[-1])
            for b in picks:
                add([f, b])

    # 3-expiration windows (triple calendars / flyagonals / term bridges)
    if n >= 3:
        add([viable[0], viable[n // 2], viable[-1]])
        if n >= 5:
            add([viable[0], viable[2], viable[-1]])
            add([viable[1], viable[(n + 1) // 2], viable[-1]])

    singles = [w for w in windows if len(w) == 1]
    multi = [w for w in windows if len(w) > 1]
    return (singles[:2] + multi[:10] + singles[2:] + multi[10:])[:16]


def _build_pool(
    by_exp: Dict[str, List[OptionContract]],
    window: List[str],
    spot: float,
    curve: ForwardCurve,
    per_side: int,
) -> List[OptionContract]:
    pool: List[OptionContract] = []
    # Tighter per-side cap on 3-exp windows so HiGHS stays fast & crisp
    eff_per_side = max(7, per_side - 3) if len(window) >= 3 else per_side
    for e in window:
        opts = by_exp[e]
        info = curve.by_exp.get(e)
        sig = info.atm_iv if (info is not None and info.atm_iv > 0) else 0.2
        T = max(opts[0].dte, 0.5) / 365.0
        half = float(min(0.35, max(0.06, 3.0 * sig * math.sqrt(T))))
        for right in ("C", "P"):
            side = sorted(
                (
                    c
                    for c in opts
                    if c.right == right
                    and c.bid > 0.0
                    and c.ask >= c.bid
                    and c.ask > 0.0
                    and c.oi >= 50
                    and not (c.ask - c.bid > 0.05 and (c.ask - c.bid) / max(c.mid, 0.05) > 0.22)
                    and abs(c.strike / spot - 1.0) <= half
                ),
                key=lambda c: c.strike,
            )
            if len(side) > eff_per_side:
                atm_i = min(range(len(side)), key=lambda i: abs(side[i].strike - spot))
                idx = set(
                    np.unique(np.round(np.linspace(0, len(side) - 1, eff_per_side)).astype(int)).tolist()
                )
                idx.add(atm_i)
                side = [side[i] for i in sorted(idx)]
            pool.extend(side)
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
    """Exact single-leg P&L columns (buy / sell) from the canonical pricer."""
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
# 3. THE DUAL-SURFACE BAND-FIRST MILP
# =============================================================================

def _status_str(code: int) -> str:
    return {0: "OPTIMAL", 1: "TIME_LIMIT", 2: "INFEASIBLE"}.get(code, "OTHER")


def search_milp_structures(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 0.90,
    robust_policy: str = "iv_robust",
    max_leg_qty: int = 3,
    diagnostics: Optional[dict] = None,
    min_band_sigma: float = 1.0,
    rank_mode: str = "balanced",
    time_budget_sec: float = 24.0,
    per_solve_sec: float = 1.6,
    mip_gap: float = 0.04,
    sigma_ladder: Sequence[float] = SIGMA_LADDER,
    per_side_strikes: int = 11,
) -> List[dict]:
    exps = list(by_exp.keys())
    if not exps:
        return []

    t_start = time.perf_counter()
    deadline = t_start + float(time_budget_sec)
    q_max = max(1, min(10, int(max_leg_qty)))
    use_iv_rows = robust_policy != "long_vol_convexity"
    enforce_dual_surface = abs(beta) > 1e-6
    windows = _select_windows(exps, by_exp, hold_days)

    def solve_window(win: List[str]) -> dict:
        """Self-contained (thread-safe) solve of one expiry window; returns local telemetry."""
        diag = new_search_diagnostics()
        proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
        out = {"diag": diag, "proposals": proposals}
        if time.perf_counter() > deadline:
            diag["milp_summary"]["budget_exhausted"] = True
            return out

        pool = _build_pool(by_exp, win, spot, curve, per_side_strikes)
        N = len(pool)
        if N < 4:
            return out

        front_exp = win[0]
        front_cs = [c for c in pool if c.expiration == front_exp]
        if not front_cs:
            return out
        front_c = min(front_cs, key=lambda c: abs(c.strike - spot))
        front_dte = front_c.dte
        eval_days = min(max(hold_days, 0.05), front_dte)
        info_f = curve.by_exp.get(front_exp)
        front_atm = (
            info_f.atm_iv
            if (info_f is not None and info_f.atm_iv > 1e-6)
            else float(np.mean([c.iv for c in front_cs]))
        )
        front_ref = (front_dte, front_atm)

        sigma_ref, rn_drift = resolve_reference_atm_iv_and_drift([(front_c, 1)], spot, curve, eval_days)
        sigma_phys = float(min(1.5, max(0.04, sigma_ref * max(0.25, rv_iv_ratio))))

        # Rolling time horizons: profit band must hold at BOTH t/2 and t
        horizons: List[float] = [eval_days]
        if eval_days >= 0.2:
            horizons.insert(0, eval_days * 0.5)
        sd_of = lambda h: spot * sigma_ref * math.sqrt(max(h, 0.05) / 365.0)  # noqa: E731

        def spots(u: np.ndarray, h: float) -> np.ndarray:
            return np.maximum(0.5, spot + u * sd_of(h))

        # ---- Precompute exact linear scenario columns (dual-surface: beta & beta=0) -------
        band_cache_beta: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        band_cache_b0: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        tail_rows_buy: List[np.ndarray] = []
        tail_rows_sell: List[np.ndarray] = []

        for h in horizons:
            S_h = spots(U_ALL, h)
            mb, ms = _unit_columns(pool, spot, curve, S_h, h, beta, front_ref)
            band_cache_beta[h] = (U_ALL, mb, ms)
            tail_rows_buy.append(mb)
            tail_rows_sell.append(ms)
            if enforce_dual_surface:
                mb0, ms0 = _unit_columns(pool, spot, curve, S_h, h, 0.0, front_ref)
                band_cache_b0[h] = (U_ALL, mb0, ms0)
                tail_rows_buy.append(mb0)
                tail_rows_sell.append(ms0)

        if front_dte > eval_days + 1e-6:
            S_x = spots(U_ALL, eval_days)
            mb, ms = _unit_columns(pool, spot, curve, S_x, front_dte, beta, front_ref)
            tail_rows_buy.append(mb)
            tail_rows_sell.append(ms)
            if enforce_dual_surface:
                mb0, ms0 = _unit_columns(pool, spot, curve, S_x, front_dte, 0.0, front_ref)
                tail_rows_buy.append(mb0)
                tail_rows_sell.append(ms0)

        tail_buy = np.vstack(tail_rows_buy)
        tail_sell = np.vstack(tail_rows_sell)

        # EV columns (physical measure, final horizon)
        S_ev = spots(_U_EV, eval_days)
        ev_mb, ev_ms = _unit_columns(pool, spot, curve, S_ev, eval_days, beta, front_ref)
        T_e = max(eval_days, 0.05) / 365.0
        zz = (np.log(S_ev / spot) - (rn_drift - 0.5 * sigma_phys**2) * T_e) / (
            sigma_phys * math.sqrt(T_e)
        )
        pw = norm_pdf(zz) / S_ev
        pw = pw / np.sum(pw)
        ev_buy = pw @ ev_mb
        ev_sell = pw @ ev_ms

        iv_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
        if use_iv_rows:
            S_iv = spots(_U_IV, eval_days)
            for sh in (+IV_SHOCK, -IV_SHOCK):
                mb, ms = _unit_columns(pool, spot, curve, S_iv, eval_days, beta, front_ref, iv_shift=sh)
                iv_blocks.append((mb, ms))
        K_iv = sum(b[0].shape[0] for b in iv_blocks)

        # ---- Variable layout -------------------------------------------------------------
        iqp, iqm = slice(0, N), slice(N, 2 * N)
        izb, izs = slice(2 * N, 3 * N), slice(3 * N, 4 * N)
        it, iL = 4 * N, 4 * N + 1
        iu = slice(4 * N + 2, 4 * N + 2 + K_iv)
        nv = 4 * N + 2 + K_iv

        integrality = np.zeros(nv)
        integrality[: 4 * N] = 1
        lb = np.zeros(nv)
        ub = np.full(nv, np.inf)
        ub[iqp] = q_max
        ub[iqm] = q_max
        ub[izb] = 1.0
        ub[izs] = 1.0
        lb[it] = MIN_MARGIN_USD
        ub[iL] = max_cap if max_cap > 0 else 2.5e4

        base_rows: List[np.ndarray] = []
        base_lb: List[float] = []
        base_ub: List[float] = []

        def add_row(row: np.ndarray, lo: float, hi: float) -> None:
            base_rows.append(row)
            base_lb.append(lo)
            base_ub.append(hi)

        # 1. Mutual exclusion & support indicators
        for i in range(N):
            r = np.zeros(nv); r[i] = 1.0; r[2 * N + i] = -float(q_max); add_row(r, -np.inf, 0.0)
            r = np.zeros(nv); r[i] = 1.0; r[2 * N + i] = -1.0; add_row(r, 0.0, np.inf)
            r = np.zeros(nv); r[N + i] = 1.0; r[3 * N + i] = -float(q_max); add_row(r, -np.inf, 0.0)
            r = np.zeros(nv); r[N + i] = 1.0; r[3 * N + i] = -1.0; add_row(r, 0.0, np.inf)
            r = np.zeros(nv); r[2 * N + i] = 1.0; r[3 * N + i] = 1.0; add_row(r, -np.inf, 1.0)

        # 2. Leg count bounds: 2..MAX_LEGS, at least 1 long & 1 short
        r = np.zeros(nv); r[izb] = 1.0; r[izs] = 1.0; add_row(r, 2.0, float(MAX_LEGS))
        r = np.zeros(nv); r[izb] = 1.0; add_row(r, 1.0, np.inf)
        r = np.zeros(nv); r[izs] = 1.0; add_row(r, 1.0, np.inf)

        # 3. Every expiry in this window must be active
        for e in win:
            r = np.zeros(nv)
            for i, c in enumerate(pool):
                if c.expiration == e:
                    r[2 * N + i] = 1.0
                    r[3 * N + i] = 1.0
            add_row(r, 1.0, np.inf)

        # 4. Per-expiry cumulative defined-risk coverage
        for e in win:
            rc = np.zeros(nv)
            rp = np.zeros(nv)
            for i, c in enumerate(pool):
                if c.expiration >= e:
                    tgt = rc if c.right == "C" else rp
                    tgt[i] = 1.0
                    tgt[N + i] = -1.0
            add_row(rc, 0.0, np.inf)
            add_row(rp, 0.0, np.inf)

        # 5. Delta neutrality (in shares) & bounded net debit when max_cap > 0
        rd = np.zeros(nv)
        for i, c in enumerate(pool):
            rd[i], rd[N + i] = c.delta * 100.0, -c.delta * 100.0
        add_row(rd, -DELTA_LIMIT_SHARES, DELTA_LIMIT_SHARES)

        if max_cap > 0:
            r_deb = np.zeros(nv)
            for i, c in enumerate(pool):
                r_deb[i] = c.mid * 100.0
                r_deb[N + i] = -c.mid * 100.0
            add_row(r_deb, -np.inf, max_cap)

        # 6. Tail / worst-loss rows across all horizons & front expiry (dual surface)
        for k in range(tail_buy.shape[0]):
            r = np.zeros(nv)
            r[iqp] = tail_buy[k]
            r[iqm] = tail_sell[k]
            r[iL] = 1.0
            add_row(r, 0.0, np.inf)

        # 7. Soft IV-shock shortfall rows (+3% & -3% IV across core band)
        if K_iv > 0:
            row0 = 0
            for mb, ms in iv_blocks:
                for k in range(mb.shape[0]):
                    r = np.zeros(nv)
                    r[iqp] = mb[k]
                    r[iqm] = ms[k]
                    r[4 * N + 2 + row0 + k] = 1.0
                    add_row(r, 0.0, np.inf)
                row0 += mb.shape[0]

        A_base = np.vstack(base_rows)
        lb_base = np.array(base_lb)
        ub_base = np.array(base_ub)

        win_label = "+".join(f"{by_exp[e][0].dte:.0f}d" for e in win)
        diag["windows"].append({"window": win_label, "pool": N, "eval_days": round(eval_days, 3)})

        # ---- Descending sigma ladder ------------------------------------------------------
        prior_supports: List[List[int]] = []
        feasible_levels = 0
        for z in sigma_ladder:
            if time.perf_counter() > deadline:
                diag["milp_summary"]["budget_exhausted"] = True
                break

            band_rows: List[np.ndarray] = []
            for h in horizons:
                caches = [band_cache_beta[h]]
                if enforce_dual_surface:
                    caches.append(band_cache_b0[h])
                for u_h, mb, ms in caches:
                    sel = np.where(np.abs(u_h) <= z + 1e-9)[0]
                    for k in sel:
                        r = np.zeros(nv)
                        r[iqp] = mb[k]
                        r[iqm] = ms[k]
                        r[it] = -1.0
                        band_rows.append(r)

            A_full = np.vstack([A_base, np.vstack(band_rows)])
            lb_full = np.concatenate([lb_base, np.zeros(len(band_rows))])
            ub_full = np.concatenate([ub_base, np.full(len(band_rows), np.inf)])

            def objective(kind: str) -> np.ndarray:
                c_obj = np.zeros(nv)
                c_obj[izb] = 1.0
                c_obj[izs] = 1.0
                c_obj[iu] = 0.6
                if kind == "floor":
                    c_obj[it] = -1.0
                    c_obj[iL] = 0.25
                elif kind == "ev":
                    c_obj[iqp] = -ev_buy
                    c_obj[iqm] = -ev_sell
                    c_obj[it] = -0.15
                    c_obj[iL] = 0.12
                else:  # blend
                    c_obj[iqp] = -0.55 * ev_buy
                    c_obj[iqm] = -0.55 * ev_sell
                    c_obj[it] = -0.50
                    c_obj[iL] = 0.20
                return c_obj

            z_feasible = False
            kinds = ("floor", "ev", "blend") if feasible_levels == 0 else ("floor", "ev")
            for kind in kinds:
                if time.perf_counter() > deadline:
                    break
                if kind != "floor" and not z_feasible:
                    break
                variants = [None]
                if kind == "ev" and prior_supports and feasible_levels == 0:
                    variants.append("diverse")
                for var in variants:
                    A_use, lb_use, ub_use = A_full, lb_full, ub_full
                    if var == "diverse":
                        extra = []
                        for sup in prior_supports[-2:]:
                            r = np.zeros(nv)
                            for i in sup:
                                r[2 * N + i] = 1.0
                                r[3 * N + i] = 1.0
                            extra.append(r)
                        A_use = np.vstack([A_full, np.vstack(extra)])
                        lb_use = np.concatenate([lb_full, np.full(len(extra), -np.inf)])
                        ub_use = np.concatenate(
                            [ub_full, [float(max(1, len(sup) - 1)) for sup in prior_supports[-2:]]]
                        )
                    t0 = time.perf_counter()
                    rem_budget = max(0.2, min(float(per_solve_sec), deadline - t0))
                    sol = milp(
                        c=objective(kind),
                        integrality=integrality,
                        bounds=Bounds(lb, ub),
                        constraints=LinearConstraint(A_use, lb_use, ub_use),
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
                    ms_ = diag["milp_summary"]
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
                    diag["milp_status"].append(
                        {
                            "window": win_label,
                            "sigma": z,
                            "objective": kind if var is None else f"{kind}-alt",
                            "status": status,
                            "mip_gap": round(gap, 5) if gap is not None else None,
                            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "accepted": bool(has_x),
                        }
                    )
                    if var is None and kind == "floor":
                        z_feasible = has_x
                        _zb = diag["band_feasibility"].setdefault(f"{z:g}", {"solves": 0, "feasible": 0})
                        _zb["solves"] += 1
                        _zb["feasible"] += 1 if has_x else 0
                    if not has_x:
                        continue

                    qp = np.round(sol.x[iqp]).astype(int)
                    qm = np.round(sol.x[iqm]).astype(int)
                    net = qp - qm
                    active = [i for i in range(N) if net[i] != 0]
                    legs = merge_legs([(pool[i], int(net[i])) for i in active])
                    if len(legs) < 2:
                        continue
                    prior_supports.append(active)
                    diag["candidates_generated"] += 1
                    n_e = len({c.expiration for c, _ in legs})
                    dtes_u = "/".join(f"{int(round(d))}d" for d in sorted({c.dte for c, _ in legs}))
                    proposals.append((f"MILP {n_e}-Exp ±{z:g}σ {kind} ({dtes_u})", "milp", legs))
            if z_feasible:
                feasible_levels += 1
                if feasible_levels >= 2:
                    break
        return out

    workers = max(1, min(len(windows), (os.cpu_count() or 2)))
    results: List[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(solve_window, windows):
            results.append(r)

    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    seen_sigs: set = set()
    if diagnostics is not None:
        _merge_diagnostics(diagnostics, [r["diag"] for r in results])
    for r in results:
        for name, family, legs in r["proposals"]:
            sig = canonical_legs_signature(legs)
            if sig in seen_sigs:
                _bump_reason(diagnostics, "rejected_by_reason", "duplicate")
                continue
            seen_sigs.add(sig)
            proposals.append((name, family, legs))

    # ---- Stage 2: canonical nonlinear re-pricing ------------------------------------------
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
# 4. TOP-LEVEL DISCOVERY ENTRY POINT
# =============================================================================

def run_discovery_scan(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float = 0.0,
    rv_iv_ratio: float = 0.90,
    robust_policy: str = "iv_robust",
    rank_mode: str = "balanced",
    max_leg_qty: int = 3,
    min_band_sigma: float = 1.0,
    max_results: int = 36,
    qualified_only: bool = False,
    time_budget_sec: float = 24.0,
) -> Tuple[List[dict], dict]:
    """Runs the dual-surface band-first MILP engine; returns `(ranked_candidates, coverage_stats)`."""
    diagnostics = new_search_diagnostics(expirations_loaded=len(by_exp))
    results = search_milp_structures(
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
        time_budget_sec=time_budget_sec,
    )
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
