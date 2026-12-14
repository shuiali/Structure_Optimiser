"""
Free-Form Multi-Expiration Dual-Surface MILP Discovery Engine.

Goal: discover creative, unrestricted multi-expiration defined-risk option structures (3 to 8 legs
across 2 to 4 expirations — ratio butterflies, broken-wing diagonals, split-strike calendars,
flyagonals, and exotic term hybrids, NOT just plain iron condors) whose connected profit zone
around ATM is genuinely GREEN on BOTH sides out to +-1 sigma .. +-2 sigma+.

Key Mathematical Principles
---------------------------
1. **Unrestricted Multi-Expiration Search**:
   Every MILP solve operates over a multi-expiration pool (2-exp and 3-exp tenors spanning front,
   mid, and back expirations) with dense call + put strikes across +-2.5 sigma, 3 to 8 legs, free
   integer ratios up to `max_leg_qty`, and NO artificial theta/gamma/wvega walls.
2. **Genuine Two-Sided Dual-Surface Band (Zero Mirages)**:
   For fixed market inputs, single-leg P&L columns from `price_structure_grid` make structure P&L
   EXACTLY linear in leg quantities. Two-sided band constraints enforce `PnL >= margin` on BOTH
   downside AND upside around ATM under BOTH realistic `spot_vol_beta` AND flat-IV `beta = 0.0`,
   while EV uses the neutral `beta = 0.0` surface so the solver can never game spot-vol beta.
3. **Soft Rolling-Time & IV-Shock Objectives**:
   Half-hold (`t/2`) rolling greenness and `+-3%` IV-shock resilience are rewarded softly in the
   objective rather than imposed as rigid infeasibility walls, preserving creative multi-exp
   structures while strongly promoting rolling-time green bands.
4. **Thread-Safe Sequential HiGHS Execution**:
   Avoids running `scipy.optimize.milp` inside a `ThreadPoolExecutor` (which triggers CPython's
   non-thread-safe `warnings.catch_warnings` corruption).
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
    norm_pdf,
    price_structure_grid,
    resolve_reference_atm_iv_and_drift,
)

AUDIT_TIER = {"PASS": 0, "WARN": 1, "FAIL": 2}
ELIGIBILITY_TIER = {"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}
VALID_RANK_MODES = ("balanced", "buffer", "expectancy", "score")

DELTA_LIMIT_SHARES = 10.0  # |net delta| in underlying shares
SIGMA_LADDER = (2.0, 1.5, 1.25, 1.0, 0.75)
MAX_LEGS = 6
MAX_TOTAL_CONTRACTS = 10
MIN_MARGIN_USD = 2.0

# Dense symmetric two-sided scenario universe in units of sd_eval = spot * sigma_ref * sqrt(eval_days / 365)
_U_BAND = np.round(np.linspace(-2.0, 2.0, 25), 6)
_U_TAIL = np.array([-5.0, -3.5, -2.75, 2.75, 3.5, 5.0])
U_ALL = np.unique(np.concatenate([_U_BAND, _U_TAIL]))
_U_HALF = np.round(np.linspace(-1.25, 1.25, 9), 6)
IV_SHOCK = 0.03

_CALL_DELTAS = (0.65, 0.55, 0.45, 0.35, 0.25, 0.16, 0.10)
_PUT_DELTAS = (-0.65, -0.55, -0.45, -0.35, -0.25, -0.16, -0.10)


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
      QUALIFIED : ATM green, positive physical EV, two-sided green band >= `min_band_sigma`
                  (and flat-IV beta=0 band >= 0.75 * min_band_sigma — never a spot-vol mirage),
                  delta neutral, modelled POP >= 55%, and Truth Audit PASS.
      WARN      : valid defined-risk positive-ATM structure missing a soft criterion.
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
    multi_exp_bonus = 4.0 if int(r.get("num_exps", 1)) >= 3 else (2.0 if int(r.get("num_exps", 1)) >= 2 else 0.0)
    cap_pen = 5.0 * max(0.0, math.log10(cap / 500.0))
    return (
        38.0 * eff_band
        + 14.0 * roll_min
        + 0.45 * pop
        + 2.4 * ev_roc
        + multi_exp_bonus
        - 0.8 * iv_det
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
# 2. MULTI-EXPIRATION WINDOWS & STRIKE POOLS
# =============================================================================

def _select_windows(exps: List[str], by_exp: Dict[str, List[OptionContract]], hold_days: float) -> List[List[str]]:
    """
    Constructs rich 2-expiration and 3-expiration windows spanning front, mid, and back tenors
    so the MILP discovers creative multi-expiration hybrids instead of trivial 1-exp iron condors.
    """
    dte = {e: by_exp[e][0].dte for e in exps}
    viable = [e for e in exps if dte[e] >= max(1.5, hold_days)] or list(exps)
    viable = sorted(viable, key=lambda e: dte[e])
    n = len(viable)

    windows: List[List[str]] = []
    seen: set = set()

    def add(w: List[str]) -> None:
        ordered = sorted(list(dict.fromkeys(w)), key=lambda e: (dte[e], e))
        key = tuple(ordered)
        if ordered and key not in seen:
            seen.add(key)
            windows.append(ordered)

    if n >= 4:
        add([viable[0], viable[1], viable[min(3, n - 1)]])            # Front 3-exp cluster
        add([viable[0], viable[n // 2], viable[-1]])                   # Full-span 3-exp
        add([viable[0], viable[2], viable[min(5, n - 1)]])             # Near-Mid 3-exp
        add([viable[1], viable[n // 2], viable[-1]])                   # Swing 3-exp
        add([viable[0], viable[min(2, n - 1)]])                        # Fast 2-exp
        add([viable[0], viable[min(4, n - 1)]])                        # Mid 2-exp
        add([viable[1], viable[min(4, n - 1)]])                        # Swing 2-exp
    elif n == 3:
        add([viable[0], viable[1], viable[2]])
        add([viable[0], viable[1]])
        add([viable[0], viable[2]])
    elif n == 2:
        add([viable[0], viable[1]])
    else:
        add(viable)

    return windows


def _build_pool(
    by_exp: Dict[str, List[OptionContract]],
    window: List[str],
) -> List[OptionContract]:
    """Dense call + put strike pool around ATM across every expiration in the window."""
    pool: List[OptionContract] = []
    seen: set = set()
    for e in window:
        opts = [
            c
            for c in by_exp[e]
            if c.bid > 0.0
            and c.ask >= c.bid
            and c.oi >= 50
            and not (c.ask - c.bid > 0.05 and (c.ask - c.bid) / max(c.mid, 0.05) > 0.22)
        ]
        for right, tds in (("C", _CALL_DELTAS), ("P", _PUT_DELTAS)):
            side = [c for c in opts if c.right == right]
            if not side:
                continue
            for td in tds:
                best = min(side, key=lambda c: abs(c.delta - td))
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
# 3. FREE-FORM MULTI-EXPIRATION TWO-SIDED MILP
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
    max_total_contracts: int = MAX_TOTAL_CONTRACTS,
    diagnostics: Optional[dict] = None,
    min_band_sigma: float = 1.0,
    rank_mode: str = "balanced",
    time_budget_sec: float = 18.0,
    per_solve_sec: float = 0.85,
    mip_gap: float = 0.04,
    sigma_ladder: Sequence[float] = SIGMA_LADDER,
) -> List[dict]:
    exps = list(by_exp.keys())
    if not exps:
        return []

    t_start = time.perf_counter()
    deadline = t_start + float(time_budget_sec)
    q_max = max(1, min(10, int(max_leg_qty)))
    enforce_dual_surface = abs(beta) > 1e-6
    windows = _select_windows(exps, by_exp, hold_days)

    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    seen_sigs: set = set()

    for win in windows:
        if time.perf_counter() > deadline:
            if diagnostics is not None:
                diagnostics["milp_summary"]["budget_exhausted"] = True
            break

        pool = _build_pool(by_exp, win)
        N = len(pool)
        if N < 6:
            continue

        front_exp = win[0]
        front_cs = [c for c in pool if c.expiration == front_exp]
        if not front_cs:
            continue
        front_c = min(front_cs, key=lambda c: abs(c.strike - spot))
        front_dte = front_c.dte
        eval_days = min(max(hold_days, 0.25), front_dte)
        info_f = curve.by_exp.get(front_exp)
        front_atm = (
            info_f.atm_iv
            if (info_f is not None and info_f.atm_iv > 1e-6)
            else float(np.mean([c.iv for c in front_cs]))
        )
        front_ref = (front_dte, front_atm)

        sigma_ref, rn_drift = resolve_reference_atm_iv_and_drift([(front_c, 1)], spot, curve, eval_days)
        sigma_phys = float(min(1.5, max(0.04, sigma_ref * max(0.25, rv_iv_ratio))))
        T_eval = max(eval_days, 0.05) / 365.0
        sd_eval = spot * sigma_ref * math.sqrt(T_eval)

        S_all = np.maximum(0.5, spot + U_ALL * sd_eval)
        K = len(S_all)

        h_half = max(eval_days * 0.5, 0.05)
        sd_half = spot * sigma_ref * math.sqrt(h_half / 365.0)
        S_half = np.maximum(0.5, spot + _U_HALF * sd_half)
        Kh = len(S_half)

        # Exact single-leg columns for realistic beta & flat-IV beta=0
        Mb_r, Ms_r = _unit_columns(pool, spot, curve, S_all, eval_days, beta, front_ref)
        if enforce_dual_surface:
            Mb_0, Ms_0 = _unit_columns(pool, spot, curve, S_all, eval_days, 0.0, front_ref)
        else:
            Mb_0, Ms_0 = Mb_r, Ms_r
        Mb_h, Ms_h = _unit_columns(pool, spot, curve, S_half, h_half, beta, front_ref)

        # Arbitrage-free beta=0 EV so solver NEVER games spot-vol beta
        zz = (np.log(S_all / spot) - (rn_drift - 0.5 * sigma_phys**2) * T_eval) / (
            sigma_phys * math.sqrt(T_eval)
        )
        pw = norm_pdf(zz) / S_all
        pw = pw / np.sum(pw)
        ev_b = pw @ Mb_0
        ev_s = pw @ Ms_0

        S_iv = np.array([max(0.5, spot - sd_eval), spot, spot + sd_eval], dtype=float)
        Mb_up, Ms_up = _unit_columns(pool, spot, curve, S_iv, eval_days, 0.0, front_ref, iv_shift=+IV_SHOCK)
        Mb_dn, Ms_dn = _unit_columns(pool, spot, curve, S_iv, eval_days, 0.0, front_ref, iv_shift=-IV_SHOCK)

        # Variables: qp(N), qm(N), zb(N), zs(N), t(1), L(1), u_h(Kh), u_iv(6)
        nv = 4 * N + 2 + Kh + 6
        iqp, iqm = slice(0, N), slice(N, 2 * N)
        izb, izs = slice(2 * N, 3 * N), slice(3 * N, 4 * N)
        it, iL = 4 * N, 4 * N + 1
        iuh = slice(4 * N + 2, 4 * N + 2 + Kh)
        iuiv = slice(4 * N + 2 + Kh, nv)

        integrality = np.zeros(nv)
        integrality[: 4 * N] = 1
        lb = np.zeros(nv)
        ub = np.full(nv, np.inf)
        ub[iqp] = float(q_max)
        ub[iqm] = float(q_max)
        ub[izb] = 1.0
        ub[izs] = 1.0
        lb[it] = MIN_MARGIN_USD
        ub[iL] = max_cap if max_cap > 0 else 8000.0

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

        # 2. Practical executability: 3..MAX_LEGS legs (<=6), total contracts <= max_total_contracts (<=10)
        r = np.zeros(nv); r[izb] = 1.0; r[izs] = 1.0; add_row(r, 3.0, float(MAX_LEGS))
        r = np.zeros(nv); r[izb] = 1.0; add_row(r, 1.0, np.inf)
        r = np.zeros(nv); r[izs] = 1.0; add_row(r, 1.0, np.inf)
        r_tot = np.zeros(nv); r_tot[iqp] = 1.0; r_tot[iqm] = 1.0
        add_row(r_tot, 2.0, float(max(4, int(max_total_contracts))))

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

        # 4. Per-expiry cumulative defined risk + cap excess net longs at <= 2/side (clean realistic wings)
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

        # 5. Neutral delta envelope (+-10 shares) & optional max_cap debit bound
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

        # 6. Worst-loss tail epigraph across BOTH surfaces
        for k in range(K):
            r1 = np.zeros(nv); r1[iqp] = Mb_r[k]; r1[iqm] = Ms_r[k]; r1[iL] = 1.0; add_row(r1, 0.0, np.inf)
            if enforce_dual_surface:
                r2 = np.zeros(nv); r2[iqp] = Mb_0[k]; r2[iqm] = Ms_0[k]; r2[iL] = 1.0; add_row(r2, 0.0, np.inf)

        # 7. Soft rolling half-hold shortfall rows (rewards green at t/2 without killing multi-exp combos)
        for k in range(Kh):
            r = np.zeros(nv); r[iqp] = Mb_h[k]; r[iqm] = Ms_h[k]; r[4 * N + 2 + k] = 1.0; add_row(r, 0.0, np.inf)

        # 8. Soft +-3% IV-shock shortfall rows around ATM and +-1 sigma
        for idx_s, (Mbv, Msv) in enumerate(((Mb_up, Ms_up), (Mb_dn, Ms_dn))):
            for j in range(3):
                r = np.zeros(nv)
                r[iqp] = Mbv[j]
                r[iqm] = Msv[j]
                r[4 * N + 2 + Kh + idx_s * 3 + j] = 1.0
                add_row(r, 0.0, np.inf)

        A_base = np.vstack(base_rows)
        lb_base = np.array(base_lb)
        ub_base = np.array(base_ub)

        win_label = "+".join(f"{by_exp[e][0].dte:.0f}d" for e in win)
        if diagnostics is not None:
            diagnostics["windows"].append({"window": win_label, "pool": N, "eval_days": round(eval_days, 3)})

        # ---- Descend two-sided sigma ladder until widest feasible +-z sigma band is found ----
        prior_supports: List[List[int]] = []
        iv_weight_mult = 0.25 if robust_policy == "long_vol_convexity" else 1.0

        for z in sigma_ladder:
            if time.perf_counter() > deadline:
                if diagnostics is not None:
                    diagnostics["milp_summary"]["budget_exhausted"] = True
                break

            sel = np.where(np.abs(U_ALL) <= z + 1e-9)[0]
            brows: List[np.ndarray] = []
            for k in sel:
                r1 = np.zeros(nv); r1[iqp] = Mb_r[k]; r1[iqm] = Ms_r[k]; r1[it] = -1.0; brows.append(r1)
                if enforce_dual_surface:
                    r2 = np.zeros(nv); r2[iqp] = Mb_0[k]; r2[iqm] = Ms_0[k]; r2[it] = -1.0; brows.append(r2)

            A_band = np.vstack([A_base, np.vstack(brows)])
            lb_band = np.concatenate([lb_base, np.zeros(len(brows))])
            ub_band = np.concatenate([ub_base, np.full(len(brows), np.inf)])

            profiles = [
                ("Wide-Tent", 0.45, 1.0, 0.9, 0.5 * iv_weight_mult, 0.15, False),
                ("High-EV", 1.60, 0.2, 0.6, 0.5 * iv_weight_mult, 0.12, False),
                ("3Exp-Hybrid", 0.85, 0.6, 1.2, 1.0 * iv_weight_mult, 0.15, len(win) >= 3),
            ]
            hit_z = False
            for prof_name, w_ev, w_t, w_h, w_iv, w_L, force_3e in profiles:
                if time.perf_counter() > deadline:
                    break
                if prof_name != "Wide-Tent" and not hit_z:
                    break

                co = np.zeros(nv)
                co[iqp] = -w_ev * ev_b
                co[iqm] = -w_ev * ev_s
                co[it] = -w_t
                co[iL] = w_L
                co[iuh] = w_h / Kh
                co[iuiv] = w_iv
                co[izb] = 0.8
                co[izs] = 0.8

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
                else:
                    # Standard profiles cap at 5 legs (6 max reserved for 3-Exp hybrids)
                    r_leg5 = np.zeros(nv); r_leg5[izb] = 1.0; r_leg5[izs] = 1.0
                    ex_r.append(r_leg5); ex_l.append(3.0); ex_u.append(5.0)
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
                rem_budget = max(0.25, min(float(per_solve_sec), deadline - t0))
                sol = milp(
                    c=co,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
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
                    if prof_name == "Wide-Tent":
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
    time_budget_sec: float = 18.0,
) -> Tuple[List[dict], dict]:
    """Runs the free-form multi-expiration dual-surface MILP engine; returns `(ranked, stats)`."""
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
