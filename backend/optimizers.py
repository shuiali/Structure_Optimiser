"""
Arbitrage-Free Multi-Expiration Discovery Engines (Phase 3 Two-Stage Architecture):
  Stage 1 — Fast Combinatorial & MILP Generators:
    1. Custom 3-Leg Term-Spread Optimizer (with Weighted-Vega balanced ratios & canonical dedup)
    2. 3-Expiration Flat-Tent & Zero-Vega Split-Diagonal Optimizer
    3. Flyagonal, Double Diagonal & Non-Overlapping 6-to-8 Leg Flydagonal Optimizer
    4. Dedicated Zero-Vega / Positive-Vomma Convexity Generator
    5. Multi-Window MILP Combinatorial Engine (cumulative per-expiration defined-risk,
       configurable quantity bounds, |delta| <= 5.0, central-3 ATM >= 0 constraints, solver diagnostics)
    6. Local Perturbation / Beam Search around top Stage-2 seeds
  Stage 2 — Canonical Nonlinear Repricing, Constraint-First Ranking & 4-Objective Pareto Front
"""

from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pricing import (
    ForwardCurve,
    OptionContract,
    black76_price_vec,
    evaluate_candidate,
    forward_variance_conserved_iv,
    norm_pdf,
    resolve_reference_atm_iv_and_drift,
    verify_cumulative_defined_risk,
)

AUDIT_TIER = {"PASS": 0, "WARN": 1, "FAIL": 2}
ELIGIBILITY_TIER = {"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}

NEUTRAL_DELTA_LIMITS: Dict[str, float] = {
    "milp": 5.0,
    "flyagonal": 5.0,
    "zero_vega_convexity": 5.0,
    "custom_3leg": 8.0,
    "triple_exp": 8.0,
}

VALID_RANK_MODES = (
    "balanced",
    "robust_buffer",
    "expectancy",
    "iv_robust",
    "long_vol_convexity",
    "score",
)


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


def new_search_diagnostics(expirations_loaded: int = 0) -> dict:
    """Initializes full discovery coverage, MILP solver, and rejection telemetry."""
    return {
        "expirations_loaded": int(expirations_loaded),
        "candidates_generated": 0,
        "candidates_evaluated": 0,
        "pruned_counts": {
            "duplicate": 0,
            "naked_risk": 0,
            "delta_pre_filter": 0,
            "theta_pre_filter": 0,
            "wvega_pre_filter": 0,
            "capital_pre_filter": 0,
        },
        "rejected_by_reason": {
            "red_atm_core": 0,
            "delta_exceeded": 0,
            "narrow_sym_buffer": 0,
            "negative_ev": 0,
            "vol_fragile": 0,
            "zv_vomma_threshold": 0,
            "milp_gap_exceeded": 0,
            "audit_fail": 0,
            "capital_exceeded": 0,
            "naked_risk": 0,
            "duplicate": 0,
        },
        "milp_status": [],
        "milp_summary": {
            "runs": 0,
            "optimal": 0,
            "time_limit": 0,
            "infeasible": 0,
            "accepted": 0,
            "rejected_gap": 0,
            "max_mip_gap": None,
            "hit_time_limit": False,
        },
        "perturbation_stats": {
            "seeds": 0,
            "seeds_visited": 0,
            "evaluated": 0,
            "accepted": 0,
            "per_seed_evaluated": {},
        },
        "eligibility_counts": {
            "qualified": 0,
            "warn": 0,
            "rejected": 0,
            "pareto": 0,
        },
    }


def _bump_reason(diagnostics: Optional[dict], bucket: str, reason: str, count: int = 1) -> None:
    if diagnostics is None:
        return
    tbl = diagnostics.setdefault(bucket, {})
    tbl[reason] = int(tbl.get(reason, 0)) + count


def enrich_and_classify_candidate(
    cand: dict,
    delta_limit: float = 8.0,
    min_sym_buffer_pct: float = 2.0,
) -> dict:
    """
    Attaches Phase 3 derived metrics (iv_deterioration, convexity_score, scenarios_passing_atm,
    ev_roc) and constraint-first eligibility (QUALIFIED | WARN | REJECTED + explicit reasons).
    """
    cap = max(float(cand.get("capital", 0.0)), 50.0)
    net_delta = float(cand.get("net_delta", 0.0))
    pnl_atm = float(cand.get("pnl_atm", 0.0))
    sym_buf = float(cand.get("symmetric_atm_buffer_pct", 0.0))
    rob_buf = float(cand.get("robust_atm_buffer_pct", 0.0))
    phys_ev = float(cand.get("physical_ev", cand.get("ev", 0.0)))
    net_volga = float(cand.get("net_volga", 0.0))
    net_vanna = float(cand.get("net_vanna", 0.0))
    net_wvega = float(cand.get("net_wvega", 0.0))
    scenarios = cand.get("scenarios") or []
    audit = cand.get("audit") or {"overall": "FAIL", "gates": []}
    audit_overall = audit.get("overall", "FAIL")

    vol_ids = {"iv_up_3", "iv_dn_3", "twist_front_up", "twist_front_dn", "skew_steepen", "skew_flatten"}
    vol_scens = [s for s in scenarios if s.get("id") in vol_ids]
    if vol_scens:
        min_delta_base = min(float(s.get("delta_from_baseline", 0.0)) for s in vol_scens)
        iv_det_pct = max(0.0, (-min_delta_base / cap) * 100.0)
    else:
        iv_det_pct = (float(cand.get("iv_shock_span", 0.0)) / cap) * 100.0

    scen_pass_count = sum(1 for s in scenarios if s.get("passes_atm")) if scenarios else 0
    iv_up_scen = next((s for s in scenarios if s.get("id") == "iv_up_3"), None)
    iv_up_bonus = (float(iv_up_scen.get("atm_pnl", 0.0)) / cap * 20.0) if iv_up_scen else 0.0

    convexity_score = (
        (net_volga * 25.0 if net_volga > 0 else net_volga * 40.0)
        + rob_buf * 4.0
        + sym_buf * 2.0
        + iv_up_bonus
        - (abs(net_wvega) / cap) * 55.0
        - (abs(net_vanna) / cap) * 28.0
    )

    reasons: List[str] = []
    if pnl_atm <= 0.0:
        reasons.append("red_atm_core")
    if abs(net_delta) > delta_limit + 1e-6:
        reasons.append("delta_exceeded")
    if sym_buf + 1e-9 < min_sym_buffer_pct:
        reasons.append("narrow_sym_buffer")
    if phys_ev <= 0.0:
        reasons.append("negative_ev")

    gate_map = {
        "defined_risk": "naked_risk",
        "parity_integrity": "parity_fail",
        "atm_core_buffer": "atm_core_fail",
        "expectancy_gate": "negative_ev",
        "vol_robustness": "vol_fragile",
        "dividend_guard": "dividend_trap",
        "liquidity_quality": "liquidity_fail",
    }
    for g in audit.get("gates") or []:
        if g.get("status") == "FAIL":
            mapped = gate_map.get(g.get("id", ""), "audit_fail")
            if mapped not in reasons and not (mapped == "atm_core_fail" and "red_atm_core" in reasons):
                reasons.append(mapped)

    if "red_atm_core" in reasons or "delta_exceeded" in reasons or "negative_ev" in reasons or audit_overall == "FAIL":
        eligibility = "REJECTED"
    elif audit_overall == "PASS" and "narrow_sym_buffer" not in reasons and phys_ev > 0.0:
        eligibility = "QUALIFIED"
    else:
        eligibility = "WARN"

    cand["delta_limit"] = float(delta_limit)
    cand["iv_deterioration"] = round(iv_det_pct, 2)
    cand["scenarios_passing_atm"] = int(scen_pass_count)
    cand["ev_roc"] = round((phys_ev / cap) * 100.0, 2)
    cand["convexity_score"] = round(convexity_score, 2)
    cand["rejection_reasons"] = reasons
    cand["eligibility"] = eligibility
    cand.setdefault("pareto_optimal", False)
    return cand


def _stage2_evaluate_and_filter(
    proposals: Sequence[Tuple[str, str, List[Tuple[OptionContract, int]]]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float,
    robust_policy: str,
    delta_limit: float,
    min_sym_buffer_pct: float = 2.0,
    diagnostics: Optional[dict] = None,
) -> List[dict]:
    """
    Stage 2 canonical nonlinear evaluation + hard neutrality & positive-ATM filters + deduplication.
    Never returns PnL(S0) <= 0 or |net_delta| > delta_limit candidates.
    Prefers symmetric_atm_buffer_pct >= min_sym_buffer_pct when available, falling back to
    narrower positive-ATM candidates (explicitly tagged `narrow_sym_buffer`) on short-DTE chains.
    """
    by_sig: Dict[Tuple[Tuple[str, int], ...], dict] = {}
    for name, family, raw_legs in proposals:
        legs = merge_legs(raw_legs)
        if not legs:
            continue
        sig = canonical_legs_signature(legs)
        if not sig:
            continue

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
            diagnostics["candidates_evaluated"] = int(diagnostics.get("candidates_evaluated", 0)) + 1

        if res is None:
            is_def, _ = verify_cumulative_defined_risk(legs)
            _bump_reason(diagnostics, "rejected_by_reason", "capital_exceeded" if is_def else "naked_risk")
            continue

        enrich_and_classify_candidate(res, delta_limit=delta_limit, min_sym_buffer_pct=min_sym_buffer_pct)

        if res["pnl_atm"] <= 0.0:
            _bump_reason(diagnostics, "rejected_by_reason", "red_atm_core")
            continue
        if abs(res["net_delta"]) > delta_limit + 1e-6:
            _bump_reason(diagnostics, "rejected_by_reason", "delta_exceeded")
            continue
        if res["symmetric_atm_buffer_pct"] <= 0.0:
            _bump_reason(diagnostics, "rejected_by_reason", "narrow_sym_buffer")
            continue

        # Record non-discarding audit/buffer warnings in diagnostics breakdown
        for reason in res["rejection_reasons"]:
            if reason in ("narrow_sym_buffer", "negative_ev", "vol_fragile"):
                _bump_reason(diagnostics, "rejected_by_reason", reason)
        if (res.get("audit") or {}).get("overall") == "FAIL":
            _bump_reason(diagnostics, "rejected_by_reason", "audit_fail")

        prev = by_sig.get(sig)
        if prev is not None:
            _bump_reason(diagnostics, "rejected_by_reason", "duplicate")
            prev_tier = ELIGIBILITY_TIER.get(prev.get("eligibility", "REJECTED"), 2)
            cur_tier = ELIGIBILITY_TIER.get(res.get("eligibility", "REJECTED"), 2)
            if (cur_tier, -float(res.get("score", 0.0))) < (prev_tier, -float(prev.get("score", 0.0))):
                by_sig[sig] = res
        else:
            by_sig[sig] = res

    return list(by_sig.values())


def mark_pareto_front(candidates: List[dict]) -> List[dict]:
    """
    Marks non-dominated candidates across 4 maximization objectives:
      1. robust_atm_buffer_pct
      2. physical_ev / max(capital, 50)
      3. -iv_deterioration
      4. expected_shortfall_5pct / max(capital, 50)
    Evaluated within the best non-empty eligibility tier so REJECTED trades never crowd out QUALIFIED ones.
    """
    if not candidates:
        return candidates

    for c in candidates:
        c["pareto_optimal"] = False

    qualified = [c for c in candidates if c.get("eligibility") == "QUALIFIED"]
    if qualified:
        pool = qualified
    else:
        non_rejected = [c for c in candidates if c.get("eligibility") in ("QUALIFIED", "WARN")]
        pool = non_rejected if non_rejected else candidates

    objs: List[Tuple[float, float, float, float]] = []
    for c in pool:
        cap = max(float(c.get("capital", 0.0)), 50.0)
        rob = float(c.get("robust_atm_buffer_pct", 0.0))
        ev_ratio = float(c.get("physical_ev", c.get("ev", 0.0))) / cap
        neg_iv_det = -float(c.get("iv_deterioration", 0.0))
        es_ratio = float(c.get("expected_shortfall_5pct", -cap)) / cap
        objs.append((rob, ev_ratio, neg_iv_det, es_ratio))

    eps = 1e-6
    for i, oi in enumerate(objs):
        dominated = False
        for j, oj in enumerate(objs):
            if i == j:
                continue
            no_worse = (
                oj[0] >= oi[0] - eps
                and oj[1] >= oi[1] - eps
                and oj[2] >= oi[2] - eps
                and oj[3] >= oi[3] - eps
            )
            strictly_better = (
                oj[0] > oi[0] + eps
                or oj[1] > oi[1] + eps
                or oj[2] > oi[2] + eps
                or oj[3] > oi[3] + eps
            )
            if no_worse and strictly_better:
                dominated = True
                break
        pool[i]["pareto_optimal"] = not dominated

    return candidates


def rank_candidates(results: Sequence[dict], sort_mode: str = "score") -> List[dict]:
    """
    Constraint-first ranking:
      - When candidates carry `eligibility`, sorts QUALIFIED > WARN > REJECTED.
      - Otherwise (backwards compatibility), sorts audit PASS > WARN > FAIL.
      - Within each tier, sorts by the selected objective (`balanced`, `robust_buffer`,
        `expectancy`, `iv_robust`, `long_vol_convexity`, or `score`).
    """
    mode = sort_mode if sort_mode in VALID_RANK_MODES else "score"

    def _tier(r: dict) -> int:
        if "eligibility" in r:
            return ELIGIBILITY_TIER.get(str(r.get("eligibility")), 2)
        return AUDIT_TIER.get((r.get("audit") or {}).get("overall", "FAIL"), 2)

    def _balanced_composite(r: dict) -> float:
        cap = max(float(r.get("capital", 0.0)), 50.0)
        rob = float(r.get("robust_atm_buffer_pct", 0.0))
        sym = float(r.get("symmetric_atm_buffer_pct", 0.0))
        ev_roc = (float(r.get("physical_ev", r.get("ev", 0.0))) / cap) * 100.0
        iv_det = float(r.get("iv_deterioration", 0.0))
        pareto_b = 12.0 if r.get("pareto_optimal") else 0.0
        return pareto_b + rob * 4.5 + sym * 2.5 + float(np.clip(ev_roc, -15.0, 25.0)) * 3.0 - iv_det * 1.2 + float(r.get("score", 0.0)) * 0.15

    def _key(r: dict) -> tuple:
        tier = _tier(r)
        cap = max(float(r.get("capital", 0.0)), 50.0)
        ev_cap = float(r.get("physical_ev", r.get("ev", 0.0))) / cap
        rob = float(r.get("robust_atm_buffer_pct", 0.0))
        sym = float(r.get("symmetric_atm_buffer_pct", 0.0))
        sc = float(r.get("score", 0.0))

        if mode == "robust_buffer":
            return (tier, -rob, -sym, -sc)
        if mode == "expectancy":
            return (tier, -ev_cap, -float(r.get("physical_ev", r.get("ev", 0.0))), -rob, -sc)
        if mode == "iv_robust":
            return (
                tier,
                float(r.get("iv_deterioration", 0.0)),
                -int(r.get("scenarios_passing_atm", 0)),
                -rob,
                -sc,
            )
        if mode == "long_vol_convexity":
            vg = float(r.get("net_volga", 0.0))
            return (
                tier,
                0 if vg > 0.0 else 1,
                -float(r.get("convexity_score", 0.0)),
                -vg,
                -rob,
                -sc,
            )
        if mode == "balanced":
            return (
                tier,
                0 if r.get("pareto_optimal") else 1,
                -_balanced_composite(r),
                -sc,
            )
        return (tier, -sc)

    return sorted(results, key=_key)


def group_by_exp(contracts: Sequence[OptionContract]) -> Dict[str, List[OptionContract]]:
    out: Dict[str, List[OptionContract]] = {}
    for c in contracts:
        out.setdefault(c.expiration, []).append(c)
    return dict(sorted(out.items(), key=lambda kv: (kv[1][0].dte, kv[0])))


def nearest_by_delta(
    opts: Sequence[OptionContract], right: str, target_delta: float
) -> Optional[OptionContract]:
    sub = [o for o in opts if o.right == right]
    if not sub:
        return None
    return min(sub, key=lambda o: abs(o.delta - target_delta))


def nearest_by_strike(
    opts: Sequence[OptionContract],
    right: str,
    target_strike: float,
    exclude_strikes: Optional[set] = None,
) -> Optional[OptionContract]:
    sub = [
        o
        for o in opts
        if o.right == right and (not exclude_strikes or round(o.strike, 4) not in exclude_strikes)
    ]
    if not sub:
        return None
    return min(sub, key=lambda o: abs(o.strike - target_strike))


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


# =============================================================================
# 1. CUSTOM 3-LEG TERM-SPREAD OPTIMIZER (STAGE 1 SCREEN + DEDUP + STAGE 2)
# =============================================================================

def search_custom_3leg(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    balance_wvega: bool = True,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    rank_mode: str = "balanced",
) -> List[dict]:
    """
    Sweeps 3-Leg Term-Spreads (-Short Front / +Wing Front / +Long Back, Calls & Puts)
    across the full Min DTE -> Max DTE surface, with Stage-1 canonical deduplication
    and strict neutrality (|net_delta| <= 8.0, PnL(S0) > 0, zero duplicates).
    """
    exps = list(by_exp.keys())
    if len(exps) < 2:
        return []

    if len(exps) <= 8:
        front_indices = list(range(len(exps) - 1))
    else:
        front_indices = sorted(list(set(int(round(i * (len(exps) - 2) / 6)) for i in range(7))))

    delta_limit = NEUTRAL_DELTA_LIMITS["custom_3leg"]
    seen_stage1: set = set()
    stage1_seeds: List[Tuple[Tuple[float, float, float], str, List[Tuple[OptionContract, int]]]] = []

    for f_idx in front_indices:
        f_exp = exps[f_idx]
        f_opts = by_exp[f_exp]
        f_dte = f_opts[0].dte
        back_pool = [e for e in exps[f_idx + 1 :] if by_exp[e][0].dte >= f_dte + 2.0]
        if not back_pool:
            continue

        step = max(1, len(back_pool) // 5)
        sampled_backs = back_pool[::step]
        if back_pool[-1] not in sampled_backs:
            sampled_backs = list(sampled_backs) + [back_pool[-1]]

        for b_exp in sampled_backs:
            b_opts = by_exp[b_exp]
            b_dte = b_opts[0].dte
            for right, s_deltas, w_deltas, b_deltas in [
                ("C", [0.48, 0.36, 0.26], [0.24, 0.14, 0.08], [0.32, 0.22, 0.14]),
                ("P", [-0.48, -0.36, -0.26], [-0.24, -0.14, -0.08], [-0.32, -0.22, -0.14]),
            ]:
                for sd in s_deltas:
                    short_leg = nearest_by_delta(f_opts, right, sd)
                    if not short_leg:
                        continue
                    for wd in w_deltas:
                        wing_leg = nearest_by_delta(f_opts, right, wd)
                        if not wing_leg or wing_leg.strike == short_leg.strike:
                            continue
                        if right == "C" and wing_leg.strike <= short_leg.strike:
                            continue
                        if right == "P" and wing_leg.strike >= short_leg.strike:
                            continue
                        for bd in b_deltas:
                            back_leg = nearest_by_delta(b_opts, right, bd)
                            if not back_leg:
                                continue

                            ratios = [(1, 1), (2, 1)] if balance_wvega else [(1, 1)]
                            for front_mult, back_mult in ratios:
                                legs = merge_legs([
                                    (short_leg, -front_mult),
                                    (wing_leg, front_mult),
                                    (back_leg, back_mult),
                                ])
                                if diagnostics is not None:
                                    diagnostics["candidates_generated"] = int(diagnostics.get("candidates_generated", 0)) + 1
                                sig = canonical_legs_signature(legs)
                                if sig in seen_stage1:
                                    _bump_reason(diagnostics, "pruned_counts", "duplicate")
                                    continue
                                seen_stage1.add(sig)

                                net_delta = abs(sum(c.delta * q for c, q in legs) * 100.0)
                                if net_delta > delta_limit:
                                    _bump_reason(diagnostics, "pruned_counts", "delta_pre_filter")
                                    continue

                                net_theta = sum(c.theta * q for c, q in legs) * 100.0
                                is_long_vol_mode = (
                                    robust_policy == "long_vol_convexity"
                                    or rank_mode == "long_vol_convexity"
                                )
                                theta_floor = -65.0 if is_long_vol_mode else -10.0
                                if net_theta < theta_floor:
                                    _bump_reason(diagnostics, "pruned_counts", "theta_pre_filter")
                                    continue

                                net_wv = abs(sum(c.weighted_vega * q for c, q in legs) * 100.0)
                                if balance_wvega and front_mult == 2 and net_wv > 85.0:
                                    _bump_reason(diagnostics, "pruned_counts", "wvega_pre_filter")
                                    continue

                                is_def, _ = verify_cumulative_defined_risk(legs)
                                if not is_def:
                                    _bump_reason(diagnostics, "pruned_counts", "naked_risk")
                                    continue

                                prefix = (
                                    f"3-Leg WV-Balanced {right}"
                                    if front_mult == 2
                                    else f"3-Leg {right} Term-Spread"
                                )
                                tag = f"{prefix} ({int(round(f_dte))}d/{int(round(b_dte))}d)"
                                width_pct = abs(wing_leg.strike - short_leg.strike) / max(spot, 1.0) * 100.0
                                net_volga = sum(c.volga * q for c, q in legs) * 100.0
                                if is_long_vol_mode:
                                    score_key = (
                                        -net_volga * 15.0 + net_wv * 0.5 + abs(net_delta) * 2.5 - min(width_pct, 5.0) * 6.0,
                                        -net_theta * 0.1,
                                        float(f_dte),
                                    )
                                else:
                                    score_key = (
                                        net_wv + abs(net_delta) * 2.5 - min(width_pct, 5.0) * 8.0,
                                        -net_theta,
                                        float(f_dte),
                                    )
                                stage1_seeds.append((score_key, tag, legs))

    stage1_seeds.sort(key=lambda x: x[0])
    proposals = [(tag, "custom_3leg", legs) for _, tag, legs in stage1_seeds[:45]]
    evaluated = _stage2_evaluate_and_filter(
        proposals,
        spot=spot,
        curve=curve,
        hold_days=hold_days,
        beta=beta,
        max_cap=max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        delta_limit=delta_limit,
        min_sym_buffer_pct=min_sym_buffer_pct,
        diagnostics=diagnostics,
    )
    return rank_candidates(evaluated, sort_mode=rank_mode)[:10]


# =============================================================================
# 2. 3-EXPIRATION FLAT-TENT & ZERO-VEGA SPLIT-DIAGONAL OPTIMIZER
# =============================================================================

def search_triple_expiration(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    rank_mode: str = "balanced",
) -> List[dict]:
    """
    Genuine 3-Expiration Structures (Front T1 + Mid T2 + Far T3):
      - Variant A: Vega-Hedged 3-Exp Flat-Wing
      - Variant B: 3-Exp Vega-Balanced Iron-Core Tent
      - Variant C: 3-Exp Split-Diagonal
      - Variant D: 3-Exp Tiered Flyagonal
      - Variant E: 3-Exp Wide ZV-Vomma Split-Diagonal (symmetric buffer focus)
    """
    exps = list(by_exp.keys())
    if len(exps) < 3:
        return []

    n = len(exps)
    t1_indices = sorted(list(set([0, min(1, n - 3), min(2, n - 3), max(0, (n - 3) // 2)])))
    delta_limit = NEUTRAL_DELTA_LIMITS["triple_exp"]
    seen_stage1: set = set()
    stage1_seeds: List[Tuple[Tuple[float, float], str, List[Tuple[OptionContract, int]]]] = []

    def _push(tag: str, raw_legs: List[Tuple[OptionContract, int]]) -> None:
        legs = merge_legs(raw_legs)
        if diagnostics is not None:
            diagnostics["candidates_generated"] = int(diagnostics.get("candidates_generated", 0)) + 1
        sig = canonical_legs_signature(legs)
        if not sig or sig in seen_stage1:
            _bump_reason(diagnostics, "pruned_counts", "duplicate")
            return
        seen_stage1.add(sig)
        nd = abs(sum(c.delta * q for c, q in legs) * 100.0)
        if nd > delta_limit:
            _bump_reason(diagnostics, "pruned_counts", "delta_pre_filter")
            return
        is_def, _ = verify_cumulative_defined_risk(legs)
        if not is_def:
            _bump_reason(diagnostics, "pruned_counts", "naked_risk")
            return
        nwv = abs(sum(c.weighted_vega * q for c, q in legs) * 100.0)
        nvg = sum(c.volga * q for c, q in legs) * 100.0
        stage1_seeds.append(((nwv + nd * 2.0 - max(0.0, nvg) * 5.0, float(len(legs))), tag, legs))

    for i in t1_indices:
        e1 = exps[i]
        o1 = by_exp[e1]
        d1 = o1[0].dte
        mids = [j for j in range(i + 1, n - 1) if by_exp[exps[j]][0].dte >= d1 + 2.0]
        if not mids:
            continue
        mid_picks = sorted(list(set([mids[0], mids[len(mids) // 2], mids[-1]])))
        for j in mid_picks[:2]:
            e2 = exps[j]
            o2 = by_exp[e2]
            d2 = o2[0].dte
            fars = [k for k in range(j + 1, n) if by_exp[exps[k]][0].dte >= d2 + 3.0]
            if not fars:
                continue
            far_picks = sorted(list(set([fars[0], fars[len(fars) // 2], fars[-1]])))
            for k in far_picks[:2]:
                e3 = exps[k]
                o3 = by_exp[e3]
                d3 = o3[0].dte
                d_lbl = f"{int(round(d1))}d/{int(round(d2))}d/{int(round(d3))}d"

                # Variant A: Vega-Balanced 3-Exp Flat-Wing
                for c_sd, p_sd, front_q in [(0.50, -0.30, 2), (0.45, -0.28, 2), (0.48, -0.30, 1)]:
                    c1_s = nearest_by_delta(o1, "C", c_sd)
                    c1_l = nearest_by_delta(o1, "C", max(0.12, c_sd - 0.24))
                    p1_s = nearest_by_delta(o1, "P", p_sd)
                    p2_l = nearest_by_delta(o2, "P", p_sd - 0.04)
                    c3_l = nearest_by_delta(o3, "C", 0.22 if front_q == 1 else 0.28)
                    if all([c1_s, c1_l, p1_s, p2_l, c3_l]) and c1_l.strike > c1_s.strike:
                        v_tag = "WV-Hedged" if front_q == 2 else "Flat-Wing"
                        _push(
                            f"3-Exp {v_tag} ({d_lbl})",
                            [(c1_s, -front_q), (c1_l, front_q), (p1_s, -1), (p2_l, 1), (c3_l, 1)],
                        )

                # Variant B: 3-Exp Vega-Controlled Iron-Core Tent
                c1_ic_s = nearest_by_delta(o1, "C", 0.42)
                c1_ic_l = nearest_by_delta(o1, "C", 0.18)
                p1_ic_s = nearest_by_delta(o1, "P", -0.42)
                p1_ic_l = nearest_by_delta(o1, "P", -0.16)
                p2_ic_l = nearest_by_delta(o2, "P", -0.24)
                c3_ic_l = nearest_by_delta(o3, "C", 0.20)
                if (
                    all([c1_ic_s, c1_ic_l, p1_ic_s, p1_ic_l, p2_ic_l, c3_ic_l])
                    and c1_ic_l.strike > c1_ic_s.strike
                    and p1_ic_l.strike < p1_ic_s.strike
                ):
                    _push(
                        f"3-Exp Vega-Balanced Tent ({d_lbl})",
                        [(c1_ic_s, -1), (c1_ic_l, 1), (p1_ic_s, -1), (p1_ic_l, 1), (p2_ic_l, 1), (c3_ic_l, 1)],
                    )

                # Variant C: 3-Exp Split-Diagonal
                c1_atm = nearest_by_delta(o1, "C", 0.46)
                p1_atm = nearest_by_delta(o1, "P", -0.46)
                p2_wing = nearest_by_delta(o2, "P", -0.32)
                c3_tail = nearest_by_delta(o3, "C", 0.24)
                if all([c1_atm, p1_atm, p2_wing, c3_tail]):
                    _push(
                        f"3-Exp Split-Diagonal ({d_lbl})",
                        [(c1_atm, -1), (p1_atm, -1), (p2_wing, 1), (c3_tail, 1)],
                    )

                # Variant D: 3-Exp Asymmetric Tiered Flyagonal
                c1_low = nearest_by_delta(o1, "C", 0.52)
                c1_mid = nearest_by_delta(o1, "C", 0.34)
                c1_hi = nearest_by_delta(o1, "C", 0.15)
                p2_s = nearest_by_delta(o2, "P", -0.26)
                p3_l = nearest_by_delta(o3, "P", -0.28)
                if all([c1_low, c1_mid, c1_hi, p2_s, p3_l]) and c1_low.strike < c1_mid.strike < c1_hi.strike:
                    _push(
                        f"3-Exp Tiered Flyagonal ({d_lbl})",
                        [(c1_low, 1), (c1_mid, -2), (c1_hi, 1), (p2_s, -1), (p3_l, 1)],
                    )

                # Variant E: 3-Exp Wide ZV Split-Diagonal (Front wide IC + T2 Put Wing + T3 Call Wing)
                for sd, wd, bd in [(0.16, 0.06, 0.10), (0.12, 0.05, 0.08)]:
                    c1_s = nearest_by_delta(o1, "C", sd)
                    c1_w = nearest_by_delta(o1, "C", wd)
                    p1_s = nearest_by_delta(o1, "P", -sd)
                    p1_w = nearest_by_delta(o1, "P", -wd)
                    p2_b = nearest_by_delta(o2, "P", -bd)
                    c3_b = nearest_by_delta(o3, "C", bd)
                    if (
                        all([c1_s, c1_w, p1_s, p1_w, p2_b, c3_b])
                        and c1_w.strike > c1_s.strike
                        and p1_w.strike < p1_s.strike
                    ):
                        _push(
                            f"3-Exp ZV-Split-Diag ({d_lbl})",
                            [(c1_s, -1), (c1_w, 1), (p1_s, -1), (p1_w, 1), (p2_b, 1), (c3_b, 1)],
                        )

    stage1_seeds.sort(key=lambda x: x[0])
    proposals = [(tag, "triple_exp", legs) for _, tag, legs in stage1_seeds[:45]]
    evaluated = _stage2_evaluate_and_filter(
        proposals,
        spot=spot,
        curve=curve,
        hold_days=hold_days,
        beta=beta,
        max_cap=max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        delta_limit=delta_limit,
        min_sym_buffer_pct=min_sym_buffer_pct,
        diagnostics=diagnostics,
    )
    return rank_candidates(evaluated, sort_mode=rank_mode)[:10]


# =============================================================================
# 3. FLYAGONAL, DOUBLE DIAGONAL & TRUE 6-8 LEG FLYDAGONAL OPTIMIZER
# =============================================================================

def _classify_fly_structure(legs: Sequence[Tuple[OptionContract, int]], d1: float, d2: float) -> str:
    """
    Accurately labels merged leg topologies so a strike-cancelled 4-leg Double Diagonal
    is NEVER mislabeled as a Flydagonal.
    """
    d_lbl = f"{int(round(d1))}d/{int(round(d2))}d"
    n_legs = len(legs)
    exps = sorted(list({c.expiration for c, _ in legs}))
    if n_legs == 4 and len(exps) == 2:
        front_e, back_e = exps[0], exps[1]
        f_legs = [(c, q) for c, q in legs if c.expiration == front_e]
        b_legs = [(c, q) for c, q in legs if c.expiration == back_e]
        if (
            len(f_legs) == 2
            and len(b_legs) == 2
            and all(q < 0 for _, q in f_legs)
            and all(q > 0 for _, q in b_legs)
            and {c.right for c, _ in f_legs} == {"C", "P"}
            and {c.right for c, _ in b_legs} == {"C", "P"}
        ):
            return f"Double Diagonal ({d_lbl})"
    if n_legs >= 6:
        return f"Flydagonal {n_legs}-Leg ({d_lbl})"
    return f"Flyagonal ({d_lbl})"


def search_flyagonal_flydagonal(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    rank_mode: str = "balanced",
) -> List[dict]:
    """
    Builds Flyagonals, True 6-to-8 Leg Non-Overlapping Flydagonals, and Double Diagonals
    with strict neutrality (|net_delta| <= 5.0) and positive-ATM filtering.
    """
    exps = list(by_exp.keys())
    if len(exps) < 2:
        return []

    delta_limit = NEUTRAL_DELTA_LIMITS["flyagonal"]
    seen_stage1: set = set()
    stage1_seeds: List[Tuple[Tuple[float, float], str, List[Tuple[OptionContract, int]]]] = []

    def _push(tag: str, raw_legs: List[Tuple[OptionContract, int]]) -> None:
        legs = merge_legs(raw_legs)
        if diagnostics is not None:
            diagnostics["candidates_generated"] = int(diagnostics.get("candidates_generated", 0)) + 1
        sig = canonical_legs_signature(legs)
        if not sig or sig in seen_stage1:
            _bump_reason(diagnostics, "pruned_counts", "duplicate")
            return
        seen_stage1.add(sig)
        nd = abs(sum(c.delta * q for c, q in legs) * 100.0)
        if nd > delta_limit:
            _bump_reason(diagnostics, "pruned_counts", "delta_pre_filter")
            return
        is_def, _ = verify_cumulative_defined_risk(legs)
        if not is_def:
            _bump_reason(diagnostics, "pruned_counts", "naked_risk")
            return
        nwv = abs(sum(c.weighted_vega * q for c, q in legs) * 100.0)
        is_fly8 = "Flydagonal" in tag
        stage1_seeds.append(((0 if is_fly8 else 1, nwv + nd * 3.0), tag, legs))

    for i, e1 in enumerate(exps[:-1]):
        o1 = by_exp[e1]
        d1 = o1[0].dte
        if d1 < 1.5:
            continue
        back_candidates = [e for e in exps[i + 1 :] if d1 + 2.0 <= by_exp[e][0].dte <= d1 + 28.0]
        if not back_candidates:
            back_candidates = [exps[i + 1]]

        step = max(1, len(back_candidates) // 3)
        for e2 in back_candidates[::step][:3]:
            o2 = by_exp[e2]
            d2 = o2[0].dte
            d_lbl = f"{int(round(d1))}d/{int(round(d2))}d"

            # 1. Classic Call-BWB + Put-Diagonal Flyagonal (5 legs)
            for p_short_d, c_mid_d in [(-0.28, 0.35), (-0.22, 0.30), (-0.34, 0.40)]:
                c_low = nearest_by_delta(o1, "C", c_mid_d + 0.16)
                c_mid = nearest_by_delta(o1, "C", c_mid_d)
                c_hi = nearest_by_delta(o1, "C", max(0.08, c_mid_d - 0.22))
                p_short = nearest_by_delta(o1, "P", p_short_d)
                p_long = nearest_by_delta(o2, "P", p_short_d - 0.03)
                if (
                    all([c_low, c_mid, c_hi, p_short, p_long])
                    and c_low.strike < c_mid.strike < c_hi.strike
                ):
                    legs = merge_legs([(c_low, 1), (c_mid, -2), (c_hi, 1), (p_short, -1), (p_long, 1)])
                    lbl = _classify_fly_structure(legs, d1, d2)
                    _push(lbl, legs)

            # 2. True Non-Overlapping 8-Leg Flydagonal
            c_atm = nearest_by_delta(o1, "C", 0.50)
            p_atm = nearest_by_strike(o1, "P", c_atm.strike) if c_atm else None
            if c_atm and p_atm:
                c_wing = nearest_by_delta([o for o in o1 if o.strike > c_atm.strike], "C", 0.32)
                p_wing = nearest_by_delta([o for o in o1 if o.strike < p_atm.strike], "P", -0.32)
                if c_wing and p_wing:
                    c_diag_s = nearest_by_delta([o for o in o1 if o.strike > c_wing.strike], "C", 0.18)
                    p_diag_s = nearest_by_delta([o for o in o1 if o.strike < p_wing.strike], "P", -0.18)
                    c_diag_l = nearest_by_strike(o2, "C", c_diag_s.strike) if c_diag_s else None
                    p_diag_l = nearest_by_strike(o2, "P", p_diag_s.strike) if p_diag_s else None
                    if all([c_diag_s, p_diag_s, c_diag_l, p_diag_l]):
                        legs_8 = merge_legs([
                            (c_atm, -1),
                            (p_atm, -1),
                            (c_wing, 1),
                            (p_wing, 1),
                            (c_diag_s, -1),
                            (c_diag_l, 1),
                            (p_diag_s, -1),
                            (p_diag_l, 1),
                        ])
                        lbl = _classify_fly_structure(legs_8, d1, d2)
                        _push(lbl, legs_8)

            # 3. Clean 4-Leg Double Diagonals (standard + wide neutral)
            for sd_c, ld_c, sd_p, ld_p in [
                (0.36, 0.30, -0.36, -0.30),
                (0.24, 0.18, -0.24, -0.18),
                (0.16, 0.10, -0.16, -0.10),
            ]:
                c_dd_s = nearest_by_delta(o1, "C", sd_c)
                p_dd_s = nearest_by_delta(o1, "P", sd_p)
                c_dd_l = nearest_by_delta(o2, "C", ld_c)
                p_dd_l = nearest_by_delta(o2, "P", ld_p)
                if all([c_dd_s, p_dd_s, c_dd_l, p_dd_l]):
                    legs_dd = merge_legs([(c_dd_s, -1), (p_dd_s, -1), (c_dd_l, 1), (p_dd_l, 1)])
                    lbl = _classify_fly_structure(legs_dd, d1, d2)
                    _push(lbl, legs_dd)

    stage1_seeds.sort(key=lambda x: x[0])
    proposals = [(tag, "flyagonal", legs) for _, tag, legs in stage1_seeds[:45]]
    evaluated = _stage2_evaluate_and_filter(
        proposals,
        spot=spot,
        curve=curve,
        hold_days=hold_days,
        beta=beta,
        max_cap=max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        delta_limit=delta_limit,
        min_sym_buffer_pct=min_sym_buffer_pct,
        diagnostics=diagnostics,
    )
    return rank_candidates(evaluated, sort_mode=rank_mode)[:10]


# =============================================================================
# 4. ZERO-VEGA / POSITIVE-VOMMA DOUBLE DIAGONAL & 3-EXP SPLIT-DIAGONAL GENERATOR
# =============================================================================

def search_zero_vega_convexity(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    rank_mode: str = "balanced",
    max_wvega_pct_cap: float = 12.0,
    min_volga: float = 0.0,
) -> List[dict]:
    """
    Dedicated generator targeting:
      - Near-zero net weighted vega (|net_wvega| approx 0)
      - Positive portfolio Volga / Vomma (net_volga > 0)
      - Controlled Vanna and strict neutrality (|net_delta| <= 5.0)
      - Wide two-sided symmetric ATM profit buffers across Double Diagonals,
        IC+Back-Wing Convexity structures, and 3-Exp Split-Diagonals.
    """
    exps = list(by_exp.keys())
    if len(exps) < 2:
        return []

    delta_limit = NEUTRAL_DELTA_LIMITS["zero_vega_convexity"]
    seen_stage1: set = set()
    stage1_seeds: List[Tuple[Tuple[int, float], str, List[Tuple[OptionContract, int]]]] = []

    def _push(tag: str, raw_legs: List[Tuple[OptionContract, int]]) -> None:
        legs = merge_legs(raw_legs)
        if diagnostics is not None:
            diagnostics["candidates_generated"] = int(diagnostics.get("candidates_generated", 0)) + 1
        sig = canonical_legs_signature(legs)
        if not sig or sig in seen_stage1:
            _bump_reason(diagnostics, "pruned_counts", "duplicate")
            return
        seen_stage1.add(sig)

        nd = abs(sum(c.delta * q for c, q in legs) * 100.0)
        if nd > delta_limit:
            _bump_reason(diagnostics, "pruned_counts", "delta_pre_filter")
            return

        is_def, _ = verify_cumulative_defined_risk(legs)
        if not is_def:
            _bump_reason(diagnostics, "pruned_counts", "naked_risk")
            return

        nwv = abs(sum(c.weighted_vega * q for c, q in legs) * 100.0)
        nvg = sum(c.volga * q for c, q in legs) * 100.0
        nvn = abs(sum(c.vanna * q for c, q in legs) * 100.0)
        short_c_dist = [((c.strike - spot) / max(spot, 1.0)) * 100.0 for c, q in legs if q < 0 and c.right == "C"]
        short_p_dist = [((spot - c.strike) / max(spot, 1.0)) * 100.0 for c, q in legs if q < 0 and c.right == "P"]
        sym_span_proxy = min(short_c_dist + short_p_dist) if (short_c_dist and short_p_dist) else 0.0
        # Prefer positive Volga, minimal |net_wvega|, controlled Vanna, and wider symmetric OTM buffer
        stage1_seeds.append(
            ((0 if nvg > 0.0 else 1, nwv + nvn * 0.5 - nvg * 6.0 - min(sym_span_proxy, 4.0) * 10.0 + nd * 2.0), tag, legs)
        )

    front_pool = [i for i, e in enumerate(exps[:-1]) if 2.0 <= by_exp[e][0].dte <= 28.0]
    if not front_pool:
        front_pool = list(range(min(len(exps) - 1, 4)))
    else:
        step_f = max(1, len(front_pool) // 5)
        front_pool = front_pool[::step_f][:5]

    for i in front_pool:
        e1 = exps[i]
        o1 = by_exp[e1]
        d1 = o1[0].dte
        backs = [j for j in range(i + 1, len(exps)) if by_exp[exps[j]][0].dte >= d1 + 2.0]
        if not backs:
            continue
        back_picks = sorted(list(set([backs[0], backs[len(backs) // 3], backs[(2 * len(backs)) // 3], backs[-1]])))

        for j in back_picks[:4]:
            e2 = exps[j]
            o2 = by_exp[e2]
            d2 = o2[0].dte
            d_lbl = f"{int(round(d1))}d/{int(round(d2))}d"

            # A. Zero-Vega Wide Double Diagonals (positive Volga, small weighted-vega)
            for sd, ld in [(0.16, 0.11), (0.12, 0.08), (0.10, 0.06), (0.22, 0.15)]:
                cs = nearest_by_delta(o1, "C", sd)
                ps = nearest_by_delta(o1, "P", -sd)
                cl = nearest_by_delta(o2, "C", ld)
                pl = nearest_by_delta(o2, "P", -ld)
                if all([cs, ps, cl, pl]):
                    _push(f"ZV-Vomma Double Diag ({d_lbl})", [(cs, -1), (ps, -1), (cl, 1), (pl, 1)])

            # B. Front Wide IC + Outer Back-Month Convexity Wings (2:1 and 3:1 ratios)
            for sd, wd, bd in [(0.14, 0.05, 0.09), (0.12, 0.04, 0.08), (0.18, 0.07, 0.12)]:
                cs = nearest_by_delta(o1, "C", sd)
                cw = nearest_by_delta(o1, "C", wd)
                ps = nearest_by_delta(o1, "P", -sd)
                pw = nearest_by_delta(o1, "P", -wd)
                cl = nearest_by_delta(o2, "C", bd)
                pl = nearest_by_delta(o2, "P", -bd)
                if all([cs, cw, ps, pw, cl, pl]) and cw.strike > cs.strike and pw.strike < ps.strike:
                    for fq in (2, 3):
                        _push(
                            f"ZV-Vomma IC-Wings {fq}:1 ({d_lbl})",
                            [(cs, -fq), (cw, fq), (ps, -fq), (pw, fq), (cl, 1), (pl, 1)],
                        )

        # C. 3-Exp Split-Diagonal Convexity (T1 IC/Strangle + T2 Put Wing + T3 Call Wing)
        if len(backs) >= 2:
            e2 = exps[backs[0]]
            e3 = exps[backs[min(len(backs) - 1, max(1, len(backs) // 2))]]
            o2, o3 = by_exp[e2], by_exp[e3]
            d2, d3 = o2[0].dte, o3[0].dte
            d3_lbl = f"{int(round(d1))}d/{int(round(d2))}d/{int(round(d3))}d"
            for sd, wd, bd in [(0.16, 0.06, 0.10), (0.12, 0.04, 0.08), (0.24, 0.10, 0.16)]:
                cs = nearest_by_delta(o1, "C", sd)
                cw = nearest_by_delta(o1, "C", wd)
                ps = nearest_by_delta(o1, "P", -sd)
                pw = nearest_by_delta(o1, "P", -wd)
                pl = nearest_by_delta(o2, "P", -bd)
                cl = nearest_by_delta(o3, "C", bd)
                if all([cs, cw, ps, pw, pl, cl]) and cw.strike > cs.strike and pw.strike < ps.strike:
                    for fq in (1, 2):
                        _push(
                            f"ZV-Vomma 3-Exp Split {fq}:1 ({d3_lbl})",
                            [(cs, -fq), (cw, fq), (ps, -fq), (pw, fq), (pl, 1), (cl, 1)],
                        )

    stage1_seeds.sort(key=lambda x: x[0])
    proposals = [(tag, "zero_vega_convexity", legs) for _, tag, legs in stage1_seeds[:42]]
    evaluated = _stage2_evaluate_and_filter(
        proposals,
        spot=spot,
        curve=curve,
        hold_days=hold_days,
        beta=beta,
        max_cap=max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        delta_limit=delta_limit,
        min_sym_buffer_pct=min_sym_buffer_pct,
        diagnostics=diagnostics,
    )
    # Enforce explicit displayed Stage-2 Zero-Vega / Positive-Vomma thresholds before emitting ZV-Vomma label
    verified: List[dict] = []
    for cand in evaluated:
        cap = max(float(cand.get("capital", 0.0)), 50.0)
        wvega_lim = max(15.0, (max_wvega_pct_cap / 100.0) * cap)
        if float(cand.get("net_volga", 0.0)) > min_volga and abs(float(cand.get("net_wvega", 0.0))) <= wvega_lim:
            verified.append(cand)
        else:
            _bump_reason(diagnostics, "rejected_by_reason", "zv_vomma_threshold")
    return rank_candidates(verified, sort_mode=rank_mode)[:10]


# =============================================================================
# 5. MULTI-WINDOW MILP COMBINATORIAL DISCOVERY ENGINE
# =============================================================================

def _select_milp_windows(
    exps: List[str], by_exp: Dict[str, List[OptionContract]], hold_days: float
) -> List[Tuple[str, List[str]]]:
    """
    Constructs diverse DTE windows (primary full-span + short 3-7d, swing 10-21d, monthly 21-35d)
    paired with 25-60d (or furthest) back legs without duplicating expiration combinations.
    """
    viable = [e for e in exps if by_exp[e][0].dte >= max(2.0, hold_days)] or exps
    windows: List[Tuple[str, List[str]]] = []
    seen_sets: set = set()

    def _add(label: str, picked: List[str]) -> None:
        ordered = sorted(list(dict.fromkeys(picked)), key=lambda e: (by_exp[e][0].dte, e))
        key = tuple(ordered)
        if len(ordered) >= 2 and key not in seen_sets:
            seen_sets.add(key)
            windows.append((label, ordered))
        elif len(ordered) == 1 and not windows:
            seen_sets.add(key)
            windows.append((label, ordered))

    # Primary full-span 3-exp window (preserves Ultra-Wide 3-exp coverage)
    if len(viable) >= 3:
        _add("Primary", [viable[0], viable[len(viable) // 2], viable[-1]])
    else:
        _add("Primary", list(viable))

    # Short front window (3-7d paired with 25-60d back leg for tight MIP convergence)
    short_f = [e for e in viable if 3.0 <= by_exp[e][0].dte <= 7.5]
    back_pool = [e for e in viable if 25.0 <= by_exp[e][0].dte <= 60.0] or viable[-1:]
    if short_f and back_pool:
        _add("Short", [short_f[-1], back_pool[-1]])

    # Swing front window (10-21d paired with 25-60d back leg)
    swing_f = [e for e in viable if 10.0 <= by_exp[e][0].dte <= 21.5]
    if swing_f:
        f_exp = swing_f[0]
        f_dte = by_exp[f_exp][0].dte
        b_cands = [e for e in viable if by_exp[e][0].dte >= max(25.0, f_dte + 5.0)]
        if b_cands:
            _add("Swing", [f_exp, b_cands[-1]])

    # Monthly front window (21-35d paired with >=35d back leg)
    monthly_f = [e for e in viable if 21.0 <= by_exp[e][0].dte <= 35.5]
    if monthly_f:
        f_exp = monthly_f[0]
        f_dte = by_exp[f_exp][0].dte
        b_cands = [e for e in viable if by_exp[e][0].dte >= max(35.0, f_dte + 7.0)]
        if b_cands:
            _add("Monthly", [f_exp, b_cands[-1]])

    return windows[:4]


def _classify_milp_status(code: int) -> str:
    if code == 0:
        return "OPTIMAL"
    if code == 1:
        return "TIME_LIMIT"
    if code == 2:
        return "INFEASIBLE"
    return "OTHER"


def search_milp_structures(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    max_leg_qty: int = 3,
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    rank_mode: str = "balanced",
    max_accepted_mip_gap: float = 0.05,
    time_limit_sec: float = 1.5,
) -> List[dict]:
    """
    Free-Form Multi-Window MILP Discovery Engine (Stage 1 Linear Surrogate -> Stage 2 Nonlinear):
      - Exact cumulative per-expiration defined-risk constraints
      - Strict neutral delta <= +-5.0 per 100 shares (|r_del| <= 0.05)
      - Hard linear constraints forcing PnL_k >= 0 on the 3 central scenarios nearest S0
      - Stage-2 aligned spot_vol_beta, forward-variance conserved IV, +-3*sigma_phys scenario span
      - Configurable per-leg quantity cap up to 10 (max_cap enforced by net-debit/loss constraints)
      - Supports 2..max_legs structures and mode-aware theta floor for long_vol_convexity
      - Enforces max_accepted_mip_gap so high-gap time-limit incumbents are never silently promoted
    """
    exps = list(by_exp.keys())
    if not exps:
        return []

    q_max = max(1, min(10, int(max_leg_qty)))
    is_long_vol = robust_policy == "long_vol_convexity" or rank_mode == "long_vol_convexity"

    exp_windows = _select_milp_windows(exps, by_exp, hold_days)
    target_call_deltas_2exp = [0.55, 0.42, 0.30, 0.18, 0.10, 0.06]
    target_put_deltas_2exp = [-0.55, -0.42, -0.30, -0.18, -0.10, -0.06]
    target_call_deltas_3exp = [0.50, 0.34, 0.20, 0.10]
    target_put_deltas_3exp = [-0.50, -0.34, -0.20, -0.10]

    proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]]]] = []
    seen_sigs: set = set()
    delta_limit = NEUTRAL_DELTA_LIMITS["milp"]

    if diagnostics is not None:
        diagnostics["milp_summary"]["is_surrogate_relaxation"] = True

    for win_idx, (win_label, chosen_exps_sorted) in enumerate(exp_windows):
        pool: List[OptionContract] = []
        seen_syms = set()
        t_calls = target_call_deltas_3exp if len(chosen_exps_sorted) >= 3 else target_call_deltas_2exp
        t_puts = target_put_deltas_3exp if len(chosen_exps_sorted) >= 3 else target_put_deltas_2exp
        for e in chosen_exps_sorted:
            opts = by_exp[e]
            for td in t_calls:
                c = nearest_by_delta(opts, "C", td)
                if c and c.symbol not in seen_syms:
                    seen_syms.add(c.symbol)
                    pool.append(c)
            for td in t_puts:
                p = nearest_by_delta(opts, "P", td)
                if p and p.symbol not in seen_syms:
                    seen_syms.add(p.symbol)
                    pool.append(p)

        N = len(pool)
        if N < 6:
            continue

        front_dte = min(c.dte for c in pool)
        eval_days = min(max(hold_days, 0.05), front_dte)

        front_pool = min(pool, key=lambda c: c.dte)
        sigma_ref, rn_drift = resolve_reference_atm_iv_and_drift(
            [(front_pool, 1)], spot, curve, eval_days
        )
        sigma_phys = max(0.05, min(1.00, sigma_ref * max(0.25, float(rv_iv_ratio))))
        T_eval = max(eval_days, 0.05) / 365.0
        sd_move = spot * sigma_phys * math.sqrt(T_eval)
        r = curve.risk_free_rate

        K_scen = 17
        S_scen = np.linspace(max(1.0, spot - 3.0 * sd_move), spot + 3.0 * sd_move, K_scen)
        z = (np.log(S_scen / spot) - (rn_drift - 0.5 * sigma_phys * sigma_phys) * T_eval) / (
            sigma_phys * math.sqrt(T_eval)
        )
        probs = norm_pdf(z) / S_scen
        probs /= np.sum(probs)

        M_buy = np.zeros((K_scen, N))
        M_sell = np.zeros((K_scen, N))
        iv_shock_diff_per_unit = np.zeros(N)
        rel_move = (S_scen - spot) / spot

        S_atm_arr = np.array([spot], dtype=float)
        front_atm_iv = (
            curve.by_exp[front_pool.expiration].atm_iv
            if front_pool.expiration in curve.by_exp
            else front_pool.iv
        )
        for i, c in enumerate(pool):
            rem_dte = max(c.dte - eval_days, 0.0)
            rem_T = rem_dte / 365.0
            F_scen = curve.project_forward(c.expiration, S_scen, eval_days)
            back_atm_iv = (
                curve.by_exp[c.expiration].atm_iv
                if (c.expiration in curve.by_exp and curve.by_exp[c.expiration].atm_iv > 0)
                else None
            )
            base_iv = forward_variance_conserved_iv(
                c.iv,
                c.dte,
                front_pool.dte,
                front_atm_iv,
                eval_days,
                back_atm_iv=back_atm_iv,
            )
            term_mult = math.sqrt(30.0 / max(rem_dte, 5.0)) if rem_dte > 1e-6 else 0.0
            sig_vec = np.clip(base_iv + beta * rel_move * term_mult, 0.03, 2.0)
            is_c = np.full(K_scen, c.right == "C", dtype=bool)
            fut_p = black76_price_vec(
                F_scen, np.full(K_scen, c.strike), np.full(K_scen, rem_T), sig_vec, is_c, r
            )

            half_sp = max(0.0, (c.ask - c.bid) * 0.5)
            buy_entry = c.mid + 0.30 * half_sp
            sell_entry = c.mid - 0.30 * half_sp
            exit_drag = max(0.0, (c.ask - c.bid) * 0.15) if rem_dte > 1e-6 else 0.0

            M_buy[:, i] = (np.maximum(0.0, fut_p - exit_drag) - buy_entry) * 100.0
            M_sell[:, i] = (sell_entry - (fut_p + exit_drag)) * 100.0

            F_atm = curve.project_forward(c.expiration, S_atm_arr, eval_days)
            is_c1 = np.array([c.right == "C"], dtype=bool)
            p_up = black76_price_vec(
                F_atm, np.array([c.strike]), np.array([rem_T]), np.array([min(2.0, base_iv + 0.02)]), is_c1, r
            )[0]
            p_dn = black76_price_vec(
                F_atm, np.array([c.strike]), np.array([rem_T]), np.array([max(0.02, base_iv - 0.02)]), is_c1, r
            )[0]
            iv_shock_diff_per_unit[i] = (p_up - p_dn) * 100.0

        mid_k = int(np.argmin(np.abs(S_scen - spot)))
        central_ks = sorted(list({max(0, mid_k - 1), mid_k, min(K_scen - 1, mid_k + 1)}))

        n_vars = 4 * N + K_scen + 2
        idx_qp = slice(0, N)
        idx_qm = slice(N, 2 * N)
        idx_zb = slice(2 * N, 3 * N)
        idx_zs = slice(3 * N, 4 * N)
        idx_u = slice(4 * N, 4 * N + K_scen)
        idx_L = 4 * N + K_scen
        idx_V = 4 * N + K_scen + 1

        integrality = np.zeros(n_vars)
        integrality[idx_qp] = 1
        integrality[idx_qm] = 1
        integrality[idx_zb] = 1
        integrality[idx_zs] = 1

        lb = np.zeros(n_vars)
        ub = np.full(n_vars, np.inf)
        ub[idx_qp] = float(q_max)
        ub[idx_qm] = float(q_max)
        ub[idx_zb] = 1.0
        ub[idx_zs] = 1.0
        if max_cap > 0:
            ub[idx_L] = max_cap

        atm_wv_unit = max((abs(c.weighted_vega) for c in pool), default=0.5)
        max_gam_unit = max((abs(c.gamma) for c in pool), default=0.03)

        if win_idx == 0:
            profiles = [
                ("Flat-Core Vol-Agnostic", 4.6, 0.24, 0.55 * atm_wv_unit, 0.45, 5, False),
                ("Downside-IV Shield", 3.5, 0.16, 0.90 * atm_wv_unit, 0.25, 6, False),
                ("Ultra-Wide", 5.8, 0.28, 0.65 * atm_wv_unit, 0.40, 6, True),
            ]
        elif win_idx == 1:
            profiles = [
                ("Flat-Core Vol-Agnostic", 4.6, 0.24, 0.55 * atm_wv_unit, 0.45, 5, False),
                ("Convexity-Shield", 4.0, 0.20, 0.35 * atm_wv_unit, 0.55, 6, False),
            ]
        else:
            profiles = [
                ("Flat-Core Vol-Agnostic", 4.6, 0.24, 0.60 * atm_wv_unit, 0.45, 5, False),
            ]

        prior_supports: List[List[int]] = []

        for prof_name, shortfall_pen, tail_pen, wvega_lim, shock_pen, max_legs, force_all_exps in profiles:
            c_obj = np.zeros(n_vars)
            c_obj[idx_qp] = -(probs @ M_buy)
            c_obj[idx_qm] = -(probs @ M_sell)
            c_obj[idx_zb] = 2.8
            c_obj[idx_zs] = 2.8
            core_boost = np.where(np.abs(S_scen - spot) <= 1.3 * sd_move, 1.8, 0.7)
            c_obj[idx_u] = shortfall_pen * probs * core_boost
            c_obj[idx_L] = tail_pen
            c_obj[idx_V] = shock_pen

            rows = []
            row_lb = []
            row_ub = []

            # 1. Exact mutual exclusion & exact support indicator up to q_max
            for i in range(N):
                r_bu = np.zeros(n_vars)
                r_bu[i], r_bu[2 * N + i] = 1.0, -float(q_max)
                r_bl = np.zeros(n_vars)
                r_bl[i], r_bl[2 * N + i] = 1.0, -1.0

                r_su = np.zeros(n_vars)
                r_su[N + i], r_su[3 * N + i] = 1.0, -float(q_max)
                r_sl = np.zeros(n_vars)
                r_sl[N + i], r_sl[3 * N + i] = 1.0, -1.0

                r_mx = np.zeros(n_vars)
                r_mx[2 * N + i], r_mx[3 * N + i] = 1.0, 1.0

                rows.extend([r_bu, r_bl, r_su, r_sl, r_mx])
                row_lb.extend([-np.inf, 0.0, -np.inf, 0.0, -np.inf])
                row_ub.extend([0.0, np.inf, 0.0, np.inf, 1.0])

            # 2. Active legs between 2 and max_legs (allows 2-leg calendars/diagonals/verticals)
            r_legs = np.zeros(n_vars)
            r_legs[idx_zb] = 1.0
            r_legs[idx_zs] = 1.0
            rows.append(r_legs)
            row_lb.append(2.0)
            row_ub.append(float(max_legs))

            # 3. At least 1 short leg and 1 long leg
            r_s = np.zeros(n_vars)
            r_s[idx_zs] = 1.0
            rows.append(r_s)
            row_lb.append(1.0)
            row_ub.append(float(max_legs - 1))

            r_l = np.zeros(n_vars)
            r_l[idx_zb] = 1.0
            rows.append(r_l)
            row_lb.append(1.0)
            row_ub.append(float(max_legs - 1))

            # 4. MANDATORY PER-EXPIRATION CUMULATIVE DEFINED-RISK CONSTRAINTS
            for ek in chosen_exps_sorted:
                dte_k = by_exp[ek][0].dte
                rc_k = np.zeros(n_vars)
                rp_k = np.zeros(n_vars)
                for i, c in enumerate(pool):
                    if c.dte + 1e-6 >= dte_k and c.expiration >= ek:
                        if c.right == "C":
                            rc_k[i] = 1.0
                            rc_k[N + i] = -1.0
                        else:
                            rp_k[i] = 1.0
                            rp_k[N + i] = -1.0
                rows.extend([rc_k, rp_k])
                row_lb.extend([0.0, 0.0])
                row_ub.extend([np.inf, np.inf])

            # 5. Multi-expiration diversity
            if force_all_exps and len(chosen_exps_sorted) >= 3:
                for ek in chosen_exps_sorted:
                    r_e = np.zeros(n_vars)
                    for i, c in enumerate(pool):
                        if c.expiration == ek:
                            r_e[2 * N + i] = 1.0
                            r_e[3 * N + i] = 1.0
                    rows.append(r_e)
                    row_lb.append(1.0)
                    row_ub.append(np.inf)
            elif len(chosen_exps_sorted) >= 2:
                front_ek = chosen_exps_sorted[0]
                r_front = np.zeros(n_vars)
                r_back = np.zeros(n_vars)
                for i, c in enumerate(pool):
                    if c.expiration == front_ek:
                        r_front[2 * N + i] = 1.0
                        r_front[3 * N + i] = 1.0
                    else:
                        r_back[2 * N + i] = 1.0
                        r_back[3 * N + i] = 1.0
                rows.extend([r_front, r_back])
                row_lb.extend([1.0, 1.0])
                row_ub.extend([np.inf, np.inf])

            # 6. Portfolio Greek envelopes: strict |net_delta| <= 5.0 (+-0.05 per share)
            r_del = np.zeros(n_vars)
            r_gam = np.zeros(n_vars)
            r_tht = np.zeros(n_vars)
            r_wvg = np.zeros(n_vars)
            for i, c in enumerate(pool):
                r_del[i], r_del[N + i] = c.delta, -c.delta
                r_gam[i], r_gam[N + i] = c.gamma, -c.gamma
                r_tht[i], r_tht[N + i] = c.theta, -c.theta
                wv = c.weighted_vega
                r_wvg[i], r_wvg[N + i] = wv, -wv

            gam_lim = max(0.03, 1.5 * max_gam_unit)
            if is_long_vol:
                cap_ref = max_cap if max_cap > 0 else 3000.0
                theta_lb = -max(0.25, (0.01 * cap_ref) / 100.0)
            else:
                theta_lb = 0.002
            rows.extend([r_del, r_gam, r_tht, r_wvg])
            row_lb.extend([-0.05, -gam_lim, theta_lb, -wvega_lim])
            row_ub.extend([0.05, gam_lim, np.inf, wvega_lim])

            # Diversity cuts across prior profiles in this window
            for sup in prior_supports:
                if len(sup) >= 2:
                    r_cut = np.zeros(n_vars)
                    for idx_used in sup:
                        r_cut[2 * N + idx_used] = 1.0
                        r_cut[3 * N + idx_used] = 1.0
                    rows.append(r_cut)
                    row_lb.append(-np.inf)
                    row_ub.append(float(max(1, len(sup) - 2)))

            # 7. Linearized +-2% IV-shock span epigraph (around forward-conserved base_iv)
            r_vp = np.zeros(n_vars)
            r_vm = np.zeros(n_vars)
            r_vp[idx_qp] = iv_shock_diff_per_unit
            r_vp[idx_qm] = -iv_shock_diff_per_unit
            r_vp[idx_V] = -1.0

            r_vm[idx_qp] = -iv_shock_diff_per_unit
            r_vm[idx_qm] = iv_shock_diff_per_unit
            r_vm[idx_V] = -1.0
            rows.extend([r_vp, r_vm])
            row_lb.extend([-np.inf, -np.inf])
            row_ub.extend([0.0, 0.0])

            # 8. Scenario shortfall & max-loss epigraph constraints
            for k in range(K_scen):
                r_u = np.zeros(n_vars)
                r_u[idx_qp] = M_buy[k, :]
                r_u[idx_qm] = M_sell[k, :]
                r_u[4 * N + k] = 1.0
                rows.append(r_u)
                row_lb.append(0.0)
                row_ub.append(np.inf)

                r_L = np.zeros(n_vars)
                r_L[idx_qp] = M_buy[k, :]
                r_L[idx_qm] = M_sell[k, :]
                r_L[idx_L] = 1.0
                rows.append(r_L)
                row_lb.append(0.0)
                row_ub.append(np.inf)

            # 9. MANDATORY 3 CENTRAL ATM SCENARIO CONSTRAINTS: PnL_k >= 0 near S0
            central_row_start = len(rows)
            for k in central_ks:
                r_c = np.zeros(n_vars)
                r_c[idx_qp] = M_buy[k, :]
                r_c[idx_qm] = M_sell[k, :]
                rows.append(r_c)
                row_lb.append(0.5 if k == mid_k else 0.0)
                row_ub.append(np.inf)

            # 10. Optional net debit cap
            if max_cap > 0:
                r_deb = np.zeros(n_vars)
                for i, c in enumerate(pool):
                    r_deb[i] = c.mid * 100.0
                    r_deb[N + i] = -c.mid * 100.0
                rows.append(r_deb)
                row_lb.append(-np.inf)
                row_ub.append(max_cap)

            A = np.vstack(rows)
            t_solve0 = time.perf_counter()
            solver_opts = {"time_limit": float(max(0.05, time_limit_sec)), "mip_rel_gap": 0.04}
            sol = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A, row_lb, row_ub),
                options=solver_opts,
            )
            # If the strict +$0.50 center floor is infeasible (e.g. flat beta=0 regime), relax to >= 0.0
            if sol.status == 2:
                for offset in range(len(central_ks)):
                    row_lb[central_row_start + offset] = 0.0
                sol = milp(
                    c=c_obj,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A, row_lb, row_ub),
                    options=solver_opts,
                )
            solve_ms = round((time.perf_counter() - t_solve0) * 1000.0, 1)

            status_code = int(getattr(sol, "status", -1))
            status_str = _classify_milp_status(status_code)
            raw_gap = getattr(sol, "mip_gap", None)
            mip_gap = float(raw_gap) if raw_gap is not None and math.isfinite(float(raw_gap)) else None
            hit_tl = status_code == 1
            gap_acceptable = (
                sol.x is not None
                and (
                    status_str == "OPTIMAL"
                    or (mip_gap is not None and mip_gap <= float(max_accepted_mip_gap) + 1e-12)
                )
            )

            if diagnostics is not None:
                entry = {
                    "window": win_label,
                    "profile": prof_name,
                    "status": status_str,
                    "status_code": status_code,
                    "mip_gap": round(mip_gap, 5) if mip_gap is not None else None,
                    "hit_time_limit": hit_tl,
                    "solve_ms": solve_ms,
                    "found_feasible": sol.x is not None,
                    "accepted": bool(gap_acceptable),
                    "is_surrogate_relaxation": True,
                }
                diagnostics["milp_status"].append(entry)
                ms = diagnostics["milp_summary"]
                ms["runs"] = int(ms.get("runs", 0)) + 1
                if status_str == "OPTIMAL":
                    ms["optimal"] = int(ms.get("optimal", 0)) + 1
                elif status_str == "TIME_LIMIT":
                    ms["time_limit"] = int(ms.get("time_limit", 0)) + 1
                    ms["hit_time_limit"] = True
                elif status_str == "INFEASIBLE":
                    ms["infeasible"] = int(ms.get("infeasible", 0)) + 1
                if mip_gap is not None:
                    prev_g = ms.get("max_mip_gap")
                    ms["max_mip_gap"] = round(max(prev_g, mip_gap), 5) if prev_g is not None else round(mip_gap, 5)
                if gap_acceptable:
                    ms["accepted"] = int(ms.get("accepted", 0)) + 1
                elif sol.x is not None:
                    ms["rejected_gap"] = int(ms.get("rejected_gap", 0)) + 1
                    _bump_reason(diagnostics, "pruned_counts", "milp_gap_exceeded")

            if gap_acceptable and sol.x is not None:
                qp = np.round(sol.x[idx_qp]).astype(int)
                qm = np.round(sol.x[idx_qm]).astype(int)
                net_q = qp - qm
                active_indices = [i for i in range(N) if net_q[i] != 0]
                legs = merge_legs([(pool[i], int(net_q[i])) for i in active_indices])
                if len(legs) >= 2:
                    prior_supports.append(active_indices)
                    if diagnostics is not None:
                        diagnostics["candidates_generated"] = int(diagnostics.get("candidates_generated", 0)) + 1
                    sig_key = canonical_legs_signature(legs)
                    if sig_key in seen_sigs:
                        _bump_reason(diagnostics, "pruned_counts", "duplicate")
                        continue
                    seen_sigs.add(sig_key)
                    dtes_u = sorted(list({int(round(c.dte)) for c, _ in legs}))
                    d_lbl = "/".join(f"{d}d" for d in dtes_u)
                    n_exps_used = len({c.expiration for c, _ in legs})
                    tag = f"MILP {n_exps_used}-Exp {prof_name} ({d_lbl})"
                    proposals.append((tag, "milp", legs))

    evaluated = _stage2_evaluate_and_filter(
        proposals,
        spot=spot,
        curve=curve,
        hold_days=hold_days,
        beta=beta,
        max_cap=max_cap,
        rv_iv_ratio=rv_iv_ratio,
        robust_policy=robust_policy,
        delta_limit=delta_limit,
        min_sym_buffer_pct=min_sym_buffer_pct,
        diagnostics=diagnostics,
    )
    return rank_candidates(evaluated, sort_mode=rank_mode)


# =============================================================================
# 6. LOCAL PERTURBATION / BEAM SEARCH AROUND TOP STAGE-2 SEEDS
# =============================================================================

def run_local_perturbation_beam_search(
    seeds: Sequence[dict],
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    existing_sigs: Optional[set] = None,
    diagnostics: Optional[dict] = None,
    min_sym_buffer_pct: float = 2.0,
    max_neighbors: int = 16,
) -> List[dict]:
    """
    Lightweight local perturbation / beam search around top Stage-2 seeds:
      - Nudges individual leg strikes +-1..2 steps in the same (expiration, right) chain
      - Shifts back-month leg expirations +-1 expiration cycle (> front_dte)
      - Reprices novel defined-risk neighbors through canonical Stage 2 and retains
        candidates that improve robust buffer, symmetric buffer, EV/capital, or Volga.
    """
    if not seeds or not by_exp:
        return []

    exps = list(by_exp.keys())
    exp_idx_map = {e: idx for idx, e in enumerate(exps)}
    seen = set(existing_sigs) if existing_sigs is not None else {
        canonical_legs_signature(s["legs"]) for s in seeds if s.get("legs")
    }

    # Build fast (exp, right) -> sorted strikes index & contract lookup
    chain_sorted: Dict[Tuple[str, str], List[OptionContract]] = {}
    sym_lookup: Dict[str, OptionContract] = {}
    for exp, opts in by_exp.items():
        for right in ("C", "P"):
            sub = sorted([o for o in opts if o.right == right], key=lambda o: o.strike)
            chain_sorted[(exp, right)] = sub
            for o in sub:
                sym_lookup[o.symbol] = o

    top_seeds = list(seeds)[:6]
    if diagnostics is not None:
        ps = diagnostics["perturbation_stats"]
        ps["seeds"] = int(ps.get("seeds", 0)) + len(top_seeds)

    # Collect deterministic candidate neighbors per seed so round-robin selection never starves later seeds
    per_seed_proposals: List[List[Tuple[str, str, List[Tuple[OptionContract, int]], dict, Tuple[Tuple[str, int], ...], str]]] = []

    for seed_idx, seed in enumerate(top_seeds):
        seed_bucket: List[Tuple[str, str, List[Tuple[OptionContract, int]], dict, Tuple[Tuple[str, int], ...], str]] = []
        seed_seen: set = set()
        seed_key = str(seed.get("id") or f"seed_{seed_idx}")

        raw_legs = seed.get("_raw_legs")
        if not raw_legs:
            resolved = []
            for ld in seed.get("legs") or []:
                oc = sym_lookup.get(str(ld.get("symbol", "")))
                if oc is not None and int(ld.get("qty", 0)) != 0:
                    resolved.append((oc, int(ld["qty"])))
            raw_legs = resolved
        if len(raw_legs) < 2:
            per_seed_proposals.append(seed_bucket)
            continue

        family = str(seed.get("family", "custom"))
        delta_limit = NEUTRAL_DELTA_LIMITS.get(family, 8.0)
        front_exp = min(raw_legs, key=lambda x: x[0].dte)[0].expiration

        # Generate strike nudge (+-1, +-2) & back-expiration shift (+-1) neighbors
        for leg_i, (c, q) in enumerate(raw_legs):
            arr = chain_sorted.get((c.expiration, c.right), [])
            k_pos = next((idx for idx, o in enumerate(arr) if o.symbol == c.symbol), None)
            if k_pos is not None:
                for step in (-1, 1, -2, 2):
                    npos = k_pos + step
                    if 0 <= npos < len(arr):
                        cand_c = arr[npos]
                        mutated = list(raw_legs)
                        mutated[leg_i] = (cand_c, q)
                        merged = merge_legs(mutated)
                        if len(merged) < 2:
                            continue
                        if "Double Diagonal" in seed.get("name", "") and len(merged) != 4:
                            continue
                        sig = canonical_legs_signature(merged)
                        if not sig or sig in seen or sig in seed_seen:
                            continue
                        nd = abs(sum(x.delta * qq for x, qq in merged) * 100.0)
                        if nd > delta_limit:
                            continue
                        is_def, _ = verify_cumulative_defined_risk(merged)
                        if not is_def:
                            continue
                        seed_seen.add(sig)
                        base_name = seed["name"]
                        tag = base_name if base_name.endswith("·Beam") else f"{base_name} ·Beam"
                        seed_bucket.append((tag, family, merged, seed, sig, seed_key))

            # Shift back expirations (+-1 cycle) strictly after front expiration
            e_pos = exp_idx_map.get(c.expiration)
            if e_pos is not None and c.expiration != front_exp:
                front_dte = min(x.dte for x, _ in raw_legs)
                for e_step in (-1, 1):
                    ne_pos = e_pos + e_step
                    if 0 <= ne_pos < len(exps):
                        ne_exp = exps[ne_pos]
                        if by_exp[ne_exp][0].dte <= front_dte + 0.5:
                            continue
                        cand_c = nearest_by_strike(by_exp[ne_exp], c.right, c.strike)
                        if not cand_c:
                            continue
                        mutated = list(raw_legs)
                        mutated[leg_i] = (cand_c, q)
                        merged = merge_legs(mutated)
                        if len(merged) < 2:
                            continue
                        if "Double Diagonal" in seed.get("name", "") and len(merged) != 4:
                            continue
                        sig = canonical_legs_signature(merged)
                        if not sig or sig in seen or sig in seed_seen:
                            continue
                        nd = abs(sum(x.delta * qq for x, qq in merged) * 100.0)
                        if nd > delta_limit:
                            continue
                        is_def, _ = verify_cumulative_defined_risk(merged)
                        if not is_def:
                            continue
                        seed_seen.add(sig)
                        dtes_u = sorted(list({int(round(x.dte)) for x, _ in merged}))
                        d_lbl = "/".join(f"{d}d" for d in dtes_u)
                        n_exps_mut = len({x.expiration for x, _ in merged})
                        base_name = seed["name"].split(" (")[0]
                        if n_exps_mut >= 3 and "Double Diagonal" in base_name:
                            base_name = "3-Exp Split-Diagonal"
                        elif n_exps_mut >= 3 and "Double Diag" in base_name:
                            base_name = base_name.replace("Double Diag", "3-Exp Split")
                        elif family == "milp" and base_name.startswith("MILP ") and "-Exp " in base_name:
                            suffix = base_name.split("-Exp ", 1)[1]
                            base_name = f"MILP {n_exps_mut}-Exp {suffix}"
                        tag = f"{base_name} ({d_lbl}) ·Beam"
                        seed_bucket.append((tag, family, merged, seed, sig, seed_key))

        per_seed_proposals.append(seed_bucket)

    # Round-robin selection across seeds up to max_neighbors so every seed gets fair coverage
    selected_proposals: List[Tuple[str, str, List[Tuple[OptionContract, int]], dict, str]] = []
    cursors = [0] * len(per_seed_proposals)
    while len(selected_proposals) < max_neighbors:
        progressed = False
        for s_idx, bucket in enumerate(per_seed_proposals):
            while cursors[s_idx] < len(bucket):
                tag, family, merged, parent, sig, seed_key = bucket[cursors[s_idx]]
                cursors[s_idx] += 1
                if sig in seen:
                    continue
                seen.add(sig)
                selected_proposals.append((tag, family, merged, parent, seed_key))
                progressed = True
                break
            if len(selected_proposals) >= max_neighbors:
                break
        if not progressed:
            break

    accepted: List[dict] = []
    per_seed_eval_counts: Dict[str, int] = {}
    for tag, family, legs, parent, seed_key in selected_proposals:
        per_seed_eval_counts[seed_key] = per_seed_eval_counts.get(seed_key, 0) + 1
        delta_limit = NEUTRAL_DELTA_LIMITS.get(family, 8.0)
        res = evaluate_candidate(
            name=tag,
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
            diagnostics["candidates_evaluated"] = int(diagnostics.get("candidates_evaluated", 0)) + 1
            diagnostics["perturbation_stats"]["evaluated"] = int(
                diagnostics["perturbation_stats"].get("evaluated", 0)
            ) + 1

        if res is None:
            continue
        enrich_and_classify_candidate(res, delta_limit=delta_limit, min_sym_buffer_pct=min_sym_buffer_pct)
        if res["pnl_atm"] <= 0.0 or abs(res["net_delta"]) > delta_limit + 1e-6:
            continue
        if res["symmetric_atm_buffer_pct"] <= 0.0:
            continue

        # Accept if it passes strict checks and improves on parent in buffer, EV/cap, or Volga
        improves = (
            res["robust_atm_buffer_pct"] > parent.get("robust_atm_buffer_pct", 0.0) + 0.05
            or res["symmetric_atm_buffer_pct"] > parent.get("symmetric_atm_buffer_pct", 0.0) + 0.05
            or res["ev_roc"] > parent.get("ev_roc", -999.0) + 0.15
            or (res["net_volga"] > parent.get("net_volga", -999.0) + 0.15 and abs(res["net_wvega"]) <= abs(parent.get("net_wvega", 999.0)) + 2.0)
            or ELIGIBILITY_TIER.get(res["eligibility"], 2) < ELIGIBILITY_TIER.get(parent.get("eligibility", "REJECTED"), 2)
        )
        if improves:
            accepted.append(res)
            if diagnostics is not None:
                diagnostics["perturbation_stats"]["accepted"] = int(
                    diagnostics["perturbation_stats"].get("accepted", 0)
                ) + 1

    if diagnostics is not None:
        ps = diagnostics["perturbation_stats"]
        existing_per_seed = dict(ps.get("per_seed_evaluated") or {})
        for k, cnt in per_seed_eval_counts.items():
            existing_per_seed[k] = int(existing_per_seed.get(k, 0)) + cnt
        ps["per_seed_evaluated"] = existing_per_seed
        ps["seeds_visited"] = len(existing_per_seed)

    return accepted


# =============================================================================
# 7. UNIFIED TWO-STAGE DISCOVERY ORCHESTRATOR
# =============================================================================

def run_discovery_scan(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float = 0.0,
    mode: str = "all",
    balance_wvega: bool = True,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
    rank_mode: str = "balanced",
    max_leg_qty: int = 3,
    min_sym_buffer_pct: float = 2.0,
    enable_beam_search: bool = True,
    max_results: int = 36,
    qualified_only: bool = False,
) -> Tuple[List[dict], dict]:
    """
    Executes Stage-1 discovery across selected engines, Stage-2 canonical nonlinear repricing,
    beam search refinement, global canonical deduplication, 4-objective Pareto marking,
    and constraint-first ranking. Returns `(ranked_candidates, coverage_stats)`.
    """
    diagnostics = new_search_diagnostics(expirations_loaded=len(by_exp))
    raw_results: List[dict] = []

    if mode in ("all", "custom_3leg"):
        raw_results.extend(
            search_custom_3leg(
                by_exp,
                spot,
                curve,
                hold_days,
                beta,
                max_cap,
                balance_wvega=balance_wvega,
                rv_iv_ratio=rv_iv_ratio,
                robust_policy=robust_policy,
                diagnostics=diagnostics,
                min_sym_buffer_pct=min_sym_buffer_pct,
                rank_mode=rank_mode,
            )
        )
    if mode in ("all", "triple_exp"):
        raw_results.extend(
            search_triple_expiration(
                by_exp,
                spot,
                curve,
                hold_days,
                beta,
                max_cap,
                rv_iv_ratio=rv_iv_ratio,
                robust_policy=robust_policy,
                diagnostics=diagnostics,
                min_sym_buffer_pct=min_sym_buffer_pct,
                rank_mode=rank_mode,
            )
        )
    if mode in ("all", "flyagonal"):
        raw_results.extend(
            search_flyagonal_flydagonal(
                by_exp,
                spot,
                curve,
                hold_days,
                beta,
                max_cap,
                rv_iv_ratio=rv_iv_ratio,
                robust_policy=robust_policy,
                diagnostics=diagnostics,
                min_sym_buffer_pct=min_sym_buffer_pct,
                rank_mode=rank_mode,
            )
        )
    if mode in ("all", "zero_vega_convexity"):
        raw_results.extend(
            search_zero_vega_convexity(
                by_exp,
                spot,
                curve,
                hold_days,
                beta,
                max_cap,
                rv_iv_ratio=rv_iv_ratio,
                robust_policy=robust_policy,
                diagnostics=diagnostics,
                min_sym_buffer_pct=min_sym_buffer_pct,
                rank_mode=rank_mode,
            )
        )
    if mode in ("all", "milp"):
        raw_results.extend(
            search_milp_structures(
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
                min_sym_buffer_pct=min_sym_buffer_pct,
                rank_mode=rank_mode,
            )
        )

    # Global canonical deduplication across engines by exact (symbol, qty) signature
    dedup_by_sig: Dict[Tuple[Tuple[str, int], ...], dict] = {}
    for r in raw_results:
        sig = canonical_legs_signature(r.get("legs") or [])
        if not sig:
            continue
        prev = dedup_by_sig.get(sig)
        if prev is not None:
            _bump_reason(diagnostics, "rejected_by_reason", "duplicate")
            prev_tier = ELIGIBILITY_TIER.get(str(prev.get("eligibility", "REJECTED")), 2)
            cur_tier = ELIGIBILITY_TIER.get(str(r.get("eligibility", "REJECTED")), 2)
            if (cur_tier, -float(r.get("score", 0.0))) < (prev_tier, -float(prev.get("score", 0.0))):
                dedup_by_sig[sig] = r
        else:
            dedup_by_sig[sig] = r

    # Local perturbation / beam search around top diverse seeds
    if enable_beam_search and dedup_by_sig:
        mark_pareto_front(list(dedup_by_sig.values()))
        top_seeds = rank_candidates(list(dedup_by_sig.values()), sort_mode=rank_mode)[:6]
        beam_hits = run_local_perturbation_beam_search(
            seeds=top_seeds,
            by_exp=by_exp,
            spot=spot,
            curve=curve,
            hold_days=hold_days,
            beta=beta,
            max_cap=max_cap,
            rv_iv_ratio=rv_iv_ratio,
            robust_policy=robust_policy,
            existing_sigs=set(dedup_by_sig.keys()),
            diagnostics=diagnostics,
            min_sym_buffer_pct=min_sym_buffer_pct,
        )
        for bh in beam_hits:
            sig = canonical_legs_signature(bh.get("legs") or [])
            if sig and sig not in dedup_by_sig:
                dedup_by_sig[sig] = bh

    pool = list(dedup_by_sig.values())
    if qualified_only:
        pool = [r for r in pool if r.get("eligibility") == "QUALIFIED"]
    mark_pareto_front(pool)
    ranked = rank_candidates(pool, sort_mode=rank_mode)[:max_results]

    diagnostics["eligibility_counts"] = {
        "qualified": sum(1 for r in ranked if r.get("eligibility") == "QUALIFIED"),
        "warn": sum(1 for r in ranked if r.get("eligibility") == "WARN"),
        "rejected": sum(1 for r in ranked if r.get("eligibility") == "REJECTED"),
        "pareto": sum(1 for r in ranked if r.get("pareto_optimal")),
    }
    return ranked, diagnostics
