"""
Arbitrage-Free Multi-Expiration Discovery Engines:
  1. Custom 3-Leg Term-Spread Optimizer (with Weighted-Vega balanced variants)
  2. 3-Expiration Flat-Tent Optimizer (Front T1 + Mid T2 + Far T3, vega-hedged)
  3. Flyagonal, Double Diagonal & True Non-Overlapping 6-to-8 Leg Flydagonal Optimizer
  4. Fixed MILP Combinatorial Discovery Engine (100% per-expiration cumulative defined-risk,
     Weighted-Vega cap, and linearized +-2% IV-shock span penalty)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pricing import (
    ForwardCurve,
    OptionContract,
    black76_price_vec,
    evaluate_candidate,
    forward_variance_conserved_iv,
    norm_pdf,
)

AUDIT_TIER = {"PASS": 0, "WARN": 1, "FAIL": 2}


def rank_candidates(results: Sequence[dict]) -> List[dict]:
    """Strict audit-tier ranking: PASS > WARN > FAIL, then score descending."""
    return sorted(
        results,
        key=lambda r: (
            AUDIT_TIER.get((r.get("audit") or {}).get("overall", "FAIL"), 2),
            -float(r.get("score", 0.0)),
        ),
    )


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
        if q == 0:
            continue
        if c.symbol in qty_map:
            qty_map[c.symbol] = (c, qty_map[c.symbol][1] + q)
        else:
            qty_map[c.symbol] = (c, q)
    return [(c, q) for c, q in qty_map.values() if q != 0]


# =============================================================================
# 1. CUSTOM 3-LEG TERM-SPREAD OPTIMIZER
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
) -> List[dict]:
    """
    Sweeps 3-Leg Term-Spreads (-Short Front / +Wing Front / +Long Back, Calls & Puts)
    across the full Min DTE -> Max DTE surface, including weighted-vega balanced ratios
    (-2 Short Front / +2 Wing Front / +1 Long Back) that remain 100% defined-risk at every expiration.
    """
    exps = list(by_exp.keys())
    results: List[dict] = []
    if len(exps) < 2:
        return results

    # Evenly sample up to 7 front expirations across the chain
    if len(exps) <= 8:
        front_indices = list(range(len(exps) - 1))
    else:
        front_indices = sorted(list(set(int(round(i * (len(exps) - 2) / 6)) for i in range(7))))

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
                ("C", [0.54, 0.45, 0.35], [0.30, 0.20, 0.14], [0.38, 0.28, 0.20]),
                ("P", [-0.54, -0.45, -0.35], [-0.30, -0.20, -0.14], [-0.38, -0.28, -0.20]),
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
                                legs = [
                                    (short_leg, -front_mult),
                                    (wing_leg, front_mult),
                                    (back_leg, back_mult),
                                ]
                                net_wv = abs(sum(c.weighted_vega * q for c, q in legs) * 100.0)
                                if balance_wvega and front_mult == 2 and net_wv > 85.0:
                                    continue

                                prefix = (
                                    f"3-Leg WV-Balanced {right}"
                                    if front_mult == 2
                                    else f"3-Leg {right} Term-Spread"
                                )
                                tag = f"{prefix} ({int(round(f_dte))}d/{int(round(b_dte))}d)"
                                res = evaluate_candidate(
                                    tag,
                                    "custom_3leg",
                                    legs,
                                    spot,
                                    curve,
                                    hold_days,
                                    beta,
                                    max_cap,
                                    rv_iv_ratio=rv_iv_ratio,
                                    robust_policy=robust_policy,
                                )
                                # Directional / long-theta-bleed trades are not flat-T+0 structures
                                if res and abs(res["net_delta"]) <= 15.0 and res["net_theta"] >= -10.0:
                                    results.append(res)

    return rank_candidates(results)[:10]


# =============================================================================
# 2. 3-EXPIRATION FLAT-TENT OPTIMIZER (VEGA-BALANCED)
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
) -> List[dict]:
    """
    Genuine 3-Expiration Flat-Tent Structures (Front T1 + Mid T2 + Far T3),
    explicitly controlling far-month weighted vega so +-2% IV shock span stays low:
      - Variant A: Vega-Hedged 3-Exp Flat-Tent (2x T1 Credit Call Core + T2 Put Diagonal + T3 OTM Call Wing)
      - Variant B: 3-Exp Split-Diagonal Tent (T1 Short Strangle/Straddle + T2 Put Wing + T3 Call Wing)
      - Variant C: 3-Exp BWB-Protected Put Diagonal (T1 Call BWB + T2/T3 Put Diagonal)
      - Variant D: 3-Exp Iron-Core Dual-Calendar Tent (T1 Iron Condor Core + T2 OTM Put + T3 OTM Call)
    """
    exps = list(by_exp.keys())
    results: List[dict] = []
    if len(exps) < 3:
        return results

    n = len(exps)
    t1_indices = sorted(list(set([0, min(1, n - 3), min(2, n - 3), max(0, (n - 3) // 2)])))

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

                # Variant A: Vega-Balanced 3-Exp Flat-Wing (1x or 2x T1 Call Credit Spread offsets T2/T3 vega)
                for c_sd, p_sd, front_q in [(0.50, -0.30, 2), (0.45, -0.28, 2), (0.48, -0.30, 1)]:
                    c1_s = nearest_by_delta(o1, "C", c_sd)
                    c1_l = nearest_by_delta(o1, "C", max(0.12, c_sd - 0.24))
                    p1_s = nearest_by_delta(o1, "P", p_sd)
                    p2_l = nearest_by_delta(o2, "P", p_sd - 0.04)
                    c3_l = nearest_by_delta(o3, "C", 0.22 if front_q == 1 else 0.28)
                    if all([c1_s, c1_l, p1_s, p2_l, c3_l]) and c1_l.strike > c1_s.strike:
                        legs = merge_legs(
                            [
                                (c1_s, -front_q),
                                (c1_l, front_q),
                                (p1_s, -1),
                                (p2_l, 1),
                                (c3_l, 1),
                            ]
                        )
                        v_tag = "WV-Hedged" if front_q == 2 else "Flat-Wing"
                        res = evaluate_candidate(
                            f"3-Exp {v_tag} ({d_lbl})",
                            "triple_exp",
                            legs,
                            spot,
                            curve,
                            hold_days,
                            beta,
                            max_cap,
                            rv_iv_ratio=rv_iv_ratio,
                            robust_policy=robust_policy,
                        )
                        if res:
                            results.append(res)

                # Variant B: 3-Exp Vega-Controlled Iron-Core Tent
                # T1 Iron Condor (-1 C, +1 Wing C, -1 P, +1 Wing P) + T2 Put Diagonal + T3 Call Wing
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
                    legs_ic = merge_legs(
                        [
                            (c1_ic_s, -1),
                            (c1_ic_l, 1),
                            (p1_ic_s, -1),
                            (p1_ic_l, 1),
                            (p2_ic_l, 1),
                            (c3_ic_l, 1),
                        ]
                    )
                    res = evaluate_candidate(
                        f"3-Exp Vega-Balanced Tent ({d_lbl})",
                        "triple_exp",
                        legs_ic,
                        spot,
                        curve,
                        hold_days,
                        beta,
                        max_cap,
                        rv_iv_ratio=rv_iv_ratio,
                        robust_policy=robust_policy,
                    )
                    if res:
                        results.append(res)

                # Variant C: 3-Exp Split-Diagonal
                c1_atm = nearest_by_delta(o1, "C", 0.46)
                p1_atm = nearest_by_delta(o1, "P", -0.46)
                p2_wing = nearest_by_delta(o2, "P", -0.32)
                c3_tail = nearest_by_delta(o3, "C", 0.24)
                if all([c1_atm, p1_atm, p2_wing, c3_tail]):
                    legs_b3 = merge_legs([(c1_atm, -1), (p1_atm, -1), (p2_wing, 1), (c3_tail, 1)])
                    res = evaluate_candidate(
                        f"3-Exp Split-Diagonal ({d_lbl})",
                        "triple_exp",
                        legs_b3,
                        spot,
                        curve,
                        hold_days,
                        beta,
                        max_cap,
                        rv_iv_ratio=rv_iv_ratio,
                        robust_policy=robust_policy,
                    )
                    if res:
                        results.append(res)

                # Variant D: 3-Exp Asymmetric Tiered Flyagonal (T1 Call BWB + T2 Short Put + T3 Long Put)
                c1_low = nearest_by_delta(o1, "C", 0.52)
                c1_mid = nearest_by_delta(o1, "C", 0.34)
                c1_hi = nearest_by_delta(o1, "C", 0.15)
                p2_s = nearest_by_delta(o2, "P", -0.26)
                p3_l = nearest_by_delta(o3, "P", -0.28)
                if (
                    all([c1_low, c1_mid, c1_hi, p2_s, p3_l])
                    and c1_low.strike < c1_mid.strike < c1_hi.strike
                ):
                    legs_c = merge_legs(
                        [(c1_low, 1), (c1_mid, -2), (c1_hi, 1), (p2_s, -1), (p3_l, 1)]
                    )
                    res = evaluate_candidate(
                        f"3-Exp Tiered Flyagonal ({d_lbl})",
                        "triple_exp",
                        legs_c,
                        spot,
                        curve,
                        hold_days,
                        beta,
                        max_cap,
                        rv_iv_ratio=rv_iv_ratio,
                        robust_policy=robust_policy,
                    )
                    if res:
                        results.append(res)

    return rank_candidates(results)[:10]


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
) -> List[dict]:
    """
    Builds:
      1. Classic 5-leg Flyagonals: Call BWB (T1) + Put Diagonal (T1/T2)
      2. Reverse Put-BWB Flyagonals: Put BWB (T1) + Call Diagonal (T1/T2)
      3. True Non-Overlapping 6-to-8 Leg Flydagonals:
         T1 ATM Iron Butterfly (-ATM C, -ATM P, +Inner Wing C, +Inner Wing P)
         + Outer OTM Call Diagonal (-Outer T1 C / +Outer T2 C)
         + Outer OTM Put Diagonal (-Outer T1 P / +Outer T2 P)
         with explicit strike exclusion so wings never cancel the short diagonals!
      4. Clean 4-leg Double Diagonals (labeled accurately as `Double Diagonal`).
    """
    exps = list(by_exp.keys())
    results: List[dict] = []
    if len(exps) < 2:
        return results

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
                    legs = merge_legs(
                        [(c_low, 1), (c_mid, -2), (c_hi, 1), (p_short, -1), (p_long, 1)]
                    )
                    res = evaluate_candidate(
                        f"Flyagonal ({d_lbl})",
                        "flyagonal",
                        legs,
                        spot,
                        curve,
                        hold_days,
                        beta,
                        max_cap,
                        rv_iv_ratio=rv_iv_ratio,
                        robust_policy=robust_policy,
                    )
                    if res:
                        results.append(res)

            # 2. True Non-Overlapping 8-Leg Flydagonal
            c_atm = nearest_by_delta(o1, "C", 0.50)
            p_atm = nearest_by_strike(o1, "P", c_atm.strike) if c_atm else None
            if c_atm and p_atm:
                # Inner Iron-Fly wings (~0.30 delta) distinct from ATM
                c_wing = nearest_by_delta(
                    [o for o in o1 if o.strike > c_atm.strike], "C", 0.32
                )
                p_wing = nearest_by_delta(
                    [o for o in o1 if o.strike < p_atm.strike], "P", -0.32
                )
                if c_wing and p_wing:
                    # Outer short diagonal legs (~0.18 delta) strictly outside the Iron-Fly wings!
                    c_diag_s = nearest_by_delta(
                        [o for o in o1 if o.strike > c_wing.strike], "C", 0.18
                    )
                    p_diag_s = nearest_by_delta(
                        [o for o in o1 if o.strike < p_wing.strike], "P", -0.18
                    )
                    c_diag_l = (
                        nearest_by_strike(o2, "C", c_diag_s.strike) if c_diag_s else None
                    )
                    p_diag_l = (
                        nearest_by_strike(o2, "P", p_diag_s.strike) if p_diag_s else None
                    )
                    if all([c_diag_s, p_diag_s, c_diag_l, p_diag_l]):
                        legs_8 = merge_legs(
                            [
                                (c_atm, -1),
                                (p_atm, -1),
                                (c_wing, 1),
                                (p_wing, 1),
                                (c_diag_s, -1),
                                (c_diag_l, 1),
                                (p_diag_s, -1),
                                (p_diag_l, 1),
                            ]
                        )
                        lbl = _classify_fly_structure(legs_8, d1, d2)
                        res = evaluate_candidate(
                            lbl,
                            "flyagonal",
                            legs_8,
                            spot,
                            curve,
                            hold_days,
                            beta,
                            max_cap,
                            rv_iv_ratio=rv_iv_ratio,
                            robust_policy=robust_policy,
                        )
                        if res:
                            results.append(res)

            # 3. Clean 4-Leg Double Diagonal (accurately labeled!)
            c_dd_s = nearest_by_delta(o1, "C", 0.36)
            p_dd_s = nearest_by_delta(o1, "P", -0.36)
            c_dd_l = nearest_by_delta(o2, "C", 0.30)
            p_dd_l = nearest_by_delta(o2, "P", -0.30)
            if all([c_dd_s, p_dd_s, c_dd_l, p_dd_l]):
                legs_dd = merge_legs([(c_dd_s, -1), (p_dd_s, -1), (c_dd_l, 1), (p_dd_l, 1)])
                lbl = _classify_fly_structure(legs_dd, d1, d2)
                res = evaluate_candidate(
                    lbl,
                    "flyagonal",
                    legs_dd,
                    spot,
                    curve,
                    hold_days,
                    beta,
                    max_cap,
                    rv_iv_ratio=rv_iv_ratio,
                    robust_policy=robust_policy,
                )
                if res:
                    results.append(res)

    return rank_candidates(results)[:10]


# =============================================================================
# 4. FIXED MILP COMBINATORIAL DISCOVERY ENGINE (100% CUMULATIVE DEFINED RISK)
# =============================================================================

def search_milp_structures(
    by_exp: Dict[str, List[OptionContract]],
    spot: float,
    curve: ForwardCurve,
    hold_days: float,
    beta: float,
    max_cap: float,
    rv_iv_ratio: float = 1.0,
    robust_policy: str = "iv_robust",
) -> List[dict]:
    """
    Free-Form Mixed-Integer Linear Programming (MILP) Discovery Engine.
    Enforces exact cumulative per-expiration defined-risk constraints:
      For EVERY expiration E_k in sorted(chosen_exps):
        sum_{i: exp_i >= E_k, right_i == 'C'} (q^+_i - q^-_i) >= 0
        sum_{i: exp_i >= E_k, right_i == 'P'} (q^+_i - q^-_i) >= 0
    Plus Weighted-Vega bounds and linearized +-2% IV-shock span penalty.
    """
    exps = list(by_exp.keys())
    if not exps:
        return []

    # Build diverse expiration sets across full DTE range
    exp_sets: List[List[str]] = []
    # Prefer front expiration >= max(2.0, hold_days) so front legs stay active at target evaluation horizon
    viable_exps = [e for e in exps if by_exp[e][0].dte >= max(2.0, hold_days)] or exps
    if len(viable_exps) >= 3:
        exp_sets.append([viable_exps[0], viable_exps[len(viable_exps) // 2], viable_exps[-1]])
    else:
        exp_sets.append(viable_exps)

    discovered: List[dict] = []
    seen_sigs = set()

    target_call_deltas = [0.54, 0.48, 0.40, 0.32, 0.24, 0.16, 0.10]
    target_put_deltas = [-0.54, -0.48, -0.40, -0.32, -0.24, -0.16, -0.10]

    for set_idx, chosen_exps in enumerate(exp_sets):
        chosen_exps_sorted = sorted(chosen_exps, key=lambda e: (by_exp[e][0].dte, e))
        pool: List[OptionContract] = []
        seen_syms = set()

        for e in chosen_exps_sorted:
            opts = by_exp[e]
            for td in target_call_deltas:
                c = nearest_by_delta(opts, "C", td)
                if c and c.symbol not in seen_syms:
                    seen_syms.add(c.symbol)
                    pool.append(c)
            for td in target_put_deltas:
                p = nearest_by_delta(opts, "P", td)
                if p and p.symbol not in seen_syms:
                    seen_syms.add(p.symbol)
                    pool.append(p)

        N = len(pool)
        if N < 6:
            continue

        front_dte = min(c.dte for c in pool)
        eval_days = min(max(hold_days, 0.05), front_dte)

        atm_c = min(pool, key=lambda c: abs(c.strike - spot))
        sigma_ref = max(0.10, min(0.65, atm_c.iv))
        T_eval = max(eval_days, 0.25) / 365.0
        sd_move = spot * sigma_ref * math.sqrt(T_eval)

        K_scen = 25
        S_scen = np.linspace(max(1.0, spot - 2.2 * sd_move), spot + 2.2 * sd_move, K_scen)
        z = (np.log(S_scen / spot) + 0.5 * sigma_ref * sigma_ref * T_eval) / (
            sigma_ref * math.sqrt(T_eval)
        )
        probs = norm_pdf(z) / S_scen
        probs /= np.sum(probs)

        M_buy = np.zeros((K_scen, N))
        M_sell = np.zeros((K_scen, N))
        iv_shock_diff_per_unit = np.zeros(N)
        rel_move = (S_scen - spot) / spot
        r = curve.risk_free_rate

        S_atm_arr = np.array([spot], dtype=float)
        front_pool = min(pool, key=lambda c: c.dte)
        front_atm_iv = (
            curve.by_exp[front_pool.expiration].atm_iv
            if front_pool.expiration in curve.by_exp
            else front_pool.iv
        )
        for i, c in enumerate(pool):
            rem_dte = max(c.dte - eval_days, 0.0)
            rem_T = rem_dte / 365.0
            F_scen = curve.project_forward(c.expiration, S_scen, eval_days)
            # Arbitrage-free neutral surface: spot_vol_beta = 0.0 inside the optimizer so the
            # solver cannot manufacture fake win rates by exploiting the spot-vol assumption.
            # Beta is applied only afterwards as a stress test in evaluate_candidate().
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
            sig_vec = np.full(K_scen, float(np.clip(base_iv, 0.03, 2.0)))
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

            # ATM +-2% parallel IV shock sensitivity for linear epigraph penalty
            F_atm = curve.project_forward(c.expiration, S_atm_arr, eval_days)
            is_c1 = np.array([c.right == "C"], dtype=bool)
            p_up = black76_price_vec(
                F_atm,
                np.array([c.strike]),
                np.array([rem_T]),
                np.array([min(2.0, c.iv + 0.02)]),
                is_c1,
                r,
            )[0]
            p_dn = black76_price_vec(
                F_atm,
                np.array([c.strike]),
                np.array([rem_T]),
                np.array([max(0.02, c.iv - 0.02)]),
                is_c1,
                r,
            )[0]
            iv_shock_diff_per_unit[i] = (p_up - p_dn) * 100.0

        # Variables:
        #   q_plus[0..N-1]      in {0, 1, 2}
        #   q_minus[0..N-1]     in {0, 1, 2}
        #   z_buy[0..N-1]       in {0, 1}
        #   z_sell[0..N-1]      in {0, 1}  (with z_buy + z_sell <= 1 so qp & qm NEVER self-cancel!)
        #   u_shortfall[0..K-1] >= 0
        #   L_max               >= 0
        #   V_shock             >= 0  (|Portfolio PnL(+2% IV) - PnL(-2% IV)| at ATM)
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
        ub[idx_qp] = 2.0
        ub[idx_qm] = 2.0
        ub[idx_zb] = 1.0
        ub[idx_zs] = 1.0
        if max_cap > 0:
            ub[idx_L] = max_cap

        # Scale-invariant Greek units (works identically on $30 stocks, $704 SPY, and $7,040 SPX)
        atm_wv_unit = max((abs(c.weighted_vega) for c in pool), default=0.5)
        max_gam_unit = max((abs(c.gamma) for c in pool), default=0.03)

        profiles = [
            ("Flat-Core Vol-Agnostic", 4.6, 0.24, 0.55 * atm_wv_unit, 0.45, 5, False),
            ("Downside-IV Shield", 3.5, 0.16, 0.90 * atm_wv_unit, 0.25, 6, False),
            ("Ultra-Wide", 5.8, 0.28, 0.65 * atm_wv_unit, 0.40, 6, True),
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

            # 1. Exact mutual exclusion & exact support indicator:
            #    z_buy <= q_plus <= 2 * z_buy,  z_sell <= q_minus <= 2 * z_sell,  z_buy + z_sell <= 1
            for i in range(N):
                r_bu = np.zeros(n_vars)
                r_bu[i], r_bu[2 * N + i] = 1.0, -2.0
                r_bl = np.zeros(n_vars)
                r_bl[i], r_bl[2 * N + i] = 1.0, -1.0

                r_su = np.zeros(n_vars)
                r_su[N + i], r_su[3 * N + i] = 1.0, -2.0
                r_sl = np.zeros(n_vars)
                r_sl[N + i], r_sl[3 * N + i] = 1.0, -1.0

                r_mx = np.zeros(n_vars)
                r_mx[2 * N + i], r_mx[3 * N + i] = 1.0, 1.0

                rows.extend([r_bu, r_bl, r_su, r_sl, r_mx])
                row_lb.extend([-np.inf, 0.0, -np.inf, 0.0, -np.inf])
                row_ub.extend([0.0, np.inf, 0.0, np.inf, 1.0])

            # 2. Active legs between 3 and max_legs
            r_legs = np.zeros(n_vars)
            r_legs[idx_zb] = 1.0
            r_legs[idx_zs] = 1.0
            rows.append(r_legs)
            row_lb.append(3.0)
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

            # 4. MANDATORY PER-EXPIRATION CUMULATIVE DEFINED-RISK CONSTRAINTS:
            # For EVERY expiration E_k in chosen_exps_sorted:
            #   sum_{exp_i >= E_k, right == 'C'} (qp_i - qm_i) >= 0
            #   sum_{exp_i >= E_k, right == 'P'} (qp_i - qm_i) >= 0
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

            # 5. Multi-expiration diversity:
            #    - Ultra-Wide forces all 3 expirations
            #    - Other profiles require >= 2 distinct expirations (front + at least one back exp)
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

            # 6. Portfolio Greek envelopes: Delta, Gamma, Positive Theta, Weighted-Vega cap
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
            rows.extend([r_del, r_gam, r_tht, r_wvg])
            # Net delta tightened to +-0.10 per-share (+-10 share deltas) so directional
            # trades cannot masquerade as neutral flat-T+0 structures.
            row_lb.extend([-0.10, -gam_lim, 0.002, -wvega_lim])
            row_ub.extend([0.10, gam_lim, np.inf, wvega_lim])

            # Diversity cuts: force each profile to select at least 2 different contracts from prior solutions
            for sup in prior_supports:
                if len(sup) >= 2:
                    r_cut = np.zeros(n_vars)
                    for idx_used in sup:
                        r_cut[2 * N + idx_used] = 1.0
                        r_cut[3 * N + idx_used] = 1.0
                    rows.append(r_cut)
                    row_lb.append(-np.inf)
                    row_ub.append(float(max(1, len(sup) - 2)))

            # 7. Linearized +-2% IV-shock span epigraph: -V_shock <= sum(dV_i * q_i) <= V_shock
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

            # 9. Optional net debit cap
            if max_cap > 0:
                r_deb = np.zeros(n_vars)
                for i, c in enumerate(pool):
                    r_deb[i] = c.mid * 100.0
                    r_deb[N + i] = -c.mid * 100.0
                rows.append(r_deb)
                row_lb.append(-np.inf)
                row_ub.append(max_cap)

            A = np.vstack(rows)
            constraints = LinearConstraint(A, row_lb, row_ub)

            sol = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=constraints,
                options={"time_limit": 0.9, "mip_rel_gap": 0.025},
            )

            if sol.x is not None:
                qp = np.round(sol.x[idx_qp]).astype(int)
                qm = np.round(sol.x[idx_qm]).astype(int)
                net_q = qp - qm
                active_indices = [i for i in range(N) if net_q[i] != 0]
                legs = [(pool[i], int(net_q[i])) for i in active_indices]
                if len(legs) >= 2:
                    prior_supports.append(active_indices)
                    sig_key = tuple(sorted((c.symbol, q) for c, q in legs))
                    if sig_key not in seen_sigs:
                        seen_sigs.add(sig_key)
                        dtes_u = sorted(list({int(round(c.dte)) for c, _ in legs}))
                        d_lbl = "/".join(f"{d}d" for d in dtes_u)
                        n_exps_used = len({c.expiration for c, _ in legs})
                        ev_cand = evaluate_candidate(
                            f"MILP {n_exps_used}-Exp {prof_name} ({d_lbl})",
                            "milp",
                            legs,
                            spot,
                            curve,
                            hold_days,
                            beta,
                            max_cap,
                            rv_iv_ratio=rv_iv_ratio,
                            robust_policy=robust_policy,
                        )
                        if ev_cand:
                            discovered.append(ev_cand)

    return rank_candidates(discovered)
