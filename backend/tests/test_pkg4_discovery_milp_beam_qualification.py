"""
Package 4 regression tests:
  - F25 / D2: MILP alignment with Stage-2 beta/base_iv/rv_iv_ratio, 2-leg & max_leg_qty support,
              long_vol_convexity negative-theta allowance, and strict max_accepted_mip_gap gating
  - F26:      search_custom_3leg mode-aware theta prefilter for long_vol_convexity
  - F27:      search_zero_vega_convexity explicit Stage-2 Volga & W-Vega threshold enforcement
  - F28 / D3: Beam search round-robin seed coverage + cross-process deterministic SHA-256 IDs
  - F29 / D1: Strict QUALIFIED vs WARN vs REJECTED contract & qualified_only scan option
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from backend import optimizers
from backend.optimizers import (
    enrich_and_classify_candidate,
    group_by_exp,
    new_search_diagnostics,
    run_discovery_scan,
    run_local_perturbation_beam_search,
    search_custom_3leg,
    search_milp_structures,
    search_zero_vega_convexity,
)
from backend.tastytrade_feed import generate_synthetic_chain


def _spy_chain():
    spot, curve, contracts = generate_synthetic_chain("SPY", min_dte=0, max_dte=45, term_regime="normal")
    return spot, curve, contracts, group_by_exp(contracts)


def test_f25_d2_milp_gap_gate_rejects_high_gap_incumbents(monkeypatch):
    """High-gap TIME_LIMIT incumbents must NOT be promoted; diagnostics must record rejected_gap."""
    spot, curve, _, by_exp = _spy_chain()

    def fake_milp(*args, **kwargs):
        c_vec = kwargs["c"]
        n_vars = len(c_vec)
        # Return a dummy feasible vector with huge mip_gap = 0.85 and status=1 (TIME_LIMIT)
        x = np.zeros(n_vars)
        x[0] = 1.0
        x[1] = 1.0
        return SimpleNamespace(status=1, x=x, mip_gap=0.85, fun=-10.0)

    monkeypatch.setattr(optimizers, "milp", fake_milp)
    diag = new_search_diagnostics(len(by_exp))
    cands = search_milp_structures(
        by_exp,
        spot,
        curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.75,
        diagnostics=diag,
        max_accepted_mip_gap=0.05,
    )
    assert cands == []
    ms = diag["milp_summary"]
    assert ms["runs"] > 0
    assert ms["accepted"] == 0
    assert ms["rejected_gap"] == ms["runs"]
    assert ms["is_surrogate_relaxation"] is True
    assert diag["pruned_counts"]["milp_gap_exceeded"] == ms["runs"]
    assert all(entry["accepted"] is False and entry["is_surrogate_relaxation"] is True for entry in diag["milp_status"])


def test_f25_d2_milp_real_solve_converges_and_respects_qty_and_long_vol():
    """Real HiGHS MILP solve converges on synthetic SPY, produces QUALIFIED trades at rv=0.75, and honors max_leg_qty & long_vol."""
    spot, curve, _, by_exp = _spy_chain()
    diag = new_search_diagnostics(len(by_exp))
    cands = search_milp_structures(
        by_exp,
        spot,
        curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.75,
        diagnostics=diag,
        max_accepted_mip_gap=0.05,
        time_limit_sec=1.5,
    )
    ms = diag["milp_summary"]
    assert ms["optimal"] >= 2, f"Expected >=2 OPTIMAL MILP windows, got {ms}"
    assert ms["accepted"] >= 2
    assert any(c["eligibility"] == "QUALIFIED" for c in cands), f"Expected QUALIFIED MILP candidate at rv=0.75, got {[c['eligibility'] for c in cands]}"

    # Inspect LP constraints passed to scipy.optimize.milp for max_leg_qty=6, min_legs=2, and long_vol theta floor
    captured = []
    orig_milp = optimizers.milp

    def spy_milp(*args, **kwargs):
        captured.append((kwargs["bounds"], kwargs["constraints"]))
        # Return infeasible immediately so this check runs in milliseconds
        return SimpleNamespace(status=2, x=None, mip_gap=None, fun=None)

    try:
        optimizers.milp = spy_milp
        search_milp_structures(
            by_exp,
            spot,
            curve,
            hold_days=5.0,
            beta=-1.0,
            max_cap=0.0,
            rv_iv_ratio=0.85,
            robust_policy="long_vol_convexity",
            rank_mode="long_vol_convexity",
            max_leg_qty=6,
        )
    finally:
        optimizers.milp = orig_milp

    assert len(captured) > 0
    b0, lc0 = captured[0]
    # q_p upper bound must reflect max_leg_qty=6 (not clamped to 3)
    assert float(b0.ub[0]) == 6.0
    # Active legs row lower bound must allow 2-leg structures
    assert 2.0 in [float(x) for x in lc0.lb]
    # Long-vol mode must relax theta lower bound below 0 (negative theta allowed)
    assert any(float(x) <= -0.25 for x in lc0.lb if np.isfinite(x))


def test_f26_custom_3leg_mode_aware_theta_prefilter():
    """search_custom_3leg relaxes theta prefilter in long_vol_convexity mode relative to iv_robust."""
    spot, curve, _, by_exp = _spy_chain()
    diag_norm = new_search_diagnostics(len(by_exp))
    diag_lv = new_search_diagnostics(len(by_exp))

    search_custom_3leg(
        by_exp, spot, curve, hold_days=5.0, beta=-1.0, max_cap=0.0,
        rv_iv_ratio=0.75, robust_policy="iv_robust", rank_mode="balanced", diagnostics=diag_norm,
    )
    search_custom_3leg(
        by_exp, spot, curve, hold_days=5.0, beta=-1.0, max_cap=0.0,
        rv_iv_ratio=0.75, robust_policy="long_vol_convexity", rank_mode="long_vol_convexity", diagnostics=diag_lv,
    )

    # Relaxed theta floor (-65 vs -10) should prune strictly fewer or equal candidates on theta
    assert diag_lv["pruned_counts"]["theta_pre_filter"] <= diag_norm["pruned_counts"]["theta_pre_filter"]


def test_f27_zero_vega_convexity_enforces_stage2_volga_and_wvega_thresholds():
    """Every structure emitted by search_zero_vega_convexity must pass explicit Stage-2 Volga and W-Vega limits."""
    spot, curve, _, by_exp = _spy_chain()
    diag = new_search_diagnostics(len(by_exp))
    max_wvega_pct_cap = 1.5
    min_volga = 0.05

    cands = search_zero_vega_convexity(
        by_exp,
        spot,
        curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.75,
        diagnostics=diag,
        min_volga=min_volga,
        max_wvega_pct_cap=max_wvega_pct_cap,
    )
    assert len(cands) > 0
    for c in cands:
        cap = max(float(c["capital"]), 50.0)
        wvega_lim = max(15.0, (max_wvega_pct_cap / 100.0) * cap)
        assert float(c["net_volga"]) > min_volga, f"ZV candidate {c['name']} failed Volga > {min_volga}: {c['net_volga']}"
        assert abs(float(c["net_wvega"])) <= wvega_lim + 1e-6, f"ZV candidate {c['name']} failed |W-Vega| <= {wvega_lim}: {c['net_wvega']}"

    # With an impossibly high min_volga, all candidates must be filtered and counted in zv_vomma_threshold
    diag_strict = new_search_diagnostics(len(by_exp))
    strict_cands = search_zero_vega_convexity(
        by_exp,
        spot,
        curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.75,
        diagnostics=diag_strict,
        min_volga=1e6,
    )
    assert strict_cands == []
    assert diag_strict["rejected_by_reason"]["zv_vomma_threshold"] > 0


def test_f28_d3_beam_search_round_robin_and_cross_process_deterministic_ids():
    """Beam search must visit all seeds round-robin (no starvation) and candidate IDs must be PYTHONHASHSEED-invariant."""
    spot, curve, _, by_exp = _spy_chain()
    # Gather >= 6 seeds without beam search
    seeds, _ = run_discovery_scan(
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        mode="zero_vega_convexity",
        rv_iv_ratio=0.75,
        enable_beam_search=False,
    )
    assert len(seeds) >= 5
    top6 = seeds[:6]
    diag = new_search_diagnostics(len(by_exp))
    run_local_perturbation_beam_search(
        seeds=top6,
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.75,
        diagnostics=diag,
        max_neighbors=12,
    )
    ps = diag["perturbation_stats"]
    assert ps["seeds_visited"] >= min(5, len(top6)), f"Later seeds were starved: {ps}"
    counts = list(ps["per_seed_evaluated"].values())
    assert max(counts) - min(counts) <= 2, f"Unfair seed budget allocation: {ps['per_seed_evaluated']}"

    # Cross-subprocess deterministic SHA-256 ID check across different PYTHONHASHSEED values
    snippet = (
        "from backend.tastytrade_feed import generate_synthetic_chain; "
        "from backend.optimizers import group_by_exp, search_zero_vega_convexity; "
        "s, cv, cs = generate_synthetic_chain('SPY', min_dte=0, max_dte=45, term_regime='normal'); "
        "out = search_zero_vega_convexity(group_by_exp(cs), s, cv, hold_days=5.0, beta=-1.0, max_cap=0.0, rv_iv_ratio=0.75); "
        "print(','.join(c['id'] for c in out[:5]))"
    )
    ids_by_seed = []
    for hseed in ("11", "987654"):
        env = dict(os.environ, PYTHONHASHSEED=hseed)
        res = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        ids_by_seed.append(res.stdout.strip())
    assert ids_by_seed[0] != ""
    assert ids_by_seed[0] == ids_by_seed[1], f"Non-deterministic IDs across PYTHONHASHSEED: {ids_by_seed}"


def test_f29_d1_strict_qualification_and_qualified_only_filter():
    """QUALIFIED requires PASS audit + positive EV + symmetric buffer >= threshold + neutral delta; WARN is strictly separate."""
    # Synthetic unit checks on enrich_and_classify_candidate
    base_pass = {
        "capital": 1000.0,
        "net_delta": 1.0,
        "pnl_atm": 25.0,
        "symmetric_atm_buffer_pct": 2.5,
        "robust_atm_buffer_pct": 2.1,
        "physical_ev": 30.0,
        "net_volga": 0.5,
        "net_vanna": 0.1,
        "net_wvega": 2.0,
        "scenarios": [],
        "audit": {"overall": "PASS", "gates": []},
    }
    assert enrich_and_classify_candidate(dict(base_pass), delta_limit=5.0, min_sym_buffer_pct=2.0)["eligibility"] == "QUALIFIED"

    # Narrow symmetric buffer with PASS audit must be WARN, NEVER QUALIFIED
    narrow = dict(base_pass, symmetric_atm_buffer_pct=1.4)
    out_narrow = enrich_and_classify_candidate(narrow, delta_limit=5.0, min_sym_buffer_pct=2.0)
    assert out_narrow["eligibility"] == "WARN"
    assert "narrow_sym_buffer" in out_narrow["rejection_reasons"]

    # Negative physical EV with PASS audit must be REJECTED, NEVER QUALIFIED
    neg_ev = dict(base_pass, physical_ev=-5.0)
    out_neg = enrich_and_classify_candidate(neg_ev, delta_limit=5.0, min_sym_buffer_pct=2.0)
    assert out_neg["eligibility"] == "REJECTED"
    assert "negative_ev" in out_neg["rejection_reasons"]

    # WARN audit with good metrics must be WARN, NEVER QUALIFIED
    warn_audit = dict(base_pass, audit={"overall": "WARN", "gates": []})
    assert enrich_and_classify_candidate(warn_audit, delta_limit=5.0, min_sym_buffer_pct=2.0)["eligibility"] == "WARN"

    # End-to-end discovery scan with qualified_only=True at rv_iv_ratio=0.75, hold_days=5.0
    spot, curve, _, by_exp = _spy_chain()
    q_cands, q_diag = run_discovery_scan(
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=5.0,
        beta=-1.0,
        max_cap=0.0,
        mode="all",
        rv_iv_ratio=0.75,
        qualified_only=True,
    )
    assert len(q_cands) >= 2, f"Expected genuine QUALIFIED structures at rv=0.75, hold=5d, got {len(q_cands)}"
    for c in q_cands:
        assert c["eligibility"] == "QUALIFIED"
        assert c["audit"]["overall"] == "PASS"
        assert float(c["physical_ev"]) > 0.0
        assert float(c["symmetric_atm_buffer_pct"]) >= 2.0 - 1e-9
    assert q_diag["eligibility_counts"]["warn"] == 0
    assert q_diag["eligibility_counts"]["rejected"] == 0
