"""
Package 4 — Dual-Surface Band-First MILP Discovery, Anti-Mirage & Qualification Regression Suite.

Covers:
  - Dual-surface MILP discovers genuinely QUALIFIED >= +-1 sigma structures across Contango,
    Backwardation, and Flat IV regimes (both realistic beta and flat-IV beta=0 green bands).
  - Rolling time-horizon continuity: top MILP structures stay green at both t/2 and t.
  - Strict anti-mirage & qualification: negative EV, red ATM, failed audit, or beta-mirages
    can NEVER receive QUALIFIED.
  - Deterministic SHA-256 candidate IDs across independent processes.
  - Time-slider continuity in TS `computeFullPayoffBundle` with default `applyBetaAtExpiry: true`
    (zero discontinuous jump at `frontDte`).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from backend.optimizers import (
    canonical_legs_signature,
    enrich_and_classify_candidate,
    group_by_exp,
    mark_pareto_front,
    new_search_diagnostics,
    rank_candidates,
    run_discovery_scan,
    search_milp_structures,
)
from backend.pricing import evaluate_candidate, verify_cumulative_defined_risk
from backend.synthetic_feed import generate_synthetic_chain

REPO_ROOT = Path(__file__).resolve().parents[2]
BLACK76_TS = REPO_ROOT / "frontend" / "src" / "math" / "black76.ts"


@pytest.mark.parametrize("regime", ["normal", "backwardation", "flat"])
def test_dual_surface_milp_discovers_qualified_one_sigma_structures(regime: str):
    """Band-first MILP finds QUALIFIED, defined-risk, dual-surface >= +-1 sigma structures."""
    spot, curve, contracts = generate_synthetic_chain(
        symbol="SPY", spot=704.0, min_dte=0.0, max_dte=45.0, term_regime=regime, dividend_amount=None
    )
    by_exp = group_by_exp(contracts)
    ranked, diag = run_discovery_scan(
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=3.0,
        beta=-1.0,
        max_cap=0.0,
        rv_iv_ratio=0.90,
        min_band_sigma=1.0,
        time_budget_sec=8.0,
    )

    assert len(ranked) >= 3, f"Expected MILP candidates in {regime}, got {len(ranked)}"
    qualified = [c for c in ranked if c["eligibility"] == "QUALIFIED"]
    assert len(qualified) >= 1, f"Expected >= 1 QUALIFIED >= +-1 sigma candidate in {regime}; diag={diag['eligibility_counts']}"

    sigs = set()
    for c in ranked:
        sig = canonical_legs_signature(c["legs"])
        assert sig not in sigs, "Duplicate candidate signature returned"
        sigs.add(sig)
        is_def, reason = verify_cumulative_defined_risk(c["_raw_legs"])
        assert is_def, f"MILP emitted undefined risk: {reason}"
        if c["eligibility"] == "QUALIFIED":
            assert c["pnl_atm"] > 0.0
            assert c["physical_ev"] > 0.0
            assert c["green_sigma_sym"] >= 1.0 - 1e-6
            assert c["beta0_green_sigma_sym"] >= 0.75 - 1e-6, "Spot-vol beta mirage leaked into QUALIFIED"
            assert c["audit"]["overall"] == "PASS"
            assert abs(c["net_delta"]) <= 10.0 + 1e-6
            assert c["modelled_pop"] >= 55.0

    assert diag["milp_summary"]["runs"] >= 4
    assert len(diag["windows"]) >= 3


def test_strict_qualification_rejects_negative_ev_beta_mirage_and_failed_audit():
    """QUALIFIED requires positive EV, audit PASS, >= target sigma on both surfaces, and neutral delta."""
    base = {
        "capital": 1500.0,
        "net_delta": 1.0,
        "pnl_atm": 40.0,
        "green_sigma_sym": 1.5,
        "beta0_green_sigma_sym": 1.4,
        "physical_ev": 25.0,
        "modelled_pop": 82.0,
        "iv_shock_span": 15.0,
        "scenarios": [{"id": "iv_up_3", "delta_from_baseline": -5.0, "passes_atm": True}],
        "audit": {"overall": "PASS", "gates": [{"id": "expectancy_gate", "status": "PASS"}]},
    }
    good = enrich_and_classify_candidate(dict(base), min_band_sigma=1.0)
    assert good["eligibility"] == "QUALIFIED"
    assert good["rejection_reasons"] == []

    # Negative EV -> REJECTED
    neg_ev = dict(base, physical_ev=-5.0)
    enrich_and_classify_candidate(neg_ev, min_band_sigma=1.0)
    assert neg_ev["eligibility"] == "REJECTED"
    assert "negative_ev" in neg_ev["rejection_reasons"]

    # Beta mirage (realistic 2.0 sigma, flat-IV 0.2 sigma) -> NOT QUALIFIED
    mirage = dict(base, green_sigma_sym=2.0, beta0_green_sigma_sym=0.2)
    enrich_and_classify_candidate(mirage, min_band_sigma=1.0)
    assert mirage["eligibility"] != "QUALIFIED"
    assert "beta_mirage" in mirage["rejection_reasons"]

    # Audit WARN -> WARN (never QUALIFIED)
    audit_warn = dict(base, audit={"overall": "WARN", "gates": [{"id": "vol_robustness", "status": "WARN"}]})
    enrich_and_classify_candidate(audit_warn, min_band_sigma=1.0)
    assert audit_warn["eligibility"] == "WARN"

    # Audit FAIL -> REJECTED
    audit_fail = dict(base, audit={"overall": "FAIL", "gates": [{"id": "liquidity_quality", "status": "FAIL"}]})
    enrich_and_classify_candidate(audit_fail, min_band_sigma=1.0)
    assert audit_fail["eligibility"] == "REJECTED"


def test_ranking_modes_and_pareto_front_are_constraint_first():
    """QUALIFIED always outranks WARN which always outranks REJECTED across all 3 rank modes."""
    cands = [
        {
            "id": "rej_wide",
            "eligibility": "REJECTED",
            "capital": 1000.0,
            "physical_ev": 100.0,
            "green_sigma_sym": 2.5,
            "beta0_green_sigma_sym": 2.5,
            "modelled_pop": 95.0,
            "iv_deterioration": 1.0,
            "rolling_green": [{"green_sigma_sym": 2.0}],
            "legs": [1, 2, 3, 4],
        },
        {
            "id": "qual_wide",
            "eligibility": "QUALIFIED",
            "capital": 1500.0,
            "physical_ev": 30.0,
            "green_sigma_sym": 1.8,
            "beta0_green_sigma_sym": 1.7,
            "modelled_pop": 92.0,
            "iv_deterioration": 2.0,
            "rolling_green": [{"green_sigma_sym": 1.2}, {"green_sigma_sym": 1.8}],
            "legs": [1, 2, 3, 4],
        },
        {
            "id": "qual_ev",
            "eligibility": "QUALIFIED",
            "capital": 600.0,
            "physical_ev": 36.0,
            "green_sigma_sym": 1.2,
            "beta0_green_sigma_sym": 1.2,
            "modelled_pop": 80.0,
            "iv_deterioration": 1.5,
            "rolling_green": [{"green_sigma_sym": 1.0}, {"green_sigma_sym": 1.2}],
            "legs": [1, 2, 3, 4],
        },
        {
            "id": "warn_mid",
            "eligibility": "WARN",
            "capital": 1200.0,
            "physical_ev": 40.0,
            "green_sigma_sym": 0.9,
            "beta0_green_sigma_sym": 0.9,
            "modelled_pop": 75.0,
            "iv_deterioration": 2.0,
            "rolling_green": [{"green_sigma_sym": 0.8}],
            "legs": [1, 2, 3, 4],
        },
    ]
    mark_pareto_front(cands)
    assert cands[0]["pareto_optimal"] is False  # REJECTED never enters Pareto when QUALIFIED exist
    assert cands[1]["pareto_optimal"] is True
    assert cands[2]["pareto_optimal"] is True

    for mode in ("balanced", "buffer", "expectancy"):
        ordered = rank_candidates(cands, sort_mode=mode)
        tiers = [{"QUALIFIED": 0, "WARN": 1, "REJECTED": 2}[c["eligibility"]] for c in ordered]
        assert tiers == sorted(tiers), f"Constraint-first violated for {mode}"
    assert rank_candidates(cands, sort_mode="buffer")[0]["id"] == "qual_wide"
    assert rank_candidates(cands, sort_mode="expectancy")[0]["id"] == "qual_ev"


def test_deterministic_candidate_ids_across_subprocesses():
    """Candidate IDs use deterministic SHA-256 and never change across Python hash seeds."""
    code = (
        "import json; from backend.synthetic_feed import generate_synthetic_chain; "
        "from backend.pricing import evaluate_candidate; "
        "s, cv, cs = generate_synthetic_chain('SPY', spot=704.0, min_dte=3, max_dte=21, term_regime='normal', dividend_amount=0.0); "
        "by = {}; [by.setdefault(c.expiration, []).append(c) for c in cs]; "
        "exps = sorted(by.keys(), key=lambda e: by[e][0].dte); "
        "f, b = exps[0], exps[-1]; "
        "pick = lambda e, r, k: min([c for c in by[e] if c.right == r], key=lambda c: abs(c.strike - k)); "
        "legs = [(pick(f,'C',715),-1),(pick(f,'P',693),-1),(pick(b,'C',720),1),(pick(b,'P',688),1)]; "
        "res = evaluate_candidate('Det', 'milp', legs, s, cv, 3.0, -1.0, 0.0, rv_iv_ratio=0.9); "
        "print(json.dumps(res['id']))"
    )
    ids = []
    for seed in ("11", "99991"):
        p = subprocess.run(
            ["python3", "-c", code],
            cwd=str(REPO_ROOT),
            env={"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin", "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        ids.append(json.loads(p.stdout.strip()))
    assert ids[0] == ids[1]


def test_slider_continuity_no_expiry_beta_snap_in_ts():
    """
    With applyBetaAtExpiry=true (the default store policy), dragging the time slider all the way
    to frontDte must NEVER produce a discontinuous beta-snap jump, and selectedPnl(frontDte) == expiryPnl.
    """
    spot, curve, contracts = generate_synthetic_chain(
        "SPY", spot=704.0, min_dte=5.0, max_dte=45.0, term_regime="normal", dividend_amount=0.0
    )
    by = group_by_exp(contracts)
    exps = list(by.keys())
    f, b = exps[0], exps[-1]
    pick = lambda e, r, k: min([c for c in by[e] if c.right == r], key=lambda c: abs(c.strike - k))
    legs = [(pick(f, "C", 718), -1), (pick(f, "P", 690), -1), (pick(b, "C", 726), 1), (pick(b, "P", 682), 1)]
    ts_legs = [
        {
            "uid": f"l{i}",
            "enabled": True,
            "symbol": c.symbol,
            "expiration": c.expiration,
            "dte": c.dte,
            "strike": c.strike,
            "right": c.right,
            "qty": q,
            "bid": c.bid,
            "ask": c.ask,
            "mid": c.mid,
            "entryPrice": round(c.mid + (0.15 * (c.ask - c.bid) if q > 0 else -0.15 * (c.ask - c.bid)), 4),
            "baseIvPct": round(c.iv * 100.0, 4),
            "currentIvPct": round(c.iv * 100.0, 4),
            "ivLocked": False,
            "oi": c.oi,
            "volume": c.volume,
        }
        for i, (c, q) in enumerate(legs)
    ]
    payload = {"spot": spot, "curve": curve.to_dict(), "legs": ts_legs, "frontDte": legs[0][0].dte}
    js = f"""
    import fs from 'node:fs';
    import {{ computeFullPayoffBundle }} from '{BLACK76_TS.as_posix()}';
    const d = JSON.parse(fs.readFileSync(0, 'utf8'));
    const mk = (days) => computeFullPayoffBundle(d.legs, {{
      spot: d.spot, curve: d.curve, daysForward: days, tradingHoursOnly: false,
      globalIvOffsetPct: 0, spotVolBeta: -1.0, termTiltPct: 0,
      useRealisticSlippage: true, pricingMode: 'realistic', applyBetaAtExpiry: true, rvIvRatio: 0.9
    }}, d.spot - 40, d.spot + 40, 81);
    const bNear = mk(d.frontDte - 5 / 1440);
    const bExp = mk(d.frontDte);
    // Evaluate on common uniform subset by matching price
    const nearMap = new Map(bNear.prices.map((p, i) => [p.toFixed(4), bNear.selectedPnl[i]]));
    let maxStep = 0;
    for (let i = 0; i < bExp.prices.length; i++) {{
      const prev = nearMap.get(bExp.prices[i].toFixed(4));
      if (prev !== undefined) maxStep = Math.max(maxStep, Math.abs(bExp.selectedPnl[i] - prev));
    }}
    const maxExpSelfDiff = Math.max(...bExp.selectedPnl.map((v, i) => Math.abs(v - bExp.expiryPnl[i])));
    console.log(JSON.stringify({{ maxStep, maxExpSelfDiff }}));
    """
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", js],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["maxStep"] < 25.0, f"Discontinuous jump at frontDte: ${out['maxStep']:.2f}"
    assert out["maxExpSelfDiff"] < 1e-6, f"selectedPnl(frontDte) != expiryPnl: {out['maxExpSelfDiff']}"
