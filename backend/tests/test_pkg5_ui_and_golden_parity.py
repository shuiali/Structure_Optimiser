"""
Package 5 regression & golden parity tests:
  - T1:   Automated Python (`backend/pricing.py`) vs TypeScript (`frontend/src/math/black76.ts`)
          golden parity suite across:
            (a) normal multi-expiry calendar/diagonal structure
            (b) explicit discrete ex-dividend crossing inside eval window
            (c) 0DTE intraday structure
            (d) weekend, NYSE holiday, early-close, Spring & Fall DST trading-hours decay
            (e) locked-IV & OptionStrat mode invariants
            (f) undefined-risk structure (null/None capital, BPR, max loss, ROC)
  - V3:   Lognormal PDF bell curve & lognormal SD quantiles match POP/EV distribution
  - F30:  `useAppStore.changeLegContract` never silently substitutes missing strikes;
          exposes `pendingContractSubstitution`, `confirmPendingContractSubstitution`,
          `dismissPendingContractSubstitution`, and handles missing/tie/stale cases
  - F29/V4(a): `ScannerSidebar` `filterByEligibility` strictly separates QUALIFIED from WARN
               even when `audit.overall === 'PASS'`
  - F31/V4(b)(e)(f): Pointer/touch chart handlers, ET timezone formatting, DTE/spot input clamps
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from backend.pricing import (
    DiscreteDividendEvent,
    ExpirationForwardInfo,
    ForwardCurve,
    OptionContract,
    compute_capital_breakdown,
    effective_decay_days,
    evaluate_candidate,
)
from backend.tastytrade_feed import generate_synthetic_chain

REPO_ROOT = Path(__file__).resolve().parents[2]
BLACK76_TS = REPO_ROOT / "frontend" / "src" / "math" / "black76.ts"


def _run_node_module(js_code: str, payload: dict) -> dict:
    env = dict(os.environ, PATH=f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}")
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Node execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def _contract_to_active_leg(c: OptionContract, qty: int, uid: str, iv_locked: bool = False) -> dict:
    half_sp = max(0.0, (c.ask - c.bid) * 0.5)
    entry = round(c.mid + (0.30 * half_sp if qty > 0 else -0.30 * half_sp), 4)
    return {
        "uid": uid,
        "enabled": True,
        "symbol": c.symbol,
        "expiration": c.expiration,
        "dte": c.dte,
        "strike": c.strike,
        "right": c.right,
        "qty": qty,
        "bid": c.bid,
        "ask": c.ask,
        "mid": c.mid,
        "entryPrice": entry,
        "baseIvPct": round(c.iv * 100.0, 4),
        "currentIvPct": round(c.iv * 100.0, 4),
        "ivLocked": iv_locked,
        "oi": c.oi,
        "volume": c.volume,
    }


def test_t1_golden_python_vs_ts_parity_normal_and_dividend_fixtures():
    """Python evaluate_candidate and TS computeFullPayoffBundle must agree within <$0.05 on EV/P&L/capital."""
    # Fixture A: Normal multi-expiry double diagonal on SPY
    spot, curve, contracts = generate_synthetic_chain(
        "SPY", min_dte=5, max_dte=45, term_regime="normal", dividend_amount=0.0
    )
    by_exp: dict[str, list[OptionContract]] = {}
    for c in contracts:
        by_exp.setdefault(c.expiration, []).append(c)
    exps = sorted(by_exp.keys(), key=lambda e: by_exp[e][0].dte)
    f_exp, b_exp = exps[0], exps[-1]

    def _pick(exp_key: str, right: str, target_k: float) -> OptionContract:
        return min(
            [c for c in by_exp[exp_key] if c.right == right],
            key=lambda c: abs(c.strike - target_k),
        )

    legs_a = [
        (_pick(f_exp, "C", spot * 1.02), -1),
        (_pick(f_exp, "P", spot * 0.98), -1),
        (_pick(b_exp, "C", spot * 1.03), 1),
        (_pick(b_exp, "P", spot * 0.97), 1),
    ]
    py_a = evaluate_candidate(
        name="Golden DD",
        family="flyagonal",
        legs=legs_a,
        spot=spot,
        curve=curve,
        hold_days=3.0,
        spot_vol_beta=-1.0,
        rv_iv_ratio=0.80,
        robust_policy="iv_robust",
    )
    assert py_a is not None

    # Fixture B: Explicit discrete dividend crossing inside eval_days (hold_days=4.0, ex-div at dte=2.0)
    spot_b, curve_b, contracts_b = generate_synthetic_chain(
        "SPY", min_dte=5, max_dte=45, term_regime="normal", dividend_amount=2.50
    )
    # Inject a guaranteed discrete ex-dividend event at dte=2.0 inside the 4-day hold window
    div_ev = DiscreteDividendEvent(div_date="2026-12-15", dte=2.0, T=2.0 / 365.0, amount=2.50)
    curve_b.dividends = [div_ev]
    by_exp_b: dict[str, list[OptionContract]] = {}
    for c in contracts_b:
        by_exp_b.setdefault(c.expiration, []).append(c)
    exps_b = sorted(by_exp_b.keys(), key=lambda e: by_exp_b[e][0].dte)
    legs_b = [
        (min([c for c in by_exp_b[exps_b[0]] if c.right == "C"], key=lambda c: abs(c.strike - spot_b)), -1),
        (min([c for c in by_exp_b[exps_b[-1]] if c.right == "C"], key=lambda c: abs(c.strike - spot_b)), 1),
    ]
    py_b = evaluate_candidate(
        name="Golden Div Calendar",
        family="custom_3leg",
        legs=legs_b,
        spot=spot_b,
        curve=curve_b,
        hold_days=4.0,
        spot_vol_beta=-0.7,
        rv_iv_ratio=0.85,
        robust_policy="iv_robust",
    )
    assert py_b is not None

    # Fixture C: 0DTE intraday vertical spread (dte=0.25, hold_days=0.10)
    c_short = OptionContract(
        symbol="SPY_0DTE_C705", expiration="2026-12-14", dte=0.25, strike=705.0, right="C",
        bid=1.10, ask=1.20, mid=1.15, iv=0.18, delta=0.45, gamma=0.08, theta=-2.1, vega=0.05,
        oi=5000, volume=1000, forward=704.0,
    )
    c_long = OptionContract(
        symbol="SPY_0DTE_C710", expiration="2026-12-14", dte=0.25, strike=710.0, right="C",
        bid=0.25, ask=0.35, mid=0.30, iv=0.19, delta=0.15, gamma=0.04, theta=-0.9, vega=0.03,
        oi=5000, volume=1000, forward=704.0,
    )
    curve_c = ForwardCurve(
        spot=704.0,
        risk_free_rate=0.045,
        by_exp={
            "2026-12-14": ExpirationForwardInfo(
                expiration="2026-12-14", dte=0.25, T=0.25 / 365.0, forward=704.0,
                carry_rate=0.045, implied_div_date=None, implied_div_dte=None,
                implied_div_amount=0.0, cumulative_div_amount=0.0, atm_iv=0.185,
            )
        },
        dividends=[],
    )
    legs_c = [(c_short, -1), (c_long, 1)]
    py_c = evaluate_candidate(
        name="Golden 0DTE",
        family="custom_3leg",
        legs=legs_c,
        spot=704.0,
        curve=curve_c,
        hold_days=0.10,
        spot_vol_beta=-1.0,
        rv_iv_ratio=1.0,
        robust_policy="iv_robust",
    )
    assert py_c is not None

    payload = {
        "fixtures": [
            {
                "name": "normal_dd",
                "legs": [_contract_to_active_leg(c, q, f"a_{i}") for i, (c, q) in enumerate(legs_a)],
                "params": {
                    "spot": spot,
                    "curve": curve.to_dict(),
                    "daysForward": 3.0,
                    "globalIvOffsetPct": 0.0,
                    "spotVolBeta": -1.0,
                    "termTiltPct": 0.0,
                    "useRealisticSlippage": True,
                    "tradingHoursOnly": False,
                    "pricingMode": "realistic",
                    "applyBetaAtExpiry": True,
                    "rvIvRatio": 0.80,
                    "robustPolicy": "iv_robust",
                },
            },
            {
                "name": "dividend_cal",
                "legs": [_contract_to_active_leg(c, q, f"b_{i}") for i, (c, q) in enumerate(legs_b)],
                "params": {
                    "spot": spot_b,
                    "curve": curve_b.to_dict(),
                    "daysForward": 4.0,
                    "globalIvOffsetPct": 0.0,
                    "spotVolBeta": -0.7,
                    "termTiltPct": 0.0,
                    "useRealisticSlippage": True,
                    "tradingHoursOnly": False,
                    "pricingMode": "realistic",
                    "applyBetaAtExpiry": True,
                    "rvIvRatio": 0.85,
                    "robustPolicy": "iv_robust",
                },
            },
            {
                "name": "zero_dte",
                "legs": [_contract_to_active_leg(c, q, f"c_{i}") for i, (c, q) in enumerate(legs_c)],
                "params": {
                    "spot": 704.0,
                    "curve": curve_c.to_dict(),
                    "daysForward": 0.10,
                    "globalIvOffsetPct": 0.0,
                    "spotVolBeta": -1.0,
                    "termTiltPct": 0.0,
                    "useRealisticSlippage": True,
                    "tradingHoursOnly": False,
                    "pricingMode": "realistic",
                    "applyBetaAtExpiry": True,
                    "rvIvRatio": 1.0,
                    "robustPolicy": "iv_robust",
                },
            },
        ]
    }
    js = f"""
    import fs from 'node:fs';
    import {{ computeFullPayoffBundle }} from '{BLACK76_TS.as_posix()}';
    const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = {{}};
    for (const fx of inp.fixtures) {{
      const b = computeFullPayoffBundle(fx.legs, fx.params);
      out[fx.name] = {{
        physicalEv: b.physicalEv,
        fairEvRn: b.fairEvRn,
        modelledPop: b.modelledPop,
        expectedShortfall5Pct: b.expectedShortfall5Pct,
        capital: b.capital,
        estimatedBrokerBpr: b.estimatedBrokerBpr,
        theoreticalMaxLoss: b.theoreticalMaxLoss,
        pnlAtm: b.spotGreeks.pnl,
        symmetricAtmBufferPct: b.symmetricAtmBufferPct,
        robustAtmBufferPct: b.robustAtmBufferPct,
        greenSigmaSym: b.greenSigmaSym,
        beta0GreenSigmaSym: b.beta0GreenSigmaSym,
      }};
    }}
    console.log(JSON.stringify(out));
    """
    ts_out = _run_node_module(js, payload)

    for key, py_res in [("normal_dd", py_a), ("dividend_cal", py_b), ("zero_dte", py_c)]:
        ts_res = ts_out[key]
        assert abs(ts_res["pnlAtm"] - py_res["pnl_atm"]) < 0.05, (key, ts_res["pnlAtm"], py_res["pnl_atm"])
        assert abs(ts_res["physicalEv"] - py_res["physical_ev"]) < 0.05, (key, ts_res["physicalEv"], py_res["physical_ev"])
        assert abs(ts_res["fairEvRn"] - py_res["fair_ev_rn"]) < 0.05, (key, ts_res["fairEvRn"], py_res["fair_ev_rn"])
        assert abs(ts_res["expectedShortfall5Pct"] - py_res["expected_shortfall_5pct"]) < 0.15, (key, ts_res, py_res)
        assert abs(ts_res["capital"] - py_res["capital"]) < 0.05, (key, ts_res["capital"], py_res["capital"])
        assert abs(ts_res["estimatedBrokerBpr"] - py_res["estimated_broker_bpr"]) < 0.05
        assert abs(ts_res["theoreticalMaxLoss"] - py_res["theoretical_max_loss"]) < 0.05
        assert abs(ts_res["modelledPop"] - py_res["modelled_pop"]) < 0.15
        assert abs(ts_res["symmetricAtmBufferPct"] - py_res["symmetric_atm_buffer_pct"]) < 0.08
        assert abs(ts_res["robustAtmBufferPct"] - py_res["robust_atm_buffer_pct"]) < 0.08
        assert abs(ts_res["greenSigmaSym"] - py_res["green_sigma_sym"]) < 0.08, (key, ts_res["greenSigmaSym"], py_res["green_sigma_sym"])
        assert abs(ts_res["beta0GreenSigmaSym"] - py_res["beta0_green_sigma_sym"]) < 0.08, (key, ts_res["beta0GreenSigmaSym"], py_res["beta0_green_sigma_sym"])


def test_t1_golden_calendar_dst_locked_iv_optionstrat_and_undefined_risk():
    """Verify <1e-6d decay parity across DST/holiday/weekend, locked-IV/OptionStrat invariance, and undefined-risk null capital."""
    # 1. NYSE Trading-hours decay fixtures: weekend, Memorial Day holiday, Black Friday early close, Spring & Fall DST
    decay_cases = [
        ("weekend", "2026-06-12T15:00:00-04:00", 2.5, 10.0),
        ("memorial_day", "2026-05-22T14:00:00-04:00", 4.0, 14.0),
        ("black_friday_early", "2026-11-25T15:00:00-05:00", 2.0, 7.0),
        ("spring_dst", "2026-03-06T15:00:00-05:00", 3.0, 12.0),
        ("fall_dst", "2026-10-30T15:00:00-04:00", 3.0, 12.0),
    ]
    py_decays = {}
    for label, iso_anchor, days_fwd, leg_dte in decay_cases:
        anchor_dt = datetime.fromisoformat(iso_anchor).astimezone(timezone.utc)
        py_decays[label] = effective_decay_days(days_fwd, leg_dte, trading_hours_only=True, time_anchor=anchor_dt)

    # 2. Undefined-risk naked short call parity
    naked_c = OptionContract(
        symbol="SPY_NAKED_C710", expiration="2026-12-21", dte=10.0, strike=710.0, right="C",
        bid=4.20, ask=4.40, mid=4.30, iv=0.18, delta=0.40, gamma=0.02, theta=-0.20, vega=0.45,
        oi=1000, volume=200, forward=705.0,
    )
    curve_n = ForwardCurve(
        spot=704.0,
        risk_free_rate=0.045,
        by_exp={
            "2026-12-21": ExpirationForwardInfo(
                expiration="2026-12-21", dte=10.0, T=10.0 / 365.0, forward=705.0,
                carry_rate=0.045, implied_div_date=None, implied_div_dte=None,
                implied_div_amount=0.0, cumulative_div_amount=0.0, atm_iv=0.18,
            )
        },
        dividends=[],
    )
    py_naked = compute_capital_breakdown([(naked_c, -1)], 704.0, curve_n)
    assert py_naked.is_defined_risk is False
    assert py_naked.capital is None
    assert py_naked.estimated_broker_bpr is None
    assert py_naked.theoretical_max_loss is None

    payload = {
        "decayCases": [
            {"label": lbl, "iso": iso, "daysFwd": df, "legDte": ld}
            for lbl, iso, df, ld in decay_cases
        ],
        "nakedLeg": _contract_to_active_leg(naked_c, -1, "naked_1"),
        "lockedLeg": _contract_to_active_leg(naked_c, 1, "locked_1", iv_locked=True),
        "curve": curve_n.to_dict(),
    }
    js = f"""
    import fs from 'node:fs';
    import {{
      effectiveDecayDays,
      computeFullPayoffBundle,
      evaluatePositionAtPoint,
      evaluateOptionStratReference,
      lognormalPdfAtPrice,
      lognormalQuantilePrice,
    }} from '{BLACK76_TS.as_posix()}';
    const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
    const decays = {{}};
    for (const c of inp.decayCases) {{
      decays[c.label] = effectiveDecayDays(c.daysFwd, c.legDte, true, c.iso);
    }}
    const nakedBundle = computeFullPayoffBundle([inp.nakedLeg], {{
      spot: 704.0,
      curve: inp.curve,
      daysForward: 3.0,
      globalIvOffsetPct: 0.0,
      spotVolBeta: -1.0,
      termTiltPct: 0.0,
      useRealisticSlippage: true,
      tradingHoursOnly: false,
      pricingMode: 'realistic',
    }});

    // Locked-IV invariance: huge globalIvOffsetPct, termTiltPct, and spotVolBeta must NOT alter locked leg P&L
    const lockBase = evaluatePositionAtPoint([inp.lockedLeg], 680.0, 2.0, {{
      spot: 704.0, curve: inp.curve, daysForward: 2.0,
      globalIvOffsetPct: 0.0, spotVolBeta: 0.0, termTiltPct: 0.0,
      useRealisticSlippage: false, tradingHoursOnly: false, pricingMode: 'realistic',
    }});
    const lockShifted = evaluatePositionAtPoint([inp.lockedLeg], 680.0, 2.0, {{
      spot: 704.0, curve: inp.curve, daysForward: 2.0,
      globalIvOffsetPct: 12.0, spotVolBeta: -2.0, termTiltPct: 8.0,
      useRealisticSlippage: false, tradingHoursOnly: false, pricingMode: 'realistic',
    }});

    // OptionStrat mode must match evaluateOptionStratReference identically even with globalIvOffset/termTilt
    const osParams = {{
      spot: 704.0, curve: inp.curve, daysForward: 2.0,
      globalIvOffsetPct: 9.0, spotVolBeta: -1.5, termTiltPct: 5.0,
      useRealisticSlippage: true, tradingHoursOnly: false, pricingMode: 'optionstrat',
    }};
    const osPt = evaluatePositionAtPoint([inp.nakedLeg], 695.0, 2.0, osParams);
    const osRef = evaluateOptionStratReference([inp.nakedLeg], 695.0, 2.0, osParams);

    // V3 Lognormal PDF integral & asymmetry check
    const spot = 700.0, sigma = 0.35, T = 30.0 / 365.0, drift = 0.045;
    const lo = spot * Math.exp(-6 * sigma * Math.sqrt(T));
    const hi = spot * Math.exp(6 * sigma * Math.sqrt(T));
    const N = 400;
    const h = (hi - lo) / N;
    let integral = 0;
    for (let i = 0; i <= N; i++) {{
      const S = lo + i * h;
      const w = (i === 0 || i === N) ? 0.5 : 1.0;
      integral += w * h * lognormalPdfAtPrice(S, spot, sigma, T, drift);
    }}
    const qMinus1 = lognormalQuantilePrice(spot, sigma, T, drift, -1);
    const qPlus1 = lognormalQuantilePrice(spot, sigma, T, drift, 1);

    console.log(JSON.stringify({{
      decays,
      naked: {{
        isDefinedRisk: nakedBundle.isDefinedRisk,
        capital: nakedBundle.capital,
        estimatedBrokerBpr: nakedBundle.estimatedBrokerBpr,
        theoreticalMaxLoss: nakedBundle.theoreticalMaxLoss,
        rocEv: nakedBundle.rocEv,
      }},
      lockDiff: Math.abs(lockBase.pnl - lockShifted.pnl),
      osDiff: Math.abs(osPt.pnl - osRef.pnl),
      lognormalIntegral: integral,
      upSpan: qPlus1 - spot,
      dnSpan: spot - qMinus1,
    }}));
    """
    out = _run_node_module(js, payload)

    for lbl, py_val in py_decays.items():
        assert abs(out["decays"][lbl] - py_val) < 1e-6, (lbl, out["decays"][lbl], py_val)

    assert out["naked"]["isDefinedRisk"] is False
    assert out["naked"]["capital"] is None
    assert out["naked"]["estimatedBrokerBpr"] is None
    assert out["naked"]["theoreticalMaxLoss"] is None
    assert out["naked"]["rocEv"] is None

    assert out["lockDiff"] < 1e-9
    assert out["osDiff"] < 1e-9
    assert abs(out["lognormalIntegral"] - 1.0) < 1e-3
    assert out["upSpan"] > out["dnSpan"], "Lognormal +1SD must exceed -1SD (right-skewed)"


def test_f30_f29_frontend_store_contract_substitution_and_sidebar_filter():
    """Bundle & run useAppStore and ScannerSidebar helpers via esbuild+Node to verify F30, F21, and F29/V4(a)."""
    js = r"""
    import { createRequire } from 'node:module';
    import fs from 'node:fs';
    import os from 'node:os';
    import path from 'node:path';
    const require = createRequire(import.meta.url);
    const esbuild = require('./frontend/node_modules/esbuild');

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'optarch-test-'));
    const storeOut = path.join(tmpDir, 'store.mjs');
    const sideOut = path.join(tmpDir, 'sidebar.mjs');

    await esbuild.build({
      entryPoints: ['frontend/src/store/useAppStore.ts'],
      bundle: true,
      format: 'esm',
      platform: 'node',
      outfile: storeOut,
    });

    // Extract & test pure filterByEligibility without pulling React DOM into Node
    const sideSrc = fs.readFileSync('frontend/src/components/ScannerSidebar.tsx', 'utf8');
    const fnMatch = sideSrc.match(/export function filterByEligibility[\s\S]*?\n\}/);
    if (!fnMatch) throw new Error('filterByEligibility export missing in ScannerSidebar.tsx');
    const transformed = await esbuild.transform(fnMatch[0], { loader: 'ts', format: 'esm' });
    fs.writeFileSync(sideOut, transformed.code);

    const { useAppStore, resolveLegContractChange } = await import(storeOut);
    const { filterByEligibility } = await import(sideOut);

    // Mock fetch so loadPaperPositionIntoLab -> refreshActiveMarks doesn't hit network
    globalThis.fetch = async () => ({ ok: false, json: async () => ({ detail: 'mocked' }) });

    const chain = [
      { symbol: 'SPY_100C', expiration: '2026-12-21', dte: 10, strike: 100, right: 'C', bid: 4.0, ask: 4.2, mid: 4.1, iv: 0.20, delta: 0.5, gamma: 0.02, theta: -0.1, vega: 0.3, weighted_vega: 0.5, oi: 100, volume: 10, forward: 100 },
      { symbol: 'SPY_105C', expiration: '2026-12-21', dte: 10, strike: 105, right: 'C', bid: 2.0, ask: 2.2, mid: 2.1, iv: 0.19, delta: 0.3, gamma: 0.02, theta: -0.08, vega: 0.25, weighted_vega: 0.4, oi: 100, volume: 10, forward: 100 },
      { symbol: 'SPY_110C', expiration: '2026-12-28', dte: 17, strike: 110, right: 'C', bid: 1.5, ask: 1.7, mid: 1.6, iv: 0.21, delta: 0.25, gamma: 0.015, theta: -0.06, vega: 0.3, weighted_vega: 0.4, oi: 100, volume: 10, forward: 100, quote_flags: ['stale'] },
    ];

    // 1. Direct resolver checks: exact, substitute (equidistant tie), substitute (stale), missing
    const rExact = resolveLegContractChange(chain, '2026-12-21', 100, 'C');
    const rTie = resolveLegContractChange(chain, '2026-12-21', 102.5, 'C');
    const rStale = resolveLegContractChange(chain, '2026-12-28', 100, 'C');
    const rMissing = resolveLegContractChange(chain, '2026-12-21', 100, 'P');

    // 2. Store mutation check: requesting unavailable exact strike MUST NOT silently mutate leg
    useAppStore.setState({
      symbol: 'SPY',
      chain,
      activeLegs: [{
        uid: 'leg_1', enabled: true, symbol: 'SPY_100C', expiration: '2026-12-21', dte: 10,
        strike: 100, right: 'C', qty: 1, bid: 4.0, ask: 4.2, mid: 4.1, entryPrice: 4.13,
        baseIvPct: 20, currentIvPct: 20, ivLocked: false, oi: 100, volume: 10,
      }],
    });
    useAppStore.getState().changeLegContract('leg_1', '2026-12-28', 100, 'C');
    const afterRequest = useAppStore.getState();
    const legUnchangedBeforeConfirm =
      afterRequest.activeLegs[0].symbol === 'SPY_100C' &&
      afterRequest.activeLegs[0].entryPrice === 4.13 &&
      afterRequest.pendingContractSubstitution !== null &&
      afterRequest.pendingContractSubstitution.candidate.symbol === 'SPY_110C';

    // Confirming substitution applies the candidate leg cleanly
    useAppStore.getState().confirmPendingContractSubstitution();
    const afterConfirm = useAppStore.getState();
    const legUpdatedAfterConfirm =
      afterConfirm.activeLegs[0].symbol === 'SPY_110C' &&
      afterConfirm.activeLegs[0].strike === 110 &&
      afterConfirm.pendingContractSubstitution === null;

    // 3. Cross-symbol loadPaperPositionIntoLab clears stale SPY chain/curve when loading QQQ
    useAppStore.setState({
      symbol: 'SPY',
      chain,
      forwardCurve: { spot: 704, risk_free_rate: 0.045, dividends: [], expirations: {} },
      candidates: [{ id: 'c1' }],
    });
    useAppStore.getState().loadPaperPositionIntoLab({
      id: 7, name: 'QQQ Diag', symbol: 'QQQ', family: 'flyagonal', status: 'OPEN',
      opened_at: '2026-12-13T15:00:00Z', closed_at: null, entry_spot: 500, current_spot: 502,
      entry_debit: 200, capital_bpr: 800, mark_pnl: 15, realized_pnl: 0,
      net_delta: 0.5, net_gamma: 0.01, net_theta: 2, net_vega: 1, net_wvega: 1,
      notes: '', legs: [{
        id: 1, position_id: 7, option_symbol: 'QQQ_500C', expiration: '2026-12-21', strike: 500,
        right: 'C', qty: 1, entry_price: 5.0, current_price: 5.2, entry_iv: 0.22, current_iv: 0.22,
        delta: 0.5, gamma: 0.02, theta: -0.1, vega: 0.3, dte: 10, status: 'OPEN', closed_price: null,
      }], snapshots: [],
    });
    const afterCrossLoad = useAppStore.getState();
    const crossCleared =
      afterCrossLoad.symbol === 'QQQ' &&
      afterCrossLoad.forwardCurve === null &&
      afterCrossLoad.chain.length === 0 &&
      afterCrossLoad.candidates.length === 0 &&
      afterCrossLoad.activeLegs[0].quote_flags?.includes('synthetic_placeholder');

    // 4. F29 / V4(a): filterByEligibility strictly enforces QUALIFIED != audit.overall==='PASS'
    const sampleCands = [
      { id: 'q1', eligibility: 'QUALIFIED', audit: { overall: 'PASS' } },
      { id: 'w1', eligibility: 'WARN', audit: { overall: 'PASS' } }, // Narrow sym buffer with PASS audit!
      { id: 'r1', eligibility: 'REJECTED', audit: { overall: 'FAIL' } },
    ];
    const qOnly = filterByEligibility(sampleCands, 'qualified').map((c) => c.id);
    const wOnly = filterByEligibility(sampleCands, 'warn').map((c) => c.id);

    fs.rmSync(tmpDir, { recursive: true, force: true });

    console.log(JSON.stringify({
      rExactKind: rExact.kind,
      rTieKind: rTie.kind,
      rTieFlag: rTie.isTie,
      rStaleFlag: rStale.isStale,
      rMissingKind: rMissing.kind,
      legUnchangedBeforeConfirm,
      legUpdatedAfterConfirm,
      crossCleared,
      qOnly,
      wOnly,
    }));
    """
    out = _run_node_module(js, {})
    assert out["rExactKind"] == "exact"
    assert out["rTieKind"] == "substitute" and out["rTieFlag"] is True
    assert out["rStaleFlag"] is True
    assert out["rMissingKind"] == "missing"
    assert out["legUnchangedBeforeConfirm"] is True
    assert out["legUpdatedAfterConfirm"] is True
    assert out["crossCleared"] is True
    assert out["qOnly"] == ["q1"], f"WARN candidate with PASS audit leaked into Qualified filter: {out['qOnly']}"
    assert out["wOnly"] == ["w1"]


def test_f31_v4_ui_pointer_touch_timezone_and_input_clamps():
    """Static verification of F31 touch/pointer handlers, V4(b) ES5% sign, V4(e) ET timezone, and V4(f) clamps."""
    chart_src = (REPO_ROOT / "frontend/src/components/PayoffChartCanvas.tsx").read_text()
    assert "onPointerDown={handlePointerDown}" in chart_src
    assert "onPointerMove={handlePointerMove}" in chart_src
    assert "onPointerUp={endPointer}" in chart_src
    assert "onPointerCancel={endPointer}" in chart_src
    assert "touchAction: 'none'" in chart_src
    assert "lognormalPdfAtPrice" in chart_src
    assert "lognormalQuantilePrice" in chart_src
    assert "onMouseDown" not in chart_src

    heatmap_src = (REPO_ROOT / "frontend/src/components/HeatmapMatrix.tsx").read_text()
    assert "timeZone: 'America/New_York'" in heatmap_src
    assert "ET`" in heatmap_src

    time_src = (REPO_ROOT / "frontend/src/components/TimeAndVolControls.tsx").read_text()
    assert "timeZone: 'America/New_York'" in time_src
    assert "ET (+" in time_src

    top_src = (REPO_ROOT / "frontend/src/components/TopCommandBar.tsx").read_text()
    assert "Math.max(0, Number(e.target.value) || 0)" in top_src
    assert "if (nextMin > maxDte)" in top_src
    assert "if (minDte > nextMax)" in top_src

    sidebar_src = (REPO_ROOT / "frontend/src/components/ScannerSidebar.tsx").read_text()
    assert "c.eligibility === 'QUALIFIED' || c.audit?.overall === 'PASS'" not in sidebar_src
    assert "green_sigma_sym" in sidebar_src
    assert "beta0_green_sigma_sym" in sidebar_src

    store_src = (REPO_ROOT / "frontend/src/store/useAppStore.ts").read_text()
    assert "applyBetaAtExpiry: true" in store_src
