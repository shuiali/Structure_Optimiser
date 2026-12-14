import React, { useEffect, useMemo } from 'react';
import {
  AlertCircle,
  Copy,
  Download,
  RefreshCw,
} from 'lucide-react';
import { computeFullPayoffBundle, EvalParams } from './math/black76';
import { LegBuilderDock } from './components/LegBuilderDock';
import { PayoffChartCanvas } from './components/PayoffChartCanvas';
import { ScannerSidebar } from './components/ScannerSidebar';
import { TimeAndVolControls } from './components/TimeAndVolControls';
import { TopCommandBar } from './components/TopCommandBar';
import { TruthAuditBar } from './components/TruthAuditBar';
import { useAppStore } from './store/useAppStore';

export const App: React.FC = () => {
  const {
    symbol,
    spot,
    forwardCurve,
    activeName,
    activeLegs,
    minutesForward,
    tradingHoursOnly,
    globalIvOffsetPct,
    spotVolBeta,
    termTiltPct,
    useRealisticSlippage,
    pricingMode,
    applyBetaAtExpiry,
    rvIvRatio,
    robustPolicy,
    timeAnchor,
    zoomMinPrice,
    zoomMaxPrice,
    scanError,
    fallbackWarning,
    candidates,
    selectedCandidateId,
    setField,
    runScan,
    cloneActiveToCustom,
    refreshActiveMarks,
  } = useAppStore();

  // Initial health check and MILP discovery scan on startup
  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((d) => {
        if (d.has_env_credentials) {
          useAppStore.getState().setField('hasEnvCredentials', true);
        }
      })
      .catch(() => {});

    runScan();
  }, [runScan]);

  const frontDte = useMemo(() => {
    const enabled = activeLegs.filter((l) => l.enabled && l.qty !== 0);
    if (enabled.length === 0) return 7.0;
    return Math.max(1 / 1440, Math.min(...enabled.map((l) => l.dte)));
  }, [activeLegs]);

  // Continuous 1-minute resolution days forward (no artificial RTH jump distortion)
  const effectiveDaysForward = useMemo(() => {
    const rawDays = minutesForward / 1440.0;
    return Math.min(frontDte, Math.max(0.0, rawDays));
  }, [minutesForward, frontDte]);

  const evalParams: EvalParams = useMemo(
    () => ({
      spot,
      curve: forwardCurve,
      daysForward: effectiveDaysForward,
      tradingHoursOnly,
      globalIvOffsetPct,
      spotVolBeta,
      termTiltPct,
      useRealisticSlippage,
      pricingMode,
      applyBetaAtExpiry,
      rvIvRatio,
      robustPolicy,
      symbol,
      timeAnchorIso: timeAnchor,
    }),
    [
      spot,
      forwardCurve,
      effectiveDaysForward,
      tradingHoursOnly,
      globalIvOffsetPct,
      spotVolBeta,
      termTiltPct,
      useRealisticSlippage,
      pricingMode,
      applyBetaAtExpiry,
      rvIvRatio,
      robustPolicy,
      symbol,
      timeAnchor,
    ]
  );

  const selectedCandidate = useMemo(
    () => candidates.find((c) => c.id === selectedCandidateId) ?? null,
    [candidates, selectedCandidateId]
  );

  // Zero-lag client-side vectorized Black-76 evaluation (< 2ms per frame at 60 FPS)
  const bundle = useMemo(
    () =>
      computeFullPayoffBundle(
        activeLegs,
        evalParams,
        zoomMinPrice ?? undefined,
        zoomMaxPrice ?? undefined,
        181
      ),
    [activeLegs, evalParams, zoomMinPrice, zoomMaxPrice]
  );

  const exportScannerCsv = () => {
    if (candidates.length === 0) return;
    const headers = [
      'Rank',
      'Symbol',
      'Spot',
      'Name',
      'Family',
      'Eligibility',
      'Pareto',
      'Audit',
      'Capital_BPR',
      'Net_Debit',
      'Win_Pct',
      'Fair_EV_RN',
      'Physical_EV',
      'ES_5Pct',
      'ROC_EV_Pct',
      'Max_Profit',
      'Downside_Buf_Pct',
      'Upside_Buf_Pct',
      'Sym_Buf_Pct',
      'Robust_Buf_Pct',
      'Buffer_Pct',
      'Lower_Trigger',
      'Upper_Trigger',
      'Net_Delta',
      'Net_Theta',
      'Net_Volga',
      'Net_Vanna',
      'Net_WVega',
      'Legs',
    ];
    const esc = (v: unknown) => {
      const s = v === null || v === undefined ? '' : String(v);
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const rows = candidates.map((c, idx) =>
      [
        idx + 1,
        symbol,
        spot,
        c.name,
        c.family,
        c.eligibility ?? c.audit.overall,
        c.pareto_optimal ? 'YES' : 'NO',
        `${c.audit.pass_count}/${c.audit.gates?.length ?? 7} ${c.audit.overall}`,
        c.capital,
        c.net_debit,
        c.modelled_pop ?? c.pop,
        c.fair_ev_rn ?? c.ev,
        c.physical_ev ?? c.ev,
        c.expected_shortfall_5pct ?? '',
        c.roc_ev,
        c.max_profit,
        c.lower_censored ? 'OPEN' : (c.downside_buffer_pct ?? ''),
        c.upper_censored ? 'OPEN' : (c.upside_buffer_pct ?? ''),
        c.lower_censored && c.upper_censored ? 'OPEN' : (c.symmetric_atm_buffer_pct ?? ''),
        c.robust_atm_buffer_pct ?? '',
        c.lower_censored || c.upper_censored ? 'OPEN' : c.buffer_pct,
        c.lower_trigger ?? '',
        c.upper_trigger ?? '',
        c.net_delta,
        c.net_theta,
        c.net_volga ?? '',
        c.net_vanna ?? '',
        c.net_wvega,
        c.legs
          .map((l) => `${l.qty > 0 ? '+' : ''}${l.qty} ${l.expiration} ${l.strike}${l.right}`)
          .join(' | '),
      ]
        .map(esc)
        .join(',')
    );
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], {
      type: 'text/csv;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${symbol.toLowerCase()}_structures_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen w-full flex flex-col bg-[#090d14] text-[#f8fafc]">
      <TopCommandBar />

      {/* Diagnostic Banner for Errors or Live-to-Synthetic Fallback */}
      {(scanError || fallbackWarning) && (
        <div
          className={`px-3 py-1 text-[11px] flex items-center justify-between border-b shrink-0 ${
            scanError
              ? 'bg-rose-950/60 border-rose-800/60 text-rose-200'
              : 'bg-amber-950/40 border-amber-800/50 text-amber-200'
          }`}
        >
          <div className="flex items-center gap-1.5 truncate">
            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{scanError || fallbackWarning}</span>
          </div>
          <button
            type="button"
            onClick={() => {
              setField('scanError', null);
              setField('fallbackWarning', null);
            }}
            className="text-[10px] underline ml-3 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex-1 flex items-start">
        {/* Left Collapsible MILP Rail */}
        <ScannerSidebar />

        {/* Main Payoff Lab Canvas */}
        <main className="flex-1 flex flex-col min-w-0">
            {/* Active Structure KPI Header & Action Strip */}
            <div className="px-3.5 py-2.5 bg-[#0d1420] border-b border-[#1e293b] flex flex-wrap items-center justify-between gap-2.5 shrink-0 select-none">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 min-w-0">
                <div className="flex items-center gap-2 min-w-0 pr-2 border-r border-[#1e293b]">
                  <span
                    className={`w-2 h-2 rounded-full shrink-0 ${
                      bundle.audit.overall === 'PASS'
                        ? 'bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.7)]'
                        : bundle.audit.overall === 'WARN'
                          ? 'bg-amber-400 shadow-[0_0_8px_rgba(245,158,11,0.6)]'
                          : 'bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.6)]'
                    }`}
                  />
                  <h1 className="text-[13px] font-bold tracking-tight text-[#f8fafc] truncate max-w-[270px]">
                    {activeName}
                  </h1>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                  <div className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5">
                    <span className="text-[10px] text-[#94a3b8] font-sans">Entry</span>
                    <span className="text-[#f8fafc] font-semibold">
                      {bundle.netDebit >= 0
                        ? `Dr $${bundle.netDebit.toFixed(0)}`
                        : `Cr $${Math.abs(bundle.netDebit).toFixed(0)}`}
                    </span>
                  </div>

                  <div
                    className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5"
                    title={
                      bundle.isDefinedRisk && bundle.capital !== null
                        ? `Broker BPR: $${(bundle.estimatedBrokerBpr ?? 0).toFixed(0)} | Pathwise Max Loss: $${(bundle.theoreticalMaxLoss ?? bundle.capital).toFixed(0)} | Worst Loss: $${(bundle.modelledWorstLoss ?? 0).toFixed(0)} | -12% Crush Stress: $${(bundle.stressLoss12PctCrush ?? 0).toFixed(0)} | Net Debit: $${bundle.netDebit.toFixed(0)}`
                        : 'Undefined / Unbounded Risk: finite capital and ROC are suppressed'
                    }
                  >
                    <span className="text-[10px] text-[#94a3b8] font-sans">BPR</span>
                    {bundle.isDefinedRisk && bundle.capital !== null ? (
                      <span className="text-amber-300 font-semibold">
                        ${bundle.capital.toFixed(0)}
                      </span>
                    ) : (
                      <span className="px-1.5 py-[1px] rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 font-semibold text-[10px]">
                        Undefined Risk
                      </span>
                    )}
                  </div>

                  <div
                    className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5"
                    title="Modelled POP under configured RV/IV return distribution (not verified historical win rate)"
                  >
                    <span className="text-[10px] text-[#94a3b8] font-sans">POP</span>
                    <span
                      className={`font-bold ${
                        bundle.modelledPop >= 68 ? 'text-emerald-400' : 'text-amber-300'
                      }`}
                    >
                      {bundle.modelledPop.toFixed(1)}%
                    </span>
                  </div>

                  <div
                    className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5"
                    title={`Physical EV (RV/IV=${rvIvRatio.toFixed(2)}): $${bundle.physicalEv.toFixed(2)} | Fair EV (RV=IV): $${bundle.fairEvRn.toFixed(2)} | Tail ES(5%): $${bundle.expectedShortfall5Pct.toFixed(0)}`}
                  >
                    <span className="text-[10px] text-[#94a3b8] font-sans">EV</span>
                    <span
                      className={`font-bold ${
                        bundle.physicalEv >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {bundle.physicalEv >= 0 ? '+' : '-'}${Math.abs(bundle.physicalEv).toFixed(0)}
                      {bundle.rocEv !== null
                        ? ` (${bundle.rocEv >= 0 ? '+' : ''}${bundle.rocEv.toFixed(1)}%)`
                        : ' (N/A)'}
                    </span>
                  </div>

                  <div
                    className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5"
                    title={`Live rolling green band around ATM at selected time: -${bundle.greenSigmaDown.toFixed(2)}σ / +${bundle.greenSigmaUp.toFixed(2)}σ | Flat-IV β0: ±${bundle.beta0GreenSigmaSym.toFixed(2)}σ | Sym %: ${bundle.symmetricAtmBufferPct.toFixed(2)}%`}
                  >
                    <span className="text-[10px] text-[#94a3b8] font-sans">Band</span>
                    <span
                      className={`font-bold ${
                        bundle.greenSigmaSym >= 2.0
                          ? 'text-cyan-300'
                          : bundle.greenSigmaSym >= 1.0
                            ? 'text-emerald-400'
                            : bundle.greenSigmaSym > 0
                              ? 'text-amber-300'
                              : 'text-rose-400'
                      }`}
                    >
                      ±{bundle.greenSigmaSym.toFixed(2)}σ
                    </span>
                  </div>

                  <div className="px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 flex items-center gap-1.5">
                    <span className="text-[10px] text-[#94a3b8] font-sans">MaxP</span>
                    <span className="text-emerald-400 font-semibold">
                      +${Math.max(0, bundle.maxProfit).toFixed(0)}
                    </span>
                  </div>

                  {selectedCandidate?.exit_plan && (
                    <div
                      className="px-2 py-0.5 rounded-md bg-emerald-500/10 border border-emerald-500/30 flex items-center gap-1.5"
                      title={`Exit Plan: (1) Take 25% profit at +$${selectedCandidate.exit_plan.profit_target_25_usd.toFixed(0)} (${selectedCandidate.exit_plan.profit_target_25_roc_pct.toFixed(1)}% ROC${selectedCandidate.exit_plan.est_days_to_25pct !== null ? `, ~${selectedCandidate.exit_plan.est_days_to_25pct.toFixed(1)}d at ATM` : ''}) | (2) Most favorable tent at ${selectedCandidate.exit_plan.optimal_hold_days.toFixed(1)}d of ${selectedCandidate.exit_plan.front_dte.toFixed(0)}d front | (3) Breakeven-approach exit guard at ${selectedCandidate.exit_plan.breakeven_exit_lower !== null ? `$${selectedCandidate.exit_plan.breakeven_exit_lower.toFixed(1)}` : 'OPEN'} / ${selectedCandidate.exit_plan.breakeven_exit_upper !== null ? `$${selectedCandidate.exit_plan.breakeven_exit_upper.toFixed(1)}` : 'OPEN'}`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          const d25 = selectedCandidate.exit_plan?.est_days_to_25pct;
                          if (d25 !== null && d25 !== undefined) {
                            setField('isPlayingTimeLapse', false);
                            setField('minutesForward', Math.round(Math.min(d25, frontDte) * 1440));
                          }
                        }}
                        className="flex items-center gap-1 hover:underline cursor-pointer"
                        title="Jump time scrubber to estimated 25% profit target"
                      >
                        <span className="text-[10px] text-emerald-300/80 font-sans">25% TP</span>
                        <span className="text-emerald-300 font-semibold">
                          +${selectedCandidate.exit_plan.profit_target_25_usd.toFixed(0)}
                        </span>
                      </button>
                      <span className="text-slate-600">·</span>
                      <button
                        type="button"
                        onClick={() => {
                          const optD = selectedCandidate.exit_plan?.optimal_hold_days;
                          if (optD !== undefined) {
                            setField('isPlayingTimeLapse', false);
                            setField('minutesForward', Math.round(Math.min(optD, frontDte) * 1440));
                          }
                        }}
                        className="text-[10px] text-cyan-300 hover:underline cursor-pointer"
                        title="Jump time scrubber to most favorable peak-tent horizon"
                      >
                        Peak {selectedCandidate.exit_plan.optimal_hold_days.toFixed(1)}d
                      </button>
                      {(selectedCandidate.exit_plan.breakeven_exit_lower !== null ||
                        selectedCandidate.exit_plan.breakeven_exit_upper !== null) && (
                        <>
                          <span className="text-slate-600 hidden lg:inline">·</span>
                          <span
                            className="text-[10px] text-amber-300/90 hidden lg:inline"
                            title="Breakeven-approach exit guard (80% of distance from spot to lower/upper BE)"
                          >
                            BE Guard{' '}
                            {selectedCandidate.exit_plan.breakeven_exit_lower !== null
                              ? `$${selectedCandidate.exit_plan.breakeven_exit_lower.toFixed(0)}`
                              : 'OPEN'}
                            /
                            {selectedCandidate.exit_plan.breakeven_exit_upper !== null
                              ? `$${selectedCandidate.exit_plan.breakeven_exit_upper.toFixed(0)}`
                              : 'OPEN'}
                          </span>
                        </>
                      )}
                    </div>
                  )}

                  <div className="hidden xl:flex px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 items-center gap-1.5">
                    <span className="text-[10px] text-[#94a3b8] font-sans">BE</span>
                    <span className="text-slate-200">
                      {bundle.breakevens.length > 0
                        ? bundle.breakevens.map((b) => `$${b.toFixed(1)}`).join(' / ')
                        : bundle.lowerCensored || bundle.upperCensored
                          ? 'OPEN'
                          : '—'}
                    </span>
                  </div>

                  <div className="hidden 2xl:flex px-2 py-0.5 rounded-md bg-[#070b12] border border-[#1e293b]/90 items-center gap-1.5">
                    <span className="text-[10px] text-[#94a3b8] font-sans">Stops</span>
                    <span className="text-rose-300">
                      {bundle.lowerTrigger ? `$${bundle.lowerTrigger.toFixed(1)}` : 'Safe'} /{' '}
                      {bundle.upperTrigger ? `$${bundle.upperTrigger.toFixed(1)}` : 'Safe'}
                    </span>
                  </div>
                </div>
              </div>

              {/* Primary CTA Buttons */}
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={refreshActiveMarks}
                  title="Refresh live DXLink or synthetic quotes for active legs"
                  className="h-7 px-2.5 rounded-md bg-[#070b12] hover:bg-[#152033] border border-[#1e293b] hover:border-[#334155] text-[11px] text-[#94a3b8] hover:text-[#f8fafc] flex items-center gap-1 transition cursor-pointer"
                >
                  <RefreshCw className="w-3 h-3" />
                  <span className="hidden sm:inline">Marks</span>
                </button>

                <button
                  type="button"
                  onClick={cloneActiveToCustom}
                  className="h-7 px-2.5 rounded-md bg-[#070b12] hover:bg-[#152033] border border-[#1e293b] hover:border-[#334155] text-[11px] text-slate-300 hover:text-[#f8fafc] flex items-center gap-1 transition cursor-pointer"
                >
                  <Copy className="w-3 h-3" />
                  <span>Clone</span>
                </button>

                <button
                  type="button"
                  disabled={candidates.length === 0}
                  onClick={exportScannerCsv}
                  className="h-7 px-2.5 rounded-md bg-[#070b12] hover:bg-[#152033] disabled:opacity-40 border border-[#1e293b] hover:border-[#334155] text-[11px] text-slate-300 hover:text-[#f8fafc] flex items-center gap-1 transition cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  <span>CSV</span>
                </button>
              </div>
            </div>

            {/* 7-Gate Automated Truth Audit & Scenario Matrix Strip */}
            <TruthAuditBar audit={bundle.audit} bundle={bundle} rvIvRatio={rvIvRatio} />

            {/* Hero 60 FPS Payoff & Greek Chart Canvas */}
            <PayoffChartCanvas
              bundle={bundle}
              evalParams={evalParams}
              legs={activeLegs}
              frontDte={frontDte}
            />

            {/* Minute-by-Minute Time Scrubber & Volatility Surface Bar */}
            <TimeAndVolControls frontDte={frontDte} />

            {/* Bottom Tabular Leg Matrix & Per-Leg IV Dock */}
            <LegBuilderDock evalParams={evalParams} />
          </main>
        </div>
    </div>
  );
};

export default App;
