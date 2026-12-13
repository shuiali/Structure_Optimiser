import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Filter, Sparkles } from 'lucide-react';
import { DiscoveredCandidate, RankMode, useAppStore } from '../store/useAppStore';

const FAMILY_LABELS: Record<string, { text: string; cls: string }> = {
  milp: { text: 'MILP', cls: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30' },
  triple_exp: { text: '3-Exp', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' },
  flyagonal: { text: 'Fly/Diag', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/30' },
  zero_vega_convexity: {
    text: 'ZV/Vomma',
    cls: 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/30',
  },
  custom_3leg: { text: '3-Leg', cls: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30' },
};

const RANK_MODE_OPTIONS: { id: RankMode; label: string }[] = [
  { id: 'balanced', label: 'Best Balanced (Pareto)' },
  { id: 'robust_buffer', label: 'Best Robust ATM Buffer' },
  { id: 'expectancy', label: 'Best Expectancy (EV/Cap)' },
  { id: 'iv_robust', label: 'Best IV-Robust' },
  { id: 'long_vol_convexity', label: 'Long-Vol Convexity' },
];

const KEY_SCENARIO_PILLS: { id: string; short: string }[] = [
  { id: 'iv_up_3', short: 'IV+' },
  { id: 'iv_dn_3', short: 'IV-' },
  { id: 'twist_front_up', short: 'Tw+' },
  { id: 'twist_front_dn', short: 'Tw-' },
  { id: 'skew_steepen', short: 'Sk+' },
  { id: 'skew_flatten', short: 'Sk-' },
  { id: 'exec_cost_stress', short: 'Cost' },
];

const REASON_LABELS: Record<string, string> = {
  red_atm_core: 'Red ATM',
  delta_exceeded: '|Δ| Limit',
  narrow_sym_buffer: 'Sym<2%',
  negative_ev: 'EV<=0',
  vol_fragile: 'Vol Fragile',
  atm_core_fail: 'ATM Gate',
  naked_risk: 'Naked',
  parity_fail: 'Parity',
  dividend_trap: 'Div Trap',
  liquidity_fail: 'Liquidity',
  audit_fail: 'Audit Fail',
};

export function filterByEligibility(
  candidates: DiscoveredCandidate[],
  eligibilityFilter: 'all' | 'qualified' | 'warn',
): DiscoveredCandidate[] {
  if (eligibilityFilter === 'qualified') {
    return candidates.filter((c) => c.eligibility === 'QUALIFIED');
  }
  if (eligibilityFilter === 'warn') {
    return candidates.filter((c) => c.eligibility === 'WARN');
  }
  return candidates;
}

function eligibilityTier(c: DiscoveredCandidate): number {
  if (c.eligibility === 'QUALIFIED') return 0;
  if (c.eligibility === 'WARN') return 1;
  if (c.eligibility === 'REJECTED') return 2;
  if (c.audit?.overall === 'PASS') return 0;
  if (c.audit?.overall === 'WARN') return 1;
  return 2;
}

function balancedComposite(c: DiscoveredCandidate): number {
  const cap = Math.max(c.capital ?? 0, 50);
  const rob = c.robust_atm_buffer_pct ?? 0;
  const sym = c.symmetric_atm_buffer_pct ?? 0;
  const evRoc = Math.max(-15, Math.min(25, ((c.physical_ev ?? c.ev) / cap) * 100));
  const ivDet = c.iv_deterioration ?? 0;
  const paretoB = c.pareto_optimal ? 12 : 0;
  return paretoB + rob * 4.5 + sym * 2.5 + evRoc * 3.0 - ivDet * 1.2 + c.score * 0.15;
}

export const ScannerSidebar: React.FC = () => {
  const {
    candidates,
    selectedCandidateId,
    sidebarCollapsed,
    isScanning,
    rankMode,
    searchCoverage,
    setField,
    selectCandidate,
  } = useAppStore();

  const [eligibilityFilter, setEligibilityFilter] = useState<'all' | 'qualified' | 'warn'>('all');
  const [onlyPareto, setOnlyPareto] = useState(false);
  const [familyFilter, setFamilyFilter] = useState<string>('all');
  const [coverageOpen, setCoverageOpen] = useState(false);

  const filtered = useMemo(() => {
    let list = filterByEligibility([...candidates], eligibilityFilter);
    if (onlyPareto) {
      list = list.filter((c) => Boolean(c.pareto_optimal));
    }
    if (familyFilter === '3exp') {
      list = list.filter((c) => c.num_exps >= 3);
    } else if (familyFilter !== 'all') {
      list = list.filter((c) => c.family === familyFilter);
    }

    list.sort((a, b) => {
      const tierDiff = eligibilityTier(a) - eligibilityTier(b);
      if (tierDiff !== 0) return tierDiff;

      const capA = Math.max(a.capital ?? 0, 50);
      const capB = Math.max(b.capital ?? 0, 50);
      const robA = a.robust_atm_buffer_pct ?? 0;
      const robB = b.robust_atm_buffer_pct ?? 0;
      const symA = a.symmetric_atm_buffer_pct ?? 0;
      const symB = b.symmetric_atm_buffer_pct ?? 0;
      const evA = a.physical_ev ?? a.ev;
      const evB = b.physical_ev ?? b.ev;

      if (rankMode === 'robust_buffer') {
        if (robB !== robA) return robB - robA;
        if (symB !== symA) return symB - symA;
        return b.score - a.score;
      }
      if (rankMode === 'expectancy') {
        const rocA = evA / capA;
        const rocB = evB / capB;
        if (rocB !== rocA) return rocB - rocA;
        if (evB !== evA) return evB - evA;
        return b.score - a.score;
      }
      if (rankMode === 'iv_robust') {
        const detA = a.iv_deterioration ?? 0;
        const detB = b.iv_deterioration ?? 0;
        if (detA !== detB) return detA - detB;
        const spA = a.scenarios_passing_atm ?? 0;
        const spB = b.scenarios_passing_atm ?? 0;
        if (spB !== spA) return spB - spA;
        return robB - robA;
      }
      if (rankMode === 'long_vol_convexity') {
        const vgA = a.net_volga ?? 0;
        const vgB = b.net_volga ?? 0;
        const posDiff = (vgA > 0 ? 0 : 1) - (vgB > 0 ? 0 : 1);
        if (posDiff !== 0) return posDiff;
        const csDiff = (b.convexity_score ?? 0) - (a.convexity_score ?? 0);
        if (csDiff !== 0) return csDiff;
        return vgB - vgA;
      }
      const pDiff = (a.pareto_optimal ? 0 : 1) - (b.pareto_optimal ? 0 : 1);
      if (pDiff !== 0) return pDiff;
      return balancedComposite(b) - balancedComposite(a);
    });

    return list;
  }, [candidates, eligibilityFilter, onlyPareto, familyFilter, rankMode]);

  if (sidebarCollapsed) {
    return (
      <aside className="sticky top-[76px] h-[calc(100vh-76px)] w-9 border-r border-[#1e293b] bg-[#101723] flex flex-col items-center py-2 shrink-0 select-none">
        <button
          type="button"
          aria-label="Expand discovered structures rail"
          onClick={() => setField('sidebarCollapsed', false)}
          className="p-1.5 rounded hover:bg-[#172133] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
          title="Expand Scanner Rail"
        >
          <ChevronRight className="w-4 h-4" />
        </button>
        <div className="mt-4 [writing-mode:vertical-rl] rotate-180 text-[11px] font-medium text-[#94a3b8] tracking-wide">
          Scanner ({candidates.length})
        </div>
      </aside>
    );
  }

  const rejEntries = Object.entries(searchCoverage?.rejected_by_reason ?? {}).filter(
    ([, cnt]) => cnt > 0
  );

  return (
    <aside className="sticky top-[76px] h-[calc(100vh-76px)] w-[392px] border-r border-[#1e293b] bg-[#101723] flex flex-col shrink-0 overflow-hidden select-none">
      {/* Sidebar Header, 5-Mode Ranking & Filter Chips */}
      <div className="p-2.5 border-b border-[#1e293b] space-y-2 bg-[#0c121d]">
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <Filter className="w-3.5 h-3.5 text-[#94a3b8] shrink-0" aria-hidden="true" />
            <span className="text-[12px] font-semibold text-[#f8fafc] truncate">
              Structures ({filtered.length})
            </span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <select
              aria-label="Constraint-first ranking mode"
              value={rankMode}
              onChange={(e) => setField('rankMode', e.target.value as RankMode)}
              className="h-6 bg-[#090d14] border border-[#1e293b] focus:border-cyan-400 rounded px-1.5 text-[10px] text-[#f8fafc] focus:outline-none max-w-[168px]"
            >
              {RANK_MODE_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              aria-label="Collapse discovered structures rail"
              onClick={() => setField('sidebarCollapsed', true)}
              className="p-1 rounded hover:bg-[#172133] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
              title="Collapse Scanner Rail"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Filter Chips */}
        <div className="flex flex-wrap gap-1">
          <button
            type="button"
            onClick={() =>
              setEligibilityFilter((v) => (v === 'qualified' ? 'all' : 'qualified'))
            }
            className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
              eligibilityFilter === 'qualified'
                ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            Qualified
          </button>
          <button
            type="button"
            onClick={() => setEligibilityFilter((v) => (v === 'warn' ? 'all' : 'warn'))}
            className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
              eligibilityFilter === 'warn'
                ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            Warn
          </button>
          <button
            type="button"
            onClick={() => setOnlyPareto((v) => !v)}
            className={`px-2 py-0.5 rounded text-[10px] font-medium border flex items-center gap-0.5 transition cursor-pointer ${
              onlyPareto
                ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            <Sparkles className="w-2.5 h-2.5" aria-hidden="true" />
            <span>Pareto</span>
          </button>
          {[
            { id: 'all', label: 'All' },
            { id: 'zero_vega_convexity', label: 'ZV/Vomma' },
            { id: '3exp', label: '3-Exp' },
            { id: 'flyagonal', label: 'Fly/Diag' },
            { id: 'milp', label: 'MILP' },
            { id: 'custom_3leg', label: '3-Leg' },
          ].map((chip) => (
            <button
              key={chip.id}
              type="button"
              onClick={() => setFamilyFilter(chip.id)}
              className={`px-1.5 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
                familyFilter === chip.id
                  ? 'bg-[#1e293b] text-[#f8fafc] border-[#334155]'
                  : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
              }`}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {/* Search Coverage Telemetry Strip */}
        {searchCoverage && (
          <div className="pt-1 border-t border-[#1e293b]/70 text-[10px] font-mono">
            <button
              type="button"
              onClick={() => setCoverageOpen((v) => !v)}
              className="w-full flex items-center justify-between text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
            >
              <span>
                Cov: {searchCoverage.expirations_loaded}E · {searchCoverage.candidates_evaluated} eval ·
                Q{searchCoverage.eligibility_counts.qualified}/W{searchCoverage.eligibility_counts.warn}/R
                {searchCoverage.eligibility_counts.rejected}
              </span>
              <span className="flex items-center gap-1 text-cyan-300">
                <span>P:{searchCoverage.eligibility_counts.pareto}</span>
                {coverageOpen ? (
                  <ChevronUp className="w-3 h-3" aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-3 h-3" aria-hidden="true" />
                )}
              </span>
            </button>

            {coverageOpen && (
              <div className="mt-1.5 p-1.5 rounded bg-[#090d14] border border-[#1e293b] space-y-1 text-[9.5px]">
                <div className="flex flex-wrap justify-between gap-1 text-slate-300">
                  <span>Gen: {searchCoverage.candidates_generated}</span>
                  <span>
                    MILP: {searchCoverage.milp_summary.optimal} OPT /{' '}
                    {searchCoverage.milp_summary.time_limit} TL
                    {(searchCoverage.milp_summary.rejected_gap ?? 0) > 0
                      ? ` / ${searchCoverage.milp_summary.rejected_gap} GAP-REJ`
                      : ''}{' '}
                    / {searchCoverage.milp_summary.infeasible} INF
                  </span>
                  <span>
                    Beam: +{searchCoverage.perturbation_stats.accepted}/
                    {searchCoverage.perturbation_stats.evaluated}
                  </span>
                </div>
                {rejEntries.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    {rejEntries.map(([reason, cnt]) => (
                      <span
                        key={reason}
                        className="px-1 py-[1px] rounded bg-slate-900 border border-[#1e293b] text-slate-400"
                      >
                        {REASON_LABELS[reason] ?? reason}: {cnt}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Candidate Cards */}
      <div className="flex-1 overflow-y-auto divide-y divide-[#1e293b]/80">
        {isScanning && candidates.length === 0 ? (
          <div className="p-6 text-center text-[12px] text-[#94a3b8]">
            Running Stage-1 MILP &amp; convexity search + Stage-2 scenario repricing…
          </div>
        ) : filtered.length === 0 ? (
          <div className="p-6 text-center text-[12px] text-[#94a3b8]">
            No structures match active filters. Reset chips or widen DTE window.
          </div>
        ) : (
          filtered.map((c: DiscoveredCandidate) => {
            const selected = c.id === selectedCandidateId;
            const fam = FAMILY_LABELS[c.family] ?? {
              text: c.family,
              cls: 'bg-slate-800 text-slate-300 border-slate-700',
            };
            const elig =
              c.eligibility ??
              (c.audit?.overall === 'PASS'
                ? 'QUALIFIED'
                : c.audit?.overall === 'WARN'
                  ? 'WARN'
                  : 'REJECTED');
            const dotColor =
              elig === 'QUALIFIED'
                ? 'bg-emerald-400'
                : elig === 'WARN'
                  ? 'bg-amber-400'
                  : 'bg-rose-500';
            const eligBadgeCls =
              elig === 'QUALIFIED'
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                : elig === 'WARN'
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/35'
                  : 'bg-rose-500/15 text-rose-300 border-rose-500/35';

            const dnBuf = c.downside_buffer_pct ?? 0;
            const upBuf = c.upside_buffer_pct ?? 0;
            const symBuf = c.symmetric_atm_buffer_pct ?? c.buffer_pct;
            const robBuf = c.robust_atm_buffer_pct ?? 0;
            const physEv = c.physical_ev ?? c.ev;
            const rnEv = c.fair_ev_rn ?? c.ev;
            const es5 = c.expected_shortfall_5pct ?? 0;
            const scenById = new Map((c.scenarios ?? []).map((s) => [s.id, s]));

            return (
              <button
                key={c.id}
                type="button"
                onClick={() => selectCandidate(c.id)}
                className={`w-full text-left px-2.5 py-2 space-y-1.5 transition cursor-pointer focus:outline-none focus-visible:ring-1 focus-visible:ring-cyan-400 ${
                  selected
                    ? 'bg-emerald-500/12 border-l-2 border-l-emerald-400'
                    : 'hover:bg-[#172133]/75'
                }`}
              >
                {/* Row 1: Title + Eligibility + Pareto */}
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${dotColor}`}
                      title={`Truth Audit: ${c.audit?.pass_count ?? 7}/${c.audit?.gates?.length ?? 7} (${c.audit?.overall ?? 'PASS'})`}
                    />
                    <span className="text-[11px] font-semibold text-[#f8fafc] truncate">
                      {c.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {c.pareto_optimal && (
                      <span className="text-[9px] px-1 py-[1px] rounded border bg-cyan-500/15 text-cyan-300 border-cyan-500/35 font-semibold">
                        PARETO
                      </span>
                    )}
                    <span className={`text-[9px] px-1 py-[1px] rounded border font-semibold ${eligBadgeCls}`}>
                      {elig}
                    </span>
                  </div>
                </div>

                {/* Row 2: Family + Structure Shape + Cap / M-POP / Delta */}
                <div className="flex items-center justify-between text-[10px] font-mono text-[#94a3b8]">
                  <div className="flex items-center gap-1">
                    <span className={`text-[9px] px-1.5 py-[1px] rounded border font-sans font-medium ${fam.cls}`}>
                      {fam.text}
                    </span>
                    <span>
                      {c.legs.length}L·{c.num_exps}E
                    </span>
                    <span title="Portfolio Net Delta per 100 shares">
                      Δ{c.net_delta >= 0 ? '+' : ''}
                      {c.net_delta.toFixed(1)}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[#f8fafc]">
                      {c.capital != null && Number.isFinite(c.capital)
                        ? `$${c.capital.toFixed(0)}`
                        : 'Undef'}
                    </span>
                    <span className={c.pop >= 65 ? 'text-emerald-400 font-semibold' : 'text-amber-300 font-semibold'}>
                      {c.pop.toFixed(0)}% POP
                    </span>
                  </div>
                </div>

                {/* Row 3: Downside vs Upside Buffer + Sym + Robust */}
                <div className="flex items-center justify-between text-[10px] font-mono bg-[#090d14]/80 border border-[#1e293b]/80 rounded px-1.5 py-0.5">
                  <span className="text-slate-300">
                    Dn -{dnBuf.toFixed(1)}% <span className="text-slate-600">|</span> Up +{upBuf.toFixed(1)}%
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className={symBuf >= 2.0 ? 'text-emerald-300' : 'text-amber-300'}>
                      Sym {symBuf.toFixed(1)}%
                    </span>
                    <span className={robBuf > 0 ? 'text-cyan-300' : 'text-rose-400'}>
                      Rob {robBuf.toFixed(1)}%
                    </span>
                  </div>
                </div>

                {/* Row 4: Fair EV vs Physical EV + Tail ES 5% */}
                <div className="flex items-center justify-between text-[10px] font-mono">
                  <div className="flex items-center gap-2">
                    <span title="Risk-Neutral EV (RV = IV baseline)">
                      <span className="text-slate-500">RN:</span>
                      <span className={rnEv >= 0 ? 'text-emerald-300' : 'text-slate-300'}>
                        {rnEv >= 0 ? '+' : '-'}${Math.abs(rnEv).toFixed(0)}
                      </span>
                    </span>
                    <span title="Physical EV under configured RV/IV ratio">
                      <span className="text-slate-500">Phys:</span>
                      <span className={physEv > 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                        {physEv >= 0 ? '+' : '-'}${Math.abs(physEv).toFixed(0)}
                      </span>
                    </span>
                  </div>
                  <span
                    className={es5 >= 0 ? 'text-emerald-300/90' : 'text-rose-300/90'}
                    title="5% Tail Conditional Value at Risk (Expected Shortfall)"
                  >
                    ES5%: {es5 >= 0 ? '+$' : '-$'}
                    {Math.abs(es5).toFixed(0)}
                  </span>
                </div>

                {/* Row 5: W-Vega, Volga, Vanna & Scenario Pass/Fail Pills */}
                <div className="flex items-center justify-between gap-1 text-[9.5px] font-mono">
                  <div className="flex items-center gap-1.5 text-slate-400 shrink-0">
                    <span>
                      Wν:{c.net_wvega >= 0 ? '+' : ''}
                      {c.net_wvega.toFixed(0)}
                    </span>
                    <span
                      className={(c.net_volga ?? 0) > 0 ? 'text-cyan-300' : 'text-slate-400'}
                      title="Portfolio Volga / Vomma ($ per (1% IV)^2)"
                    >
                      Vg:{(c.net_volga ?? 0) >= 0 ? '+' : ''}
                      {(c.net_volga ?? 0).toFixed(1)}
                    </span>
                    <span title="Portfolio Vanna (Delta change per 1% IV)">
                      Vn:{(c.net_vanna ?? 0) >= 0 ? '+' : ''}
                      {(c.net_vanna ?? 0).toFixed(1)}
                    </span>
                  </div>
                  {scenById.size > 0 && (
                    <div className="flex items-center gap-0.5 flex-wrap justify-end">
                      {KEY_SCENARIO_PILLS.map((sp) => {
                        const sc = scenById.get(sp.id);
                        if (!sc) return null;
                        return (
                          <span
                            key={sp.id}
                            title={`${sc.label}: ATM P&L ${sc.atm_pnl >= 0 ? '+' : ''}$${sc.atm_pnl.toFixed(0)} | Sym ${sc.symmetric_buffer_pct.toFixed(1)}%`}
                            className={`px-1 py-[0.5px] rounded border text-[8.5px] ${
                              sc.passes_atm
                                ? 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30'
                                : 'bg-rose-500/15 text-rose-300 border-rose-500/35'
                            }`}
                          >
                            {sp.short}
                          </span>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Optional Row 6: Explicit Rejection/Warning Reasons */}
                {c.rejection_reasons && c.rejection_reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    {c.rejection_reasons.map((r) => (
                      <span
                        key={r}
                        className="px-1 py-[0.5px] rounded bg-amber-500/10 border border-amber-500/30 text-amber-300 text-[8.5px] font-mono"
                      >
                        {REASON_LABELS[r] ?? r}
                      </span>
                    ))}
                  </div>
                )}
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
};
