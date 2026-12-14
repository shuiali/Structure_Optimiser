import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Filter, Sparkles } from 'lucide-react';
import { DiscoveredCandidate, RankMode, useAppStore } from '../store/useAppStore';

const RANK_MODE_OPTIONS: { id: RankMode; label: string }[] = [
  { id: 'balanced', label: 'Balanced (Band + EV)' },
  { id: 'buffer', label: 'Widest Green σ Band' },
  { id: 'expectancy', label: 'Best EV / Capital' },
];

const REASON_LABELS: Record<string, string> = {
  red_atm_core: 'Red ATM',
  delta_exceeded: '|Δ| Limit',
  narrow_band: 'Below σ Target',
  beta_mirage: 'β0 Narrow',
  negative_ev: 'EV ≤ 0',
  low_pop: 'POP < 55%',
  vol_robustness_fail: 'Vol Fragile',
  atm_core_buffer_fail: 'ATM Gate',
  naked_risk: 'Naked',
  parity_fail: 'Parity',
  liquidity_quality_fail: 'Liquidity',
  audit_fail: 'Audit Fail',
};

export function filterByEligibility(
  candidates: DiscoveredCandidate[],
  eligibilityFilter: 'all' | 'qualified' | 'warn'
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
  return 2;
}

function effSigmaBand(c: DiscoveredCandidate): number {
  const s = c.green_sigma_sym ?? 0;
  const b0 = c.beta0_green_sigma_sym ?? s;
  return Math.min(s, b0);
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
  const [familyFilter, setFamilyFilter] = useState<'all' | 'milp' | 'ic_dual_calendar' | 'desk'>('all');
  const [onlyPareto, setOnlyPareto] = useState(false);
  const [minSigmaFilter, setMinSigmaFilter] = useState<number>(0);
  const [coverageOpen, setCoverageOpen] = useState(false);

  const filtered = useMemo(() => {
    let list = filterByEligibility([...candidates], eligibilityFilter);
    if (familyFilter === 'milp') {
      list = list.filter((c) => c.family === 'milp');
    } else if (familyFilter === 'ic_dual_calendar') {
      list = list.filter((c) => c.family === 'ic_dual_calendar');
    } else if (familyFilter === 'desk') {
      list = list.filter((c) => c.family !== 'milp');
    }
    if (onlyPareto) {
      list = list.filter((c) => Boolean(c.pareto_optimal));
    }
    if (minSigmaFilter > 0) {
      list = list.filter((c) => effSigmaBand(c) >= minSigmaFilter - 1e-6);
    }

    list.sort((a, b) => {
      const tierDiff = eligibilityTier(a) - eligibilityTier(b);
      if (tierDiff !== 0) return tierDiff;

      const capA = Math.max(a.capital ?? 0, 50);
      const capB = Math.max(b.capital ?? 0, 50);
      const evA = a.physical_ev ?? a.ev;
      const evB = b.physical_ev ?? b.ev;
      const bandA = effSigmaBand(a);
      const bandB = effSigmaBand(b);

      if (rankMode === 'buffer') {
        if (Math.abs(bandB - bandA) > 0.01) return bandB - bandA;
        return evB / capB - evA / capA;
      }
      if (rankMode === 'expectancy') {
        if (Math.abs(evB / capB - evA / capA) > 1e-5) return evB / capB - evA / capA;
        return bandB - bandA;
      }
      // balanced: preserve backend MILP composite order (band + rolling + POP + EV/cap - ivDet)
      const compA =
        36 * Math.min(bandA, 3) +
        0.45 * (a.modelled_pop ?? a.pop) +
        2.2 * Math.max(-20, Math.min(40, (evA / capA) * 100)) -
        0.8 * (a.iv_deterioration ?? 0);
      const compB =
        36 * Math.min(bandB, 3) +
        0.45 * (b.modelled_pop ?? b.pop) +
        2.2 * Math.max(-20, Math.min(40, (evB / capB) * 100)) -
        0.8 * (b.iv_deterioration ?? 0);
      return compB - compA;
    });

    return list;
  }, [candidates, eligibilityFilter, familyFilter, onlyPareto, minSigmaFilter, rankMode]);

  if (sidebarCollapsed) {
    return (
      <aside className="sticky top-[76px] h-[calc(100vh-76px)] w-9 border-r border-[#1e293b] bg-[#101723] flex flex-col items-center py-2 shrink-0 select-none">
        <button
          type="button"
          aria-label="Expand MILP structures rail"
          onClick={() => setField('sidebarCollapsed', false)}
          className="p-1.5 rounded hover:bg-[#172133] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
          title="Expand MILP Rail"
        >
          <ChevronRight className="w-4 h-4" />
        </button>
        <div className="mt-4 [writing-mode:vertical-rl] rotate-180 text-[11px] font-medium text-[#94a3b8] tracking-wide">
          MILP ({candidates.length})
        </div>
      </aside>
    );
  }

  const bandFeasEntries = Object.entries(searchCoverage?.band_feasibility ?? {}).sort(
    (a, b) => Number(b[0]) - Number(a[0])
  );
  const rejEntries = Object.entries(searchCoverage?.rejected_by_reason ?? {}).filter(
    ([, cnt]) => cnt > 0
  );

  return (
    <aside className="sticky top-[76px] h-[calc(100vh-76px)] w-[372px] border-r border-[#1e293b] bg-[#101723] flex flex-col shrink-0 overflow-hidden select-none">
      {/* Header + Sort + Clean MILP Filter Chips */}
      <div className="p-2.5 border-b border-[#1e293b] space-y-2 bg-[#0c121d]">
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <Filter className="w-3.5 h-3.5 text-cyan-400 shrink-0" aria-hidden="true" />
            <span className="text-[12px] font-semibold text-[#f8fafc] truncate">
              MILP Structures ({filtered.length})
            </span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <select
              aria-label="MILP ranking mode"
              value={rankMode}
              onChange={(e) => setField('rankMode', e.target.value as RankMode)}
              className="h-6 bg-[#090d14] border border-[#1e293b] focus:border-cyan-400 rounded px-1.5 text-[10px] text-[#f8fafc] focus:outline-none max-w-[154px]"
            >
              {RANK_MODE_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              aria-label="Collapse MILP structures rail"
              onClick={() => setField('sidebarCollapsed', true)}
              className="p-1 rounded hover:bg-[#172133] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
              title="Collapse Rail"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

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
            { val: 1.0, label: '≥ ±1σ' },
            { val: 1.4, label: '≥ ±1.4σ' },
          ].map((b) => (
            <button
              key={b.val}
              type="button"
              onClick={() => setMinSigmaFilter((prev) => (prev === b.val ? 0 : b.val))}
              className={`px-2 py-0.5 rounded text-[10px] font-mono border transition cursor-pointer ${
                minSigmaFilter === b.val
                  ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                  : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
              }`}
            >
              {b.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setFamilyFilter((f) => (f === 'milp' ? 'all' : 'milp'))}
            className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
              familyFilter === 'milp'
                ? 'bg-purple-500/20 text-purple-300 border-purple-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            MILP
          </button>
          <button
            type="button"
            onClick={() =>
              setFamilyFilter((f) => (f === 'ic_dual_calendar' ? 'all' : 'ic_dual_calendar'))
            }
            className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
              familyFilter === 'ic_dual_calendar'
                ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            3E IC+Cal
          </button>
        </div>

        {/* Compact MILP Solver Coverage Bar */}
        {searchCoverage && (
          <div className="pt-1 border-t border-[#1e293b]/70 text-[10px] font-mono">
            <button
              type="button"
              onClick={() => setCoverageOpen((v) => !v)}
              className="w-full flex items-center justify-between text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
            >
              <span>
                {searchCoverage.windows?.length ?? searchCoverage.expirations_loaded}W ·{' '}
                {searchCoverage.candidates_evaluated} eval · Q
                {searchCoverage.eligibility_counts.qualified}/W
                {searchCoverage.eligibility_counts.warn}
              </span>
              <span className="flex items-center gap-1 text-cyan-300">
                <span>
                  {searchCoverage.milp_summary.accepted ?? 0}/{searchCoverage.milp_summary.runs} solved
                </span>
                {coverageOpen ? (
                  <ChevronUp className="w-3 h-3" aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-3 h-3" aria-hidden="true" />
                )}
              </span>
            </button>

            {coverageOpen && (
              <div className="mt-1.5 p-1.5 rounded bg-[#090d14] border border-[#1e293b] space-y-1 text-[9.5px]">
                {bandFeasEntries.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {bandFeasEntries.map(([z, st]) => (
                      <span
                        key={z}
                        className={`px-1 py-[1px] rounded border ${
                          st.feasible > 0
                            ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                            : 'bg-slate-900 border-[#1e293b] text-slate-500'
                        }`}
                      >
                        ±{z}σ: {st.feasible}/{st.solves}
                      </span>
                    ))}
                  </div>
                )}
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
            Solving dual-surface MILP across expiry windows…
          </div>
        ) : filtered.length === 0 ? (
          <div className="p-6 text-center text-[12px] text-[#94a3b8]">
            No MILP structures match active filters. Reset chips or widen DTE / Target σ.
          </div>
        ) : (
          filtered.map((c: DiscoveredCandidate) => {
            const selected = c.id === selectedCandidateId;
            const elig = c.eligibility ?? 'WARN';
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

            const gSym = c.green_sigma_sym ?? 0;
            const gB0 = c.beta0_green_sigma_sym ?? gSym;
            const roll = c.rolling_green ?? [];
            const rollHalf = roll.length >= 2 ? roll[0].green_sigma_sym : null;
            const physEv = c.physical_ev ?? c.ev;
            const cap = Math.max(c.capital ?? 0, 50);
            const evRoc = (physEv / cap) * 100;
            const pop = c.modelled_pop ?? c.pop;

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
                    <span className={`w-2 h-2 rounded-full shrink-0 ${dotColor}`} />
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

                {/* Row 2: Green Sigma Band Hero Strip (Realistic, Flat-IV β0, and Rolling t/2 -> t) */}
                <div className="flex items-center justify-between text-[10px] font-mono bg-[#090d14]/90 border border-[#1e293b]/80 rounded px-1.5 py-0.5">
                  <div className="flex items-center gap-1.5">
                    <span
                      className={`font-bold ${
                        gSym >= 2.0
                          ? 'text-cyan-300'
                          : gSym >= 1.0
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                      }`}
                      title="Connected symmetric green band around ATM at hold horizon (in σ)"
                    >
                      ±{gSym.toFixed(2)}σ
                    </span>
                    <span className="text-slate-500 text-[9.5px]" title="Flat-IV (β=0) green band">
                      β0 ±{gB0.toFixed(2)}σ
                    </span>
                  </div>
                  {rollHalf !== null && (
                    <span
                      className="text-[9.5px] text-cyan-300/90"
                      title="Rolling green sigma band from half-hold (t/2) to full hold (t)"
                    >
                      Roll {rollHalf.toFixed(2)}→{gSym.toFixed(2)}σ
                    </span>
                  )}
                </div>

                {/* Row 3: POP, EV (ROC%), Capital & Key Greeks */}
                <div className="flex items-center justify-between text-[10px] font-mono">
                  <div className="flex items-center gap-2">
                    <span className={pop >= 75 ? 'text-emerald-400 font-semibold' : 'text-amber-300 font-semibold'}>
                      {pop.toFixed(1)}% POP
                    </span>
                    <span className={physEv > 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400'}>
                      {physEv >= 0 ? '+' : '-'}${Math.abs(physEv).toFixed(0)} ({evRoc >= 0 ? '+' : ''}
                      {evRoc.toFixed(1)}%)
                    </span>
                  </div>
                  <span className="text-slate-200">${c.capital.toFixed(0)} BPR</span>
                </div>

                {/* Row 4: Legs + Net Greeks + Audit */}
                <div className="flex items-center justify-between text-[9.5px] font-mono text-slate-400">
                  <span>
                    {c.legs.length}L · {c.num_exps}E · Δ{c.net_delta >= 0 ? '+' : ''}
                    {c.net_delta.toFixed(1)} · Vg{(c.net_volga ?? 0) >= 0 ? '+' : ''}
                    {(c.net_volga ?? 0).toFixed(1)} · Θ{c.net_theta >= 0 ? '+' : ''}
                    {c.net_theta.toFixed(0)}
                  </span>
                  <span className="text-slate-500">
                    {c.audit?.pass_count ?? 0}/{c.audit?.gates?.length ?? 7} Audit
                  </span>
                </div>

                {/* Row 5: Auto Exit Plan (25% Profit Target · Peak Tent Horizon · Breakeven Guard) */}
                {c.exit_plan && (
                  <div className="flex items-center justify-between text-[9px] font-mono text-slate-400 pt-0.5 border-t border-[#1e293b]/60">
                    <span
                      className="text-emerald-300/90"
                      title="25% Profit Target of core tent peak profit"
                    >
                      25% TP +${c.exit_plan.profit_target_25_usd.toFixed(0)}
                      {c.exit_plan.est_days_to_25pct !== null
                        ? ` (~${c.exit_plan.est_days_to_25pct.toFixed(1)}d)`
                        : ''}
                    </span>
                    <span
                      className="text-cyan-300/90"
                      title="Auto-selected most favorable tent horizon"
                    >
                      Peak {c.exit_plan.optimal_hold_days.toFixed(1)}d/{c.exit_plan.front_dte.toFixed(0)}d
                    </span>
                  </div>
                )}

                {/* Optional Rejection / Warning Reasons */}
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
