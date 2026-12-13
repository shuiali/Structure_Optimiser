import React, { useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight, Filter } from 'lucide-react';
import { DiscoveredCandidate, useAppStore } from '../store/useAppStore';

const FAMILY_LABELS: Record<string, { text: string; cls: string }> = {
  milp: { text: 'MILP', cls: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30' },
  triple_exp: { text: '3-Exp', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' },
  flyagonal: { text: 'Fly/Diag', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/30' },
  custom_3leg: { text: '3-Leg', cls: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30' },
};

export const ScannerSidebar: React.FC = () => {
  const {
    candidates,
    selectedCandidateId,
    sidebarCollapsed,
    isScanning,
    setField,
    selectCandidate,
  } = useAppStore();

  const [onlyPass, setOnlyPass] = useState(false);
  const [familyFilter, setFamilyFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<'score' | 'pop' | 'ev' | 'buffer'>('score');

  const filtered = useMemo(() => {
    let list = [...candidates];
    if (onlyPass) {
      list = list.filter((c) => c.audit?.overall === 'PASS');
    }
    if (familyFilter === '3exp') {
      list = list.filter((c) => c.num_exps >= 3);
    } else if (familyFilter !== 'all') {
      list = list.filter((c) => c.family === familyFilter);
    }

    list.sort((a, b) => {
      if (sortBy === 'pop') return b.pop - a.pop;
      if (sortBy === 'ev') return b.ev - a.ev;
      if (sortBy === 'buffer') return b.buffer_pct - a.buffer_pct;
      return b.score - a.score;
    });
    return list;
  }, [candidates, onlyPass, familyFilter, sortBy]);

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

  return (
    <aside className="sticky top-[76px] h-[calc(100vh-76px)] w-[368px] border-r border-[#1e293b] bg-[#101723] flex flex-col shrink-0 overflow-hidden select-none">
      {/* Sidebar Header & Filter Chips */}
      <div className="p-2.5 border-b border-[#1e293b] space-y-2 bg-[#0c121d]">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-[#94a3b8]" aria-hidden="true" />
            <span className="text-[12px] font-semibold text-[#f8fafc]">
              Discovered Structures
            </span>
            <span className="text-[11px] font-mono text-[#94a3b8]">({filtered.length})</span>
          </div>
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Sort candidates by"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
              className="h-6 bg-[#090d14] border border-[#1e293b] rounded px-1.5 text-[10px] text-[#f8fafc] focus:outline-none"
            >
              <option value="score">Rank: Score</option>
              <option value="pop">Rank: Win%</option>
              <option value="ev">Rank: Real EV</option>
              <option value="buffer">Rank: Buffer%</option>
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
            onClick={() => setOnlyPass((v) => !v)}
            className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
              onlyPass
                ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
            }`}
          >
            7/7 Truth Pass
          </button>
          {[
            { id: 'all', label: 'All' },
            { id: '3exp', label: '3-Exp' },
            { id: 'flyagonal', label: 'Fly/Diag' },
            { id: 'milp', label: 'MILP' },
            { id: 'custom_3leg', label: '3-Leg' },
          ].map((chip) => (
            <button
              key={chip.id}
              type="button"
              onClick={() => setFamilyFilter(chip.id)}
              className={`px-2 py-0.5 rounded text-[10px] font-medium border transition cursor-pointer ${
                familyFilter === chip.id
                  ? 'bg-[#1e293b] text-[#f8fafc] border-[#334155]'
                  : 'bg-[#090d14] text-[#94a3b8] border-[#1e293b] hover:text-[#f8fafc]'
              }`}
            >
              {chip.label}
            </button>
          ))}
        </div>
      </div>

      {/* Column Headers */}
      <div className="grid grid-cols-12 px-2.5 py-1.5 border-b border-[#1e293b] bg-[#090d14] text-[10px] font-medium text-[#94a3b8]">
        <div className="col-span-5">Structure</div>
        <div className="col-span-2 text-right">Cap</div>
        <div className="col-span-2 text-right">M-POP</div>
        <div className="col-span-3 text-right">EV / Sym</div>
      </div>

      {/* Scannable Candidate Rows */}
      <div className="flex-1 overflow-y-auto divide-y divide-[#1e293b]/70">
        {isScanning && candidates.length === 0 ? (
          <div className="p-6 text-center text-[12px] text-[#94a3b8]">
            Solving arbitrage-free MILP & multi-expiration surface…
          </div>
        ) : filtered.length === 0 ? (
          <div className="p-6 text-center text-[12px] text-[#94a3b8]">
            No structures match active filters. Reset filter chips or scan a wider DTE range.
          </div>
        ) : (
          filtered.map((c: DiscoveredCandidate) => {
            const selected = c.id === selectedCandidateId;
            const fam = FAMILY_LABELS[c.family] ?? {
              text: c.family,
              cls: 'bg-slate-800 text-slate-300 border-slate-700',
            };
            const auditStatus = c.audit?.overall ?? 'PASS';
            const dotColor =
              auditStatus === 'PASS'
                ? 'bg-emerald-400'
                : auditStatus === 'WARN'
                  ? 'bg-amber-400'
                  : 'bg-rose-500';

            return (
              <button
                key={c.id}
                type="button"
                onClick={() => selectCandidate(c.id)}
                className={`w-full text-left px-2.5 py-2 grid grid-cols-12 items-center gap-1 transition cursor-pointer focus:outline-none focus-visible:ring-1 focus-visible:ring-cyan-400 ${
                  selected
                    ? 'bg-emerald-500/12 border-l-2 border-l-emerald-400'
                    : 'hover:bg-[#172133]/75'
                }`}
              >
                <div className="col-span-5 min-w-0 pr-1">
                  <div className="flex items-center gap-1.5">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${dotColor}`}
                      title={`Truth Audit: ${c.audit?.pass_count ?? 7}/${c.audit?.gates?.length ?? 7} PASS (${auditStatus})`}
                    />
                    <span className="text-[11px] font-semibold text-[#f8fafc] truncate">
                      {c.name}
                    </span>
                  </div>
                  <div className="mt-0.5 flex items-center gap-1">
                    <span className={`text-[9px] px-1.5 py-[1px] rounded border font-medium ${fam.cls}`}>
                      {fam.text}
                    </span>
                    <span className="text-[10px] font-mono text-[#94a3b8]">
                      {c.legs.length}L·{c.num_exps}E
                    </span>
                    <span className="text-[10px] font-mono text-slate-400">
                      Wν:{c.net_wvega >= 0 ? '+' : ''}
                      {c.net_wvega.toFixed(0)}
                    </span>
                  </div>
                </div>

                <div className="col-span-2 text-right font-mono text-[11px] text-[#f8fafc]">
                  ${c.capital.toFixed(0)}
                </div>

                <div
                  className={`col-span-2 text-right font-mono text-[11px] font-semibold ${
                    c.pop >= 68 ? 'text-emerald-400' : 'text-amber-300'
                  }`}
                >
                  {c.pop.toFixed(0)}%
                </div>

                <div className="col-span-3 text-right font-mono">
                  <div
                    className={`text-[11px] font-semibold ${
                      c.ev >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {c.ev >= 0 ? '+' : ''}${c.ev.toFixed(0)}
                  </div>
                  <div className="text-[10px] text-[#94a3b8]">
                    {(c.symmetric_atm_buffer_pct ?? c.buffer_pct).toFixed(1)}%
                  </div>
                </div>
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
};
