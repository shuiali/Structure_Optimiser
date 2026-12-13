import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { CurveBundle, TruthAuditResult } from '../math/black76';

interface Props {
  audit: TruthAuditResult;
  bundle?: CurveBundle;
  rvIvRatio?: number;
}

export const TruthAuditBar: React.FC<Props> = ({ audit, bundle, rvIvRatio = 1.0 }) => {
  const [selectedGateId, setSelectedGateId] = useState<string | null>(null);
  const [scenariosOpen, setScenariosOpen] = useState(false);

  if (!audit || !audit.gates || audit.gates.length === 0) {
    return null;
  }

  const selectedGate = selectedGateId
    ? audit.gates.find((g) => g.id === selectedGateId) ?? null
    : null;

  const gateTotal = audit.gates.length;
  const overallCls =
    audit.overall === 'PASS'
      ? 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30'
      : audit.overall === 'WARN'
        ? 'text-amber-300 bg-amber-500/10 border-amber-500/30'
        : 'text-rose-400 bg-rose-500/15 border-rose-500/40';

  const scenarios = bundle?.scenarios ?? [];
  const scenPassCount = scenarios.filter((s) => s.passes_atm).length;

  return (
    <div className="border-b border-[#1e293b] bg-[#0c121d] px-3 py-1.5 select-none shrink-0 space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-semibold ${overallCls}`}
          >
            <ShieldCheck className="w-3 h-3" aria-hidden="true" />
            <span>
              Truth Audit {audit.pass_count}/{gateTotal}
            </span>
          </span>

          {audit.gates.map((gate) => {
            const isSelected = selectedGate?.id === gate.id;
            const pillCls =
              gate.status === 'PASS'
                ? 'border-emerald-500/30 bg-emerald-500/8 text-emerald-300 hover:bg-emerald-500/15'
                : gate.status === 'WARN'
                  ? 'border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20'
                  : 'border-rose-500/50 bg-rose-500/15 text-rose-300 hover:bg-rose-500/25';

            return (
              <button
                key={gate.id}
                type="button"
                onClick={() => setSelectedGateId(isSelected ? null : gate.id)}
                title={gate.detail}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] transition cursor-pointer ${pillCls} ${
                  isSelected ? 'ring-1 ring-cyan-400' : ''
                }`}
              >
                {gate.status === 'PASS' ? (
                  <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0" aria-hidden="true" />
                ) : gate.status === 'WARN' ? (
                  <AlertTriangle className="w-3 h-3 text-amber-400 shrink-0" aria-hidden="true" />
                ) : (
                  <XCircle className="w-3 h-3 text-rose-400 shrink-0" aria-hidden="true" />
                )}
                <span className="font-medium">{gate.label}</span>
                <span className="font-mono opacity-85">{gate.value}</span>
              </button>
            );
          })}

          {scenarios.length > 0 && (
            <button
              type="button"
              onClick={() => setScenariosOpen((v) => !v)}
              title="Inspect individual surface shock scenarios, Volga/Vanna, and robust ATM interval intersection"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-mono cursor-pointer transition ${
                scenariosOpen
                  ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                  : 'border-[#334155] bg-[#101723] text-slate-300 hover:text-[#f8fafc]'
              }`}
            >
              <span>
                Scenarios {scenPassCount}/{scenarios.length} · Rob {bundle?.robustAtmBufferPct.toFixed(1)}%
              </span>
              {scenariosOpen ? (
                <ChevronUp className="w-3 h-3" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-3 h-3" aria-hidden="true" />
              )}
            </button>
          )}
        </div>

        {selectedGate && (
          <div className="text-[11px] text-slate-300 flex items-center gap-2 bg-[#101723] border border-[#334155] rounded px-2.5 py-0.5 max-w-full">
            <span className="font-semibold text-[#f8fafc]">{selectedGate.label}:</span>
            <span className="truncate">{selectedGate.detail}</span>
            <button
              type="button"
              onClick={() => setSelectedGateId(null)}
              className="text-[#94a3b8] hover:text-[#f8fafc] text-[10px] ml-1 cursor-pointer"
            >
              Close
            </button>
          </div>
        )}
      </div>

      {/* Expandable Phase 2 Geometry, Dual Expectancy, Volga/Vanna & 10-Scenario Matrix */}
      {scenariosOpen && bundle && (
        <div className="bg-[#090d14] border border-[#1e293b] rounded p-2.5 space-y-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10px] border-b border-[#1e293b] pb-1.5">
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Sym ATM Buf:</span>
              <span className="text-emerald-300 font-semibold">
                {bundle.symmetricAtmBufferPct.toFixed(2)}%
              </span>
              <span className="text-[#94a3b8] ml-1">
                (-{bundle.downsideBufferPct.toFixed(1)}% / +{bundle.upsideBufferPct.toFixed(1)}%)
              </span>
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Robust Intersect:</span>
              <span
                className={
                  bundle.robustAtmBufferPct > 0 ? 'text-cyan-300 font-semibold' : 'text-rose-400 font-semibold'
                }
              >
                {bundle.robustAtmBufferPct.toFixed(2)}%
              </span>
              {bundle.robustLowerBe !== null || bundle.robustUpperBe !== null ? (
                <span className="text-[#94a3b8] ml-1">
                  [{bundle.robustLowerBe !== null ? `$${bundle.robustLowerBe.toFixed(1)}` : 'OPEN'},{' '}
                  {bundle.robustUpperBe !== null ? `$${bundle.robustUpperBe.toFixed(1)}` : 'OPEN'}]
                </span>
              ) : null}
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Fair EV (RV=IV):</span>
              <span className={bundle.fairEvRn >= 0 ? 'text-emerald-300' : 'text-amber-300'}>
                {bundle.fairEvRn >= 0 ? '+' : '-'}${Math.abs(bundle.fairEvRn).toFixed(2)}
              </span>
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">
                Model EV (RV/IV={rvIvRatio.toFixed(2)}):
              </span>
              <span className={bundle.physicalEv >= 0 ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                {bundle.physicalEv >= 0 ? '+' : '-'}${Math.abs(bundle.physicalEv).toFixed(2)}
              </span>
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Tail ES(5%):</span>
              <span className="text-rose-300">
                {bundle.expectedShortfall5Pct >= 0 ? '+' : '-'}$
                {Math.abs(bundle.expectedShortfall5Pct).toFixed(0)}
              </span>
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Volga:</span>
              <span className={bundle.spotGreeks.volga >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                {bundle.spotGreeks.volga >= 0 ? '+' : ''}
                {bundle.spotGreeks.volga.toFixed(2)}
              </span>
            </span>
            <span>
              <span className="text-[#94a3b8] font-sans mr-1">Vanna:</span>
              <span className="text-cyan-300">
                {bundle.spotGreeks.vanna >= 0 ? '+' : ''}
                {bundle.spotGreeks.vanna.toFixed(2)}
              </span>
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse font-mono text-[10px]">
              <thead>
                <tr className="border-b border-[#1e293b] text-[#94a3b8]">
                  <th className="py-1 pr-2 font-sans">Scenario</th>
                  <th className="py-1 px-2 text-right">ATM P&L</th>
                  <th className="py-1 px-2 text-right">Δ Base</th>
                  <th className="py-1 px-2 text-right">Shock P&L</th>
                  <th className="py-1 px-2 text-right">ATM Interval [L, U]</th>
                  <th className="py-1 px-2 text-right">Sym Buf</th>
                  <th className="py-1 pl-2 text-right">ATM Core</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e293b]/50">
                {scenarios.map((s) => {
                  const lStr = s.lower_censored
                    ? 'OPEN'
                    : s.lower_be !== null
                      ? `$${s.lower_be.toFixed(1)}`
                      : '—';
                  const uStr = s.upper_censored
                    ? 'OPEN'
                    : s.upper_be !== null
                      ? `$${s.upper_be.toFixed(1)}`
                      : '—';
                  return (
                    <tr key={s.id} className="hover:bg-[#101723]">
                      <td className="py-1 pr-2 font-sans text-slate-200">{s.label}</td>
                      <td
                        className={`py-1 px-2 text-right ${
                          s.atm_pnl >= 0 ? 'text-emerald-300' : 'text-rose-400'
                        }`}
                      >
                        {s.atm_pnl >= 0 ? '+' : '-'}${Math.abs(s.atm_pnl).toFixed(2)}
                      </td>
                      <td
                        className={`py-1 px-2 text-right ${
                          s.delta_from_baseline >= 0 ? 'text-slate-300' : 'text-amber-300'
                        }`}
                      >
                        {s.delta_from_baseline >= 0 ? '+' : '-'}$
                        {Math.abs(s.delta_from_baseline).toFixed(2)}
                      </td>
                      <td
                        className={`py-1 px-2 text-right ${
                          s.scenario_pnl >= 0 ? 'text-emerald-300' : 'text-rose-400'
                        }`}
                      >
                        {s.scenario_pnl >= 0 ? '+' : '-'}${Math.abs(s.scenario_pnl).toFixed(2)}
                      </td>
                      <td className="py-1 px-2 text-right text-slate-300">
                        {s.passes_atm ? `[${lStr}, ${uStr}]` : 'Red ATM'}
                      </td>
                      <td className="py-1 px-2 text-right text-cyan-300">
                        {s.symmetric_buffer_pct.toFixed(2)}%
                      </td>
                      <td className="py-1 pl-2 text-right">
                        <span
                          className={`px-1.5 py-[1px] rounded text-[9px] font-semibold ${
                            s.passes_atm
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/20 text-rose-300'
                          }`}
                        >
                          {s.passes_atm ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
