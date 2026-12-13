import React, { useState } from 'react';
import { AlertTriangle, CheckCircle2, ShieldCheck, XCircle } from 'lucide-react';
import { TruthAuditResult, TruthGate } from '../math/black76';

interface Props {
  audit: TruthAuditResult;
}

export const TruthAuditBar: React.FC<Props> = ({ audit }) => {
  const [selectedGate, setSelectedGate] = useState<TruthGate | null>(null);

  if (!audit || !audit.gates || audit.gates.length === 0) {
    return null;
  }

  const overallCls =
    audit.overall === 'PASS'
      ? 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30'
      : audit.overall === 'WARN'
        ? 'text-amber-300 bg-amber-500/10 border-amber-500/30'
        : 'text-rose-400 bg-rose-500/15 border-rose-500/40';

  return (
    <div className="border-b border-[#1e293b] bg-[#0c121d] px-3 py-1.5 select-none shrink-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-semibold ${overallCls}`}
          >
            <ShieldCheck className="w-3 h-3" aria-hidden="true" />
            <span>Truth Audit {audit.pass_count}/6</span>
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
                onClick={() => setSelectedGate(isSelected ? null : gate)}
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
        </div>

        {selectedGate && (
          <div className="text-[11px] text-slate-300 flex items-center gap-2 bg-[#101723] border border-[#334155] rounded px-2.5 py-0.5 max-w-full">
            <span className="font-semibold text-[#f8fafc]">{selectedGate.label}:</span>
            <span className="truncate">{selectedGate.detail}</span>
            <button
              type="button"
              onClick={() => setSelectedGate(null)}
              className="text-[#94a3b8] hover:text-[#f8fafc] text-[10px] ml-1 cursor-pointer"
            >
              Close
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
