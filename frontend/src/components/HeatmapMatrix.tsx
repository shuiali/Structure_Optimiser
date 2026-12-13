import React, { useMemo, useState } from 'react';
import { ActiveLeg, EvalParams, evaluatePositionAtPoint } from '../math/black76';

interface Props {
  legs: ActiveLeg[];
  evalParams: EvalParams;
  frontDte: number;
  capital: number | null;
  sd1Move: number;
}

export const HeatmapMatrix: React.FC<Props> = ({
  legs,
  evalParams,
  frontDte,
  capital,
  sd1Move,
}) => {
  const [showPct, setShowPct] = useState(false);

  const matrix = useMemo(() => {
    const spot = evalParams.spot;
    const cols = 10;
    const rows = 15;
    const enabled = legs.filter((l) => l.enabled && l.qty !== 0);
    const frontExp = enabled.length
      ? enabled.reduce((best, l) => (l.dte < best.dte ? l : best)).expiration
      : null;
    const curveIv = frontExp ? evalParams.curve?.expirations?.[frontExp]?.atm_iv : undefined;
    const sigmaRef = Math.min(0.75, Math.max(0.08, curveIv && curveIv > 1e-6 ? curveIv : 0.2));
    const sd1Front = Math.max(
      sd1Move,
      spot * sigmaRef * Math.sqrt(Math.max(frontDte, 0.25) / 365.0)
    );
    const halfSpan = Math.max(spot * 0.055, sd1Front * 2.2);

    const anchorParsed = evalParams.timeAnchorIso ? Date.parse(evalParams.timeAnchorIso) : NaN;
    const baseMs = Number.isFinite(anchorParsed) ? anchorParsed : Date.now();
    const timeSteps: { days: number; label: string; isExpiry: boolean }[] = [];
    for (let c = 0; c < cols; c++) {
      const frac = c / (cols - 1);
      const d = frac * frontDte;
      const dt = new Date(baseMs + d * 86_400_000);
      const md = dt.toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
        timeZone: 'America/New_York',
      });
      const hm = dt.toLocaleTimeString('en-US', {
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
        timeZone: 'America/New_York',
      });
      timeSteps.push({
        days: d,
        label:
          c === 0
            ? 'Now'
            : c === cols - 1
              ? `Exp (${frontDte.toFixed(1)}d)`
              : `${md} ${hm} ET`,
        isExpiry: c === cols - 1,
      });
    }

    const priceRows: { price: number; pctMove: number; cells: { pnl: number; roc: number | null }[] }[] = [];
    let maxAbsPnl = 10.0;

    // Top row = highest price, center row = spot, bottom row = lowest price
    for (let r = 0; r < rows; r++) {
      const frac = 1 - (2 * r) / (rows - 1); // +1 down to -1
      const p = spot + frac * halfSpan;
      const pctMove = ((p - spot) / spot) * 100.0;
      const cells: { pnl: number; roc: number | null }[] = [];
      for (const ts of timeSteps) {
        const pt = evaluatePositionAtPoint(legs, p, ts.days, evalParams);
        const roc =
          capital !== null && capital > 0 ? (pt.pnl / Math.max(capital, 50.0)) * 100.0 : null;
        if (Math.abs(pt.pnl) > maxAbsPnl) maxAbsPnl = Math.abs(pt.pnl);
        cells.push({ pnl: pt.pnl, roc });
      }
      priceRows.push({ price: p, pctMove, cells });
    }

    return { timeSteps, priceRows, maxAbsPnl };
  }, [legs, evalParams, frontDte, capital, sd1Move]);

  const effectiveBeta = evalParams.pricingMode === 'optionstrat' ? 0.0 : evalParams.spotVolBeta;

  return (
    <div className="flex-1 min-h-0 overflow-auto p-2.5 bg-[#090d14]">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] text-[#94a3b8]">
          Date × Underlying Price Matrix (Implied-Forward Black-76, β = {effectiveBeta.toFixed(2)}
          {evalParams.pricingMode === 'optionstrat' ? ', OptionStrat' : ''})
        </span>
        <div className="flex items-center gap-1 bg-[#101723] border border-[#1e293b] rounded p-0.5 text-[10px]">
          <button
            type="button"
            onClick={() => setShowPct(false)}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              !showPct ? 'bg-[#1e293b] text-[#f8fafc] font-semibold' : 'text-[#94a3b8]'
            }`}
          >
            $ P&L
          </button>
          <button
            type="button"
            onClick={() => setShowPct(true)}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              showPct ? 'bg-[#1e293b] text-[#f8fafc] font-semibold' : 'text-[#94a3b8]'
            }`}
          >
            % Capital
          </button>
        </div>
      </div>

      <table className="w-full border-collapse font-mono text-[10px]">
        <thead>
          <tr className="border-b border-[#1e293b] text-[#94a3b8]">
            <th className="py-1 px-2 text-left bg-[#0c121d] sticky left-0">Price / Move</th>
            {matrix.timeSteps.map((ts, idx) => (
              <th key={idx} className="py-1 px-1.5 text-right font-medium">
                {ts.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[#1e293b]/50">
          {matrix.priceRows.map((row, rIdx) => {
            const isSpotRow = Math.abs(row.pctMove) < 0.05;
            return (
              <tr
                key={rIdx}
                className={isSpotRow ? 'ring-1 ring-amber-400/70' : ''}
              >
                <td className="py-1 px-2 bg-[#0c121d] sticky left-0 whitespace-nowrap border-r border-[#1e293b]">
                  <span className={isSpotRow ? 'text-amber-300 font-bold' : 'text-[#f8fafc]'}>
                    ${row.price.toFixed(2)}
                  </span>
                  <span className="text-[#94a3b8] ml-1.5">
                    ({row.pctMove >= 0 ? '+' : ''}
                    {row.pctMove.toFixed(1)}%)
                  </span>
                </td>
                {row.cells.map((cell, cIdx) => {
                  const intensity = Math.min(0.52, (Math.abs(cell.pnl) / matrix.maxAbsPnl) * 0.55 + 0.05);
                  const bg =
                    cell.pnl >= 0
                      ? `rgba(16, 185, 129, ${intensity.toFixed(3)})`
                      : `rgba(244, 63, 94, ${intensity.toFixed(3)})`;
                  const txtColor = cell.pnl >= 0 ? 'text-emerald-200' : 'text-rose-200';
                  return (
                    <td
                      key={cIdx}
                      style={{ backgroundColor: bg }}
                      className={`py-1 px-1.5 text-right ${txtColor}`}
                    >
                      {showPct
                        ? cell.roc !== null
                          ? `${cell.roc >= 0 ? '+' : ''}${cell.roc.toFixed(1)}%`
                          : 'N/A'
                        : `${cell.pnl >= 0 ? '+' : '-'}$${Math.abs(cell.pnl).toFixed(0)}`}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};
