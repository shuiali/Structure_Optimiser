import React, { useMemo } from 'react';
import { Lock, Minus, Plus, RotateCcw, Trash2, Unlock } from 'lucide-react';
import {
  ActiveLeg,
  EvalParams,
  black76GreeksScalar,
  effectiveDecayDays,
  forwardVarianceConservedIv,
  projectForward,
} from '../math/black76';
import { useAppStore } from '../store/useAppStore';

interface Props {
  evalParams: EvalParams;
}

export const LegBuilderDock: React.FC<Props> = ({ evalParams }) => {
  const {
    activeLegs,
    chain,
    expirations,
    useRealisticSlippage,
    pendingContractSubstitution,
    contractNotice,
    setField,
    updateLeg,
    changeLegContract,
    confirmPendingContractSubstitution,
    dismissPendingContractSubstitution,
    addCustomLeg,
    removeLeg,
  } = useAppStore();

  // Map available strikes per (expiration, right) in loaded chain so options match exact contracts
  const strikesByExpRight = useMemo(() => {
    const map = new Map<string, number[]>();
    for (const c of chain) {
      const key = `${c.expiration}|${c.right}`;
      const arr = map.get(key) ?? [];
      arr.push(c.strike);
      map.set(key, arr);
    }
    for (const [k, arr] of map.entries()) {
      map.set(
        k,
        Array.from(new Set(arr)).sort((a, b) => a - b)
      );
    }
    return map;
  }, [chain]);

  const activeEnabled = activeLegs.filter((l) => l.enabled && l.qty !== 0);
  const dtes = activeEnabled.map((l) => l.dte);
  const minDte = dtes.length ? Math.min(...dtes) : 1;
  const maxDte = dtes.length ? Math.max(...dtes) : 30;
  const dteSpan = Math.max(maxDte - minDte, 1);
  const multiExp = new Set(dtes).size > 1;
  const frontLegs = activeEnabled.filter((l) => Math.abs(l.dte - minDte) < 1e-6);
  const frontExp = frontLegs[0]?.expiration;
  const frontAtmIv =
    (frontExp && evalParams.curve?.expirations?.[frontExp]?.atm_iv) ||
    (frontLegs.length
      ? frontLegs.reduce((acc, l) => acc + l.currentIvPct / 100.0, 0.0) / frontLegs.length
      : 0.2);

  const computeLegLiveGreeks = (l: ActiveLeg) => {
    const effDaysFwd = effectiveDecayDays(
      evalParams.daysForward,
      l.dte,
      evalParams.tradingHoursOnly,
      evalParams.timeAnchorIso
    );
    const remDte = Math.max(l.dte - effDaysFwd, 0.0);
    const { F, dF_dS, carryRate, r } = projectForward(
      evalParams.curve,
      l.expiration,
      l.dte,
      evalParams.spot,
      evalParams.daysForward
    );
    const legIvDec = l.currentIvPct / 100.0;
    let effSigma = legIvDec;
    if (!l.ivLocked && evalParams.pricingMode !== 'optionstrat') {
      const backAtmIv = evalParams.curve?.expirations?.[l.expiration]?.atm_iv ?? null;
      const baseIv = forwardVarianceConservedIv(
        legIvDec,
        l.dte,
        minDte,
        frontAtmIv,
        effDaysFwd,
        backAtmIv
      );
      const tiltWeight = multiExp ? 1.0 - 2.0 * ((l.dte - minDte) / dteSpan) : 0.0;
      effSigma = Math.min(
        2.5,
        Math.max(
          0.01,
          baseIv + evalParams.globalIvOffsetPct / 100.0 + (evalParams.termTiltPct / 100.0) * tiltWeight
        )
      );
    }
    return black76GreeksScalar(F, l.strike, remDte, effSigma, l.right, r, dF_dS, carryRate);
  };

  const stepStrike = (leg: ActiveLeg, dir: -1 | 1) => {
    const list = strikesByExpRight.get(`${leg.expiration}|${leg.right}`) ?? [leg.strike];
    const idx = list.findIndex((s) => Math.abs(s - leg.strike) < 1e-4);
    if (idx >= 0) {
      const nextIdx = Math.min(list.length - 1, Math.max(0, idx + dir));
      changeLegContract(leg.uid, leg.expiration, list[nextIdx], leg.right);
    } else {
      changeLegContract(leg.uid, leg.expiration, leg.strike + dir * 2, leg.right);
    }
  };

  return (
    <section
      aria-label="Option leg builder and per-leg IV matrix"
      className="bg-[#101723] flex flex-col shrink-0 select-none pb-6"
    >
      {/* Dock Toolbar */}
      <div className="px-3 py-1.5 bg-[#0c121d] border-b border-[#1e293b] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold text-[#f8fafc]">
            Leg Matrix & Per-Leg IV Surface ({activeLegs.length} legs)
          </span>
          <label className="flex items-center gap-1.5 text-[10px] text-[#94a3b8] cursor-pointer">
            <input
              type="checkbox"
              checked={useRealisticSlippage}
              onChange={(e) => setField('useRealisticSlippage', e.target.checked)}
              className="rounded border-[#334155] bg-[#090d14] accent-emerald-500"
            />
            <span>Include Exit Bid/Ask Slippage (15%)</span>
          </label>
        </div>

        <button
          type="button"
          onClick={addCustomLeg}
          disabled={chain.length === 0 || activeLegs.length >= 10}
          className="h-6 px-2.5 rounded bg-[#172133] hover:bg-[#1e293b] disabled:opacity-40 border border-[#334155] text-[11px] font-medium text-emerald-300 flex items-center gap-1 cursor-pointer"
        >
          <Plus className="w-3 h-3" aria-hidden="true" />
          <span>Add Leg</span>
        </button>
      </div>

      {/* Explicit Contract Substitution Confirmation / Missing Contract Notice */}
      {pendingContractSubstitution && (
        <div
          role="alert"
          className="px-3 py-1.5 bg-amber-500/12 border-b border-amber-500/35 flex flex-wrap items-center justify-between gap-2 text-[11px]"
        >
          <div className="text-amber-200">
            Exact contract{' '}
            <span className="font-mono font-semibold">
              {pendingContractSubstitution.requested.expiration}{' '}
              {pendingContractSubstitution.requested.strike}
              {pendingContractSubstitution.requested.right}
            </span>{' '}
            is not in the loaded chain. Nearest available is{' '}
            <span className="font-mono font-semibold text-amber-100">
              {pendingContractSubstitution.candidate.expiration}{' '}
              {pendingContractSubstitution.candidate.strike}
              {pendingContractSubstitution.candidate.right}
            </span>{' '}
            (ΔK ${pendingContractSubstitution.distance.toFixed(2)}, bid/ask{' '}
            {pendingContractSubstitution.candidate.bid.toFixed(2)}/
            {pendingContractSubstitution.candidate.ask.toFixed(2)}, IV{' '}
            {(
              pendingContractSubstitution.candidate.iv > 2.5
                ? pendingContractSubstitution.candidate.iv
                : pendingContractSubstitution.candidate.iv * 100
            ).toFixed(1)}
            %
            {pendingContractSubstitution.isTie ? ', equidistant tie' : ''}
            {pendingContractSubstitution.isStale ? ', stale/one-sided quote' : ''}).
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={confirmPendingContractSubstitution}
              className="px-2 py-0.5 rounded bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/50 text-amber-100 font-semibold cursor-pointer"
            >
              Confirm Substitution
            </button>
            <button
              type="button"
              onClick={dismissPendingContractSubstitution}
              className="px-2 py-0.5 rounded bg-[#090d14] hover:bg-[#172133] border border-[#334155] text-slate-300 cursor-pointer"
            >
              Keep Current Leg
            </button>
          </div>
        </div>
      )}
      {!pendingContractSubstitution && contractNotice && (
        <div
          role="status"
          className="px-3 py-1.5 bg-rose-500/10 border-b border-rose-500/30 flex items-center justify-between gap-2 text-[11px] text-rose-200"
        >
          <span>{contractNotice}</span>
          <button
            type="button"
            onClick={dismissPendingContractSubstitution}
            className="px-2 py-0.5 rounded bg-[#090d14] border border-[#334155] text-slate-300 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Dense Aligned Leg Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-[11px]">
          <thead className="sticky top-0 z-10 bg-[#090d14] border-b border-[#1e293b] text-[10px] text-[#94a3b8]">
            <tr>
              <th className="py-1 px-2 w-7">On</th>
              <th className="py-1 px-1.5 w-24">Side / Qty</th>
              <th className="py-1 px-1.5">Expiration</th>
              <th className="py-1 px-1.5">Strike</th>
              <th className="py-1 px-1.5 w-14">Right</th>
              <th className="py-1 px-1.5 text-right">Fill ($)</th>
              <th className="py-1 px-1.5 text-right">Bid / Ask</th>
              <th className="py-1 px-2 min-w-[188px]">Individual Leg IV (%)</th>
              <th className="py-1 px-1.5 text-right">Δ</th>
              <th className="py-1 px-1.5 text-right">Θ/d</th>
              <th className="py-1 px-1.5 text-right">ν / Wν</th>
              <th className="py-1 px-1.5 text-right hidden xl:table-cell">Vg / Vn</th>
              <th className="py-1 px-2 w-8 text-right" />
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1e293b]/60 font-mono">
            {activeLegs.length === 0 ? (
              <tr>
                <td colSpan={13} className="py-8 text-center font-sans text-[#94a3b8]">
                  Select a discovered structure on the left or click "+ Add Leg" to build from scratch.
                </td>
              </tr>
            ) : (
              activeLegs.map((leg) => {
                const g = computeLegLiveGreeks(leg);
                const strikes =
                  strikesByExpRight.get(`${leg.expiration}|${leg.right}`) ?? [leg.strike];
                const strikesWithCurrent = strikes.some((s) => Math.abs(s - leg.strike) < 1e-4)
                  ? strikes
                  : [...strikes, leg.strike].sort((a, b) => a - b);
                const ivDiff = leg.currentIvPct - leg.baseIvPct;
                const isLong = leg.qty > 0;

                return (
                  <tr
                    key={leg.uid}
                    className={`transition ${
                      leg.enabled ? 'hover:bg-[#172133]/50' : 'opacity-45 bg-[#090d14]/60'
                    }`}
                  >
                    {/* Enabled Toggle */}
                    <td className="py-1 px-2">
                      <input
                        aria-label={`Enable leg ${leg.symbol}`}
                        type="checkbox"
                        checked={leg.enabled}
                        onChange={(e) => updateLeg(leg.uid, { enabled: e.target.checked })}
                        className="accent-emerald-500 cursor-pointer"
                      />
                    </td>

                    {/* Side & Qty Stepper */}
                    <td className="py-1 px-1.5">
                      <div className="inline-flex items-center gap-1 bg-[#090d14] border border-[#1e293b] rounded px-1 py-0.5">
                        <button
                          type="button"
                          aria-label="Decrease leg quantity"
                          onClick={() => {
                            let next = leg.qty - 1;
                            if (next === 0) next = -1;
                            const clamped = Math.max(-10, next);
                            const patch: Partial<ActiveLeg> = { qty: clamped };
                            if (Math.sign(clamped) !== Math.sign(leg.qty)) {
                              const halfSp = Math.max(0, (leg.ask - leg.bid) * 0.5);
                              const oldDef = leg.mid + (leg.qty > 0 ? 0.3 * halfSp : -0.3 * halfSp);
                              if (Math.abs(leg.entryPrice - oldDef) < 0.025) {
                                patch.entryPrice = Number(
                                  (leg.mid + (clamped > 0 ? 0.3 * halfSp : -0.3 * halfSp)).toFixed(4)
                                );
                              }
                            }
                            updateLeg(leg.uid, patch);
                          }}
                          className="p-0.5 hover:bg-[#1e293b] rounded text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
                        >
                          <Minus className="w-2.5 h-2.5" />
                        </button>
                        <span
                          className={`min-w-[34px] text-center font-bold text-[11px] ${
                            isLong ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {isLong ? `+${leg.qty}` : leg.qty}
                        </span>
                        <button
                          type="button"
                          aria-label="Increase leg quantity"
                          onClick={() => {
                            let next = leg.qty + 1;
                            if (next === 0) next = 1;
                            const clamped = Math.min(10, next);
                            const patch: Partial<ActiveLeg> = { qty: clamped };
                            if (Math.sign(clamped) !== Math.sign(leg.qty)) {
                              const halfSp = Math.max(0, (leg.ask - leg.bid) * 0.5);
                              const oldDef = leg.mid + (leg.qty > 0 ? 0.3 * halfSp : -0.3 * halfSp);
                              if (Math.abs(leg.entryPrice - oldDef) < 0.025) {
                                patch.entryPrice = Number(
                                  (leg.mid + (clamped > 0 ? 0.3 * halfSp : -0.3 * halfSp)).toFixed(4)
                                );
                              }
                            }
                            updateLeg(leg.uid, patch);
                          }}
                          className="p-0.5 hover:bg-[#1e293b] rounded text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
                        >
                          <Plus className="w-2.5 h-2.5" />
                        </button>
                      </div>
                    </td>

                    {/* Expiration Dropdown */}
                    <td className="py-1 px-1.5">
                      <select
                        aria-label="Leg expiration"
                        value={leg.expiration}
                        onChange={(e) =>
                          changeLegContract(leg.uid, e.target.value, leg.strike, leg.right)
                        }
                        className="h-6 bg-[#090d14] border border-[#1e293b] rounded px-1.5 text-[11px] text-[#f8fafc] focus:outline-none focus:border-cyan-400"
                      >
                        {expirations.length > 0 ? (
                          expirations.map((ex) => (
                            <option key={ex.exp} value={ex.exp}>
                              {ex.exp.slice(5)} ({ex.dte.toFixed(ex.dte < 1 ? 1 : 0)}d)
                            </option>
                          ))
                        ) : (
                          <option value={leg.expiration}>
                            {leg.expiration.slice(5)} ({leg.dte.toFixed(0)}d)
                          </option>
                        )}
                      </select>
                    </td>

                    {/* Strike Stepper + Dropdown */}
                    <td className="py-1 px-1.5">
                      <div className="inline-flex items-center gap-0.5">
                        <button
                          type="button"
                          aria-label="Step strike down"
                          onClick={() => stepStrike(leg, -1)}
                          className="h-6 px-1 rounded bg-[#090d14] hover:bg-[#1e293b] border border-[#1e293b] text-[#94a3b8] cursor-pointer"
                        >
                          -
                        </button>
                        <select
                          aria-label="Leg strike"
                          value={leg.strike}
                          onChange={(e) =>
                            changeLegContract(
                              leg.uid,
                              leg.expiration,
                              Number(e.target.value),
                              leg.right
                            )
                          }
                          className="h-6 bg-[#090d14] border border-[#1e293b] rounded px-1 text-[11px] text-[#f8fafc] focus:outline-none focus:border-cyan-400"
                        >
                          {strikesWithCurrent.map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          aria-label="Step strike up"
                          onClick={() => stepStrike(leg, 1)}
                          className="h-6 px-1 rounded bg-[#090d14] hover:bg-[#1e293b] border border-[#1e293b] text-[#94a3b8] cursor-pointer"
                        >
                          +
                        </button>
                      </div>
                    </td>

                    {/* Call / Put Toggle */}
                    <td className="py-1 px-1.5">
                      <button
                        type="button"
                        onClick={() =>
                          changeLegContract(
                            leg.uid,
                            leg.expiration,
                            leg.strike,
                            leg.right === 'C' ? 'P' : 'C'
                          )
                        }
                        className={`h-6 px-2 rounded border font-bold text-[11px] cursor-pointer ${
                          leg.right === 'C'
                            ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                            : 'bg-amber-500/15 border-amber-500/40 text-amber-300'
                        }`}
                      >
                        {leg.right === 'C' ? 'CALL' : 'PUT'}
                      </button>
                    </td>

                    {/* Editable Entry Price */}
                    <td className="py-1 px-1.5 text-right">
                      <input
                        aria-label="Editable leg entry fill price"
                        type="number"
                        step={0.01}
                        min={0.01}
                        value={leg.entryPrice}
                        onChange={(e) =>
                          updateLeg(leg.uid, { entryPrice: Math.max(0, Number(e.target.value)) })
                        }
                        className="w-15 h-6 px-1 text-right bg-[#090d14] border border-[#1e293b] rounded text-[11px] text-[#f8fafc] focus:outline-none focus:border-cyan-400"
                      />
                    </td>

                    {/* Live Bid / Ask */}
                    <td className="py-1 px-1.5 text-right text-[#94a3b8] whitespace-nowrap">
                      {leg.bid.toFixed(2)}/{leg.ask.toFixed(2)}
                    </td>

                    {/* Per-Leg IV Slider + 0.1% Numeric Input + Lock + Reset */}
                    <td className="py-1 px-2">
                      <div className="flex items-center gap-1.5">
                        <input
                          aria-label={`Implied volatility slider for ${leg.symbol}`}
                          type="range"
                          min={Math.max(4, Math.floor(leg.baseIvPct - 20))}
                          max={Math.min(180, Math.ceil(leg.baseIvPct + 30))}
                          step={0.1}
                          value={Number(leg.currentIvPct.toFixed(2))}
                          onChange={(e) =>
                            updateLeg(leg.uid, { currentIvPct: Number(e.target.value) })
                          }
                          className="w-22"
                        />
                        <input
                          aria-label={`Implied volatility numeric input for ${leg.symbol}`}
                          type="number"
                          step={0.1}
                          min={1}
                          max={250}
                          value={Number(leg.currentIvPct.toFixed(2))}
                          onChange={(e) =>
                            updateLeg(leg.uid, {
                              currentIvPct: Math.max(1, Number(e.target.value)),
                            })
                          }
                          className={`w-13 h-5.5 px-1 text-right rounded bg-[#090d14] border text-[10px] focus:outline-none ${
                            Math.abs(ivDiff) > 0.05
                              ? 'border-amber-500/50 text-amber-300'
                              : 'border-[#1e293b] text-[#f8fafc]'
                          }`}
                        />
                        <button
                          type="button"
                          aria-label={leg.ivLocked ? 'Unlock leg IV' : 'Lock leg IV'}
                          onClick={() => updateLeg(leg.uid, { ivLocked: !leg.ivLocked })}
                          title={
                            leg.ivLocked
                              ? 'IV Locked (ignores global IV & spot-vol shifts)'
                              : 'Lock this leg IV steady while shifting other legs'
                          }
                          className={`p-1 rounded border cursor-pointer ${
                            leg.ivLocked
                              ? 'bg-amber-500/20 border-amber-500/50 text-amber-300'
                              : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                          }`}
                        >
                          {leg.ivLocked ? (
                            <Lock className="w-2.5 h-2.5" />
                          ) : (
                            <Unlock className="w-2.5 h-2.5" />
                          )}
                        </button>
                        {Math.abs(ivDiff) > 0.05 && (
                          <button
                            type="button"
                            aria-label="Reset leg IV to market"
                            onClick={() => updateLeg(leg.uid, { currentIvPct: leg.baseIvPct })}
                            title={`Reset to calibrated chain IV (${leg.baseIvPct.toFixed(1)}%)`}
                            className="p-1 rounded bg-[#090d14] border border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
                          >
                            <RotateCcw className="w-2.5 h-2.5" />
                          </button>
                        )}
                      </div>
                    </td>

                    {/* Position-scaled Leg Greeks */}
                    <td className="py-1 px-1.5 text-right text-[#f8fafc]">
                      {(g.delta * leg.qty * 100).toFixed(1)}
                    </td>
                    <td
                      className={`py-1 px-1.5 text-right ${
                        g.theta * leg.qty >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {g.theta * leg.qty >= 0 ? '+' : ''}
                      {(g.theta * leg.qty * 100).toFixed(1)}
                    </td>
                    <td className="py-1 px-1.5 text-right text-slate-300 whitespace-nowrap">
                      {(g.vega * leg.qty * 100).toFixed(0)} /{' '}
                      <span className="text-cyan-300">
                        {(g.weightedVega * leg.qty * 100).toFixed(0)}
                      </span>
                    </td>
                    <td className="py-1 px-1.5 text-right text-slate-400 whitespace-nowrap hidden xl:table-cell">
                      <span className={g.volga * leg.qty >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                        {(g.volga * leg.qty * 100).toFixed(1)}
                      </span>{' '}
                      /{' '}
                      <span className="text-cyan-200">{(g.vanna * leg.qty * 100).toFixed(1)}</span>
                    </td>

                    {/* Remove Leg */}
                    <td className="py-1 px-2 text-right">
                      <button
                        type="button"
                        aria-label={`Remove leg ${leg.symbol}`}
                        onClick={() => removeLeg(leg.uid)}
                        className="p-1 rounded hover:bg-rose-500/20 text-[#94a3b8] hover:text-rose-400 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
};
