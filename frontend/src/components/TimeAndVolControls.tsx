import React, { useEffect } from 'react';
import { Clock, Pause, Play, RotateCcw } from 'lucide-react';
import { defaultRvIvRatio, defaultSpotVolBeta } from '../math/black76';
import { useAppStore } from '../store/useAppStore';

interface Props {
  frontDte: number;
}

function formatOffsetLabel(minutesFwd: number, timeAnchorIso: string | null): string {
  const totalMin = Math.max(0, Math.round(minutesFwd));
  const d = Math.floor(totalMin / 1440);
  const h = Math.floor((totalMin % 1440) / 60);
  const m = totalMin % 60;

  const anchorMs = timeAnchorIso ? Date.parse(timeAnchorIso) : NaN;
  const baseMs = Number.isFinite(anchorMs) ? anchorMs : Date.now();
  const target = new Date(baseMs + totalMin * 60_000);
  const datePart = target.toLocaleDateString('en-US', {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
    timeZone: 'America/New_York',
  });
  const timePart = target.toLocaleTimeString('en-US', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'America/New_York',
  });

  const deltaParts: string[] = [];
  if (d > 0) deltaParts.push(`${d}d`);
  if (h > 0 || d > 0) deltaParts.push(`${h}h`);
  deltaParts.push(`${m}m`);

  return `${datePart}, ${timePart} ET (+${deltaParts.join(' ')})`;
}

export const TimeAndVolControls: React.FC<Props> = ({ frontDte }) => {
  const {
    symbol,
    timeAnchor,
    minutesForward,
    isPlayingTimeLapse,
    tradingHoursOnly,
    pricingMode,
    globalIvOffsetPct,
    spotVolBeta,
    termTiltPct,
    rvIvRatio,
    robustPolicy,
    setField,
    resetAllLegIvs,
  } = useAppStore();

  const maxMinutes = Math.max(15, Math.round(frontDte * 1440));
  const clampedMinutes = Math.min(Math.max(0, minutesForward), maxMinutes);

  // 60 FPS smooth requestAnimationFrame time-lapse animation using floating-point accumulator
  useEffect(() => {
    if (!isPlayingTimeLapse) return;
    let rafId = 0;
    let lastTs = performance.now();
    let floatMin = Math.min(Math.max(0, useAppStore.getState().minutesForward), maxMinutes);

    const stepFrame = (ts: number) => {
      const dtSec = Math.min(0.05, Math.max(0, (ts - lastTs) / 1000));
      lastTs = ts;
      const speedMinPerSec = maxMinutes / 6.0;
      floatMin += speedMinPerSec * dtSec;
      if (floatMin >= maxMinutes) {
        useAppStore.getState().setField('minutesForward', maxMinutes);
        useAppStore.getState().setField('isPlayingTimeLapse', false);
        return;
      }
      const rounded = Math.round(floatMin);
      if (rounded !== useAppStore.getState().minutesForward) {
        useAppStore.getState().setField('minutesForward', rounded);
      }
      rafId = requestAnimationFrame(stepFrame);
    };

    rafId = requestAnimationFrame(stepFrame);
    return () => cancelAnimationFrame(rafId);
  }, [isPlayingTimeLapse, maxMinutes]);

  const assetBeta = defaultSpotVolBeta(symbol);
  const assetRvIv = defaultRvIvRatio(symbol);

  return (
    <section
      aria-label="Time scrubber and volatility surface controls"
      className="border-b border-[#1e293b] bg-[#101723] px-3 py-2.5 space-y-2 select-none shrink-0"
    >
      {/* Row 1: Morph Play/Pause + Time Readout + Smooth Timeline Slider ONLY */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          aria-label={isPlayingTimeLapse ? 'Pause time-lapse' : 'Play time-lapse'}
          onClick={() => {
            if (!isPlayingTimeLapse && clampedMinutes >= maxMinutes) {
              setField('minutesForward', 0);
            }
            setField('isPlayingTimeLapse', !isPlayingTimeLapse);
          }}
          className="h-7 px-2.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 text-[11px] font-medium flex items-center gap-1.5 cursor-pointer shrink-0"
        >
          {isPlayingTimeLapse ? (
            <Pause className="w-3.5 h-3.5" aria-hidden="true" />
          ) : (
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
          )}
          <span>{isPlayingTimeLapse ? 'Pause' : 'Morph'}</span>
        </button>

        <div className="flex items-center gap-1.5 text-[11px] font-mono text-cyan-300 min-w-[215px] shrink-0">
          <Clock className="w-3.5 h-3.5 text-cyan-400 shrink-0" aria-hidden="true" />
          <span>{formatOffsetLabel(clampedMinutes, timeAnchor)}</span>
        </div>

        <div className="flex-1 min-w-[160px] flex items-center">
          <input
            aria-label="Minute-by-minute timeline scrubber"
            type="range"
            min={0}
            max={maxMinutes}
            step={1}
            value={clampedMinutes}
            onPointerDown={() => {
              if (isPlayingTimeLapse) setField('isPlayingTimeLapse', false);
            }}
            onChange={(e) => {
              if (isPlayingTimeLapse) setField('isPlayingTimeLapse', false);
              setField('minutesForward', Number(e.target.value));
            }}
            className="w-full"
          />
        </div>

        <span className="text-[10px] font-mono text-[#94a3b8] shrink-0 hidden sm:inline">
          Exp {frontDte.toFixed(frontDte < 2 ? 2 : 1)}d
        </span>

        <button
          type="button"
          onClick={() => setField('tradingHoursOnly', !tradingHoursOnly)}
          title="Weight regular session minutes (09:30-16:00 ET) at 1.0x vs overnight/weekend at 0.35x, normalized to expiry"
          className={`px-2 py-0.5 rounded border text-[10px] font-medium cursor-pointer shrink-0 ${
            tradingHoursOnly
              ? 'bg-cyan-500/20 border-cyan-500/40 text-cyan-300'
              : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
          }`}
        >
          Trading Hrs
        </button>

        {pricingMode === 'optionstrat' && (
          <span className="px-1.5 py-0.5 rounded bg-purple-500/20 border border-purple-500/40 text-purple-300 text-[10px] font-mono shrink-0">
            Flat IV (Mid / β=0)
          </span>
        )}
      </div>

      {/* Row 2: Volatility Controls (Global IV Offset, Spot-Vol Beta, Term-Structure Tilt) */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center pt-1.5 border-t border-[#1e293b]/60 text-[11px]">
        {/* Global IV Offset */}
        <div className="md:col-span-4 flex items-center gap-2">
          <span className="text-[#94a3b8] shrink-0">Global IV:</span>
          <input
            aria-label="Global implied volatility offset"
            type="range"
            min={-15}
            max={15}
            step={0.1}
            value={globalIvOffsetPct}
            onChange={(e) => setField('globalIvOffsetPct', Number(e.target.value))}
            className="flex-1"
          />
          <span
            className={`w-12 text-right font-mono font-semibold ${
              globalIvOffsetPct === 0 ? 'text-slate-300' : 'text-amber-300'
            }`}
          >
            {globalIvOffsetPct >= 0 ? '+' : ''}
            {globalIvOffsetPct.toFixed(1)}%
          </span>
        </div>

        {/* Spot-Vol Correlation Beta */}
        <div className="md:col-span-4 flex items-center gap-2">
          <span className="text-[#94a3b8] shrink-0">Spot-Vol β:</span>
          <input
            aria-label="Spot-volatility correlation beta"
            type="range"
            min={-2.5}
            max={0.5}
            step={0.1}
            value={spotVolBeta}
            onChange={(e) => {
              setField('betaUserOverridden', true);
              setField('spotVolBeta', Number(e.target.value));
            }}
            className="flex-1"
          />
          <span className="w-10 text-right font-mono font-semibold text-cyan-300">
            {spotVolBeta.toFixed(2)}
          </span>
          <button
            type="button"
            onClick={() => {
              setField('betaUserOverridden', true);
              setField('spotVolBeta', spotVolBeta === 0 ? assetBeta : 0.0);
            }}
            title={`Toggle between β = 0.0 (Constant IV) and β = ${assetBeta.toFixed(2)} (Asset-class default)`}
            className={`px-1.5 py-0.5 rounded border text-[10px] font-mono cursor-pointer ${
              spotVolBeta === 0
                ? 'bg-purple-500/20 border-purple-500/40 text-purple-300'
                : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
            }`}
          >
            {spotVolBeta === 0 ? 'β=0 Const' : 'Set β=0'}
          </button>
        </div>

        {/* Term-Structure Tilt + Reset All IVs */}
        <div className="md:col-span-4 flex items-center gap-2">
          <span
            className="text-[#94a3b8] shrink-0"
            title="Shift front-month IV relative to back-month IV (simulates event crush or term steepening)"
          >
            Term Tilt:
          </span>
          <input
            aria-label="Term-structure IV tilt"
            type="range"
            min={-10}
            max={10}
            step={0.2}
            value={termTiltPct}
            onChange={(e) => setField('termTiltPct', Number(e.target.value))}
            className="flex-1"
          />
          <span className="w-11 text-right font-mono text-slate-300">
            {termTiltPct >= 0 ? '+' : ''}
            {termTiltPct.toFixed(1)}%
          </span>
          <button
            type="button"
            onClick={resetAllLegIvs}
            title="Reset Global IV, Term Tilt, and all Per-Leg IV sliders to live calibrated chain IV"
            className="px-2 py-0.5 rounded bg-[#090d14] hover:bg-[#172133] border border-[#1e293b] text-[10px] text-[#94a3b8] hover:text-[#f8fafc] flex items-center gap-1 cursor-pointer shrink-0"
          >
            <RotateCcw className="w-3 h-3" aria-hidden="true" />
            <span>Reset IV</span>
          </button>
        </div>
      </div>

      {/* Row 3: Fat-Tailed VRP Physical Vol Assumption (RV/IV) & Research Policy Mode */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center pt-1.5 border-t border-[#1e293b]/60 text-[11px]">
        <div className="md:col-span-6 flex items-center gap-2">
          <span
            className="text-[#94a3b8] shrink-0"
            title="Fat-Tailed Skewed Student-t (df=5, skew=-0.35) physical volatility ratio RV/IV for VRP Physical EV & POP (default 0.80 indices, 0.90 single stocks)"
          >
            VRP RV/IV (t₅):
          </span>
          <input
            aria-label="Physical realized to implied volatility ratio"
            type="range"
            min={0.5}
            max={1.5}
            step={0.05}
            value={rvIvRatio}
            onChange={(e) => {
              setField('rvIvUserOverridden', true);
              setField('rvIvRatio', Number(e.target.value));
            }}
            className="flex-1"
          />
          <span className="w-10 text-right font-mono font-semibold text-cyan-300">
            {rvIvRatio.toFixed(2)}
          </span>
          <button
            type="button"
            onClick={() => {
              setField('rvIvUserOverridden', false);
              setField('rvIvRatio', assetRvIv);
            }}
            className={`px-1.5 py-0.5 rounded border text-[10px] font-mono cursor-pointer ${
              Math.abs(rvIvRatio - assetRvIv) < 0.01
                ? 'bg-amber-500/15 border-amber-500/40 text-amber-300'
                : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
            }`}
          >
            {assetRvIv.toFixed(2)} VRP
          </button>
          <button
            type="button"
            onClick={() => {
              setField('rvIvUserOverridden', true);
              setField('rvIvRatio', 1.0);
            }}
            className={`px-1.5 py-0.5 rounded border text-[10px] font-mono cursor-pointer ${
              Math.abs(rvIvRatio - 1.0) < 0.01
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
            }`}
          >
            1.00 Fair
          </button>
        </div>

        <div className="md:col-span-6 flex items-center justify-end gap-2">
          <span className="text-[#94a3b8] shrink-0">Research Mode:</span>
          <div
            role="group"
            aria-label="Volatility research mode"
            className="inline-flex items-center bg-[#090d14] border border-[#1e293b] rounded p-0.5 text-[10px]"
          >
            <button
              type="button"
              onClick={() => setField('robustPolicy', 'iv_robust')}
              title="Core near-ATM profit survives parallel IV, tenor twist, skew, and spot-vol shocks"
              className={`px-2 py-0.5 rounded font-medium cursor-pointer ${
                robustPolicy === 'iv_robust'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              IV-Robust
            </button>
            <button
              type="button"
              onClick={() => setField('robustPolicy', 'long_vol_convexity')}
              title="Low weighted vega + positive portfolio Volga + controlled Vanna, inspecting each scenario individually"
              className={`px-2 py-0.5 rounded font-medium cursor-pointer ${
                robustPolicy === 'long_vol_convexity'
                  ? 'bg-purple-500/25 text-purple-300'
                  : 'text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              Long-Vol Convexity
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
