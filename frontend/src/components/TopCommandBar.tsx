import React, { useState } from 'react';
import {
  ChevronDown,
  KeyRound,
  Layers,
  Radar,
  RefreshCw,
} from 'lucide-react';
import { defaultRvIvRatio, defaultSpotVolBeta } from '../math/black76';
import { useAppStore } from '../store/useAppStore';

export const TopCommandBar: React.FC = () => {
  const {
    symbol,
    source,
    termRegime,
    syntheticSpot,
    dividendAmount,
    clientSecret,
    refreshToken,
    hasEnvCredentials,
    minDte,
    maxDte,
    holdDays,
    maxCapital,
    minBandSigma,
    isScanning,
    spot,
    dataSource,
    liveOnly,
    quoteHygiene,
    contractsLoaded,
    expirations,
    setField,
    runScan,
  } = useAppStore();

  const [credOpen, setCredOpen] = useState(false);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      runScan();
    }
  };

  return (
    <header className="sticky top-0 z-30 border-b border-[#1e293b] surface-glass select-none shrink-0">
      {/* Primary 52px Command Row */}
      <div className="h-[52px] px-3.5 flex items-center justify-between gap-2 overflow-x-auto">
        {/* Brand + Live Ticker Readout */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="flex items-center gap-2">
            <div className="w-6.5 h-6.5 rounded-md bg-gradient-to-br from-emerald-500/25 to-cyan-500/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400 shadow-[0_0_12px_rgba(16,185,129,0.18)]">
              <Layers className="w-3.5 h-3.5" aria-hidden="true" />
            </div>
            <span className="font-bold text-[13px] tracking-tight text-[#f8fafc]">
              Option Architect
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-md bg-[#070b12] text-emerald-400 border border-[#1e293b]">
              v3.3
            </span>
          </div>

          <div className="h-5 w-px bg-[#1e293b]" />

          {/* Ticker Input */}
          <div className="flex items-center bg-[#090d14] border border-[#1e293b] focus-within:border-cyan-400 rounded px-2 h-7">
            <input
              aria-label="Ticker symbol"
              value={symbol}
              onChange={(e) => {
                const nextSym = e.target.value.toUpperCase();
                setField('symbol', nextSym);
                setField('betaUserOverridden', false);
                setField('spotVolBeta', defaultSpotVolBeta(nextSym));
                setField('rvIvUserOverridden', false);
                setField('rvIvRatio', defaultRvIvRatio(nextSym));
              }}
              onKeyDown={handleKeyDown}
              className="w-14 bg-transparent text-[12px] font-mono font-bold uppercase text-[#f8fafc] focus:outline-none"
              placeholder="SPY"
            />
            <span className="text-[11px] font-mono text-amber-400 font-semibold pl-1 border-l border-[#1e293b]">
              ${spot.toFixed(2)}
            </span>
          </div>

          {/* Data Source Toggle */}
          <div
            role="group"
            aria-label="Market data source"
            className="flex items-center bg-[#090d14] border border-[#1e293b] rounded p-0.5 h-7 text-[11px]"
          >
            <button
              type="button"
              onClick={() => setField('source', 'synthetic')}
              className={`px-2 h-5.5 rounded font-medium transition cursor-pointer ${
                source === 'synthetic'
                  ? 'bg-[#1e293b] text-[#f8fafc]'
                  : 'text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              Synthetic
            </button>
            <button
              type="button"
              onClick={() => setField('source', 'tastytrade')}
              className={`px-2 h-5.5 rounded font-medium flex items-center gap-1 transition cursor-pointer ${
                source === 'tastytrade'
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  dataSource === 'LIVE'
                    ? 'bg-emerald-400'
                    : dataSource === 'MIXED'
                      ? 'bg-amber-400'
                      : 'bg-slate-400'
                }`}
                title={`Provenance: ${dataSource}${
                  quoteHygiene && quoteHygiene.rejected_total > 0
                    ? ` | Rejected quotes: ${quoteHygiene.rejected_total}`
                    : ''
                }`}
              />
              Live TT
            </button>
          </div>

          {source === 'tastytrade' && (
            <button
              type="button"
              onClick={() => setField('liveOnly', !liveOnly)}
              title="Strict Live-Only mode: fail closed instead of falling back to synthetic quotes"
              className={`h-7 px-2 rounded border text-[10px] font-medium cursor-pointer ${
                liveOnly
                  ? 'bg-rose-500/20 border-rose-500/40 text-rose-300'
                  : 'bg-[#090d14] border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              {liveOnly ? 'Strict Live' : 'Fallback OK'}
            </button>
          )}

          {source === 'synthetic' ? (
            <div className="flex items-center gap-1.5">
              <select
                aria-label="Synthetic term structure regime"
                value={termRegime}
                onChange={(e) =>
                  setField('termRegime', e.target.value as 'normal' | 'backwardation' | 'flat')
                }
                className="h-7 bg-[#090d14] border border-[#1e293b] rounded px-1.5 text-[11px] text-[#f8fafc] focus:outline-none focus:border-cyan-400"
              >
                <option value="normal">Contango</option>
                <option value="backwardation">Backwardation</option>
                <option value="flat">Flat IV</option>
              </select>
              <div className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px]">
                <span className="text-[#94a3b8] mr-1">Spot</span>
                <input
                  aria-label="Synthetic spot price"
                  type="number"
                  min={0}
                  step="1"
                  value={syntheticSpot}
                  onChange={(e) =>
                    setField('syntheticSpot', Math.max(0, Number(e.target.value) || 0))
                  }
                  onKeyDown={handleKeyDown}
                  className="w-13 bg-transparent font-mono text-[#f8fafc] focus:outline-none"
                />
              </div>
              <div
                className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px]"
                title="Discrete cash ex-dividend amount ($) for parity testing; leave blank for auto"
              >
                <span className="text-[#94a3b8] mr-1">Div$</span>
                <input
                  aria-label="Synthetic discrete dividend amount"
                  type="text"
                  placeholder="Auto"
                  value={dividendAmount}
                  onChange={(e) => setField('dividendAmount', e.target.value)}
                  onKeyDown={handleKeyDown}
                  className="w-10 bg-transparent font-mono text-[#f8fafc] placeholder:text-slate-600 focus:outline-none"
                />
              </div>
            </div>
          ) : (
            <div className="relative">
              <button
                type="button"
                onClick={() => setCredOpen((v) => !v)}
                className="h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] hover:border-[#334155] text-[11px] text-[#94a3b8] hover:text-[#f8fafc] flex items-center gap-1 cursor-pointer"
              >
                <KeyRound className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                <span>{hasEnvCredentials ? 'OAuth Env OK' : 'OAuth Keys'}</span>
                <ChevronDown className="w-3 h-3" aria-hidden="true" />
              </button>
              {credOpen && (
                <div className="absolute left-0 top-9 z-50 w-72 p-3 rounded bg-[#101723] border border-[#334155] shadow-2xl space-y-2">
                  <div className="text-[11px] font-medium text-[#f8fafc]">
                    Session-Only Tastytrade OAuth2
                  </div>
                  <p className="text-[10px] text-[#94a3b8] leading-snug">
                    Held in volatile memory only. Leave blank to use `.env` credentials.
                  </p>
                  <input
                    type="password"
                    aria-label="Tastytrade client secret"
                    placeholder="TT_CLIENT_SECRET"
                    value={clientSecret}
                    onChange={(e) => setField('clientSecret', e.target.value)}
                    className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] font-mono text-[#f8fafc]"
                  />
                  <input
                    type="password"
                    aria-label="Tastytrade refresh token"
                    placeholder="TT_REFRESH_TOKEN"
                    value={refreshToken}
                    onChange={(e) => setField('refreshToken', e.target.value)}
                    className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] font-mono text-[#f8fafc]"
                  />
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => setCredOpen(false)}
                      className="px-2.5 py-1 rounded bg-emerald-500 text-slate-950 font-semibold text-[11px] cursor-pointer"
                    >
                      Done
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scanner Parameters */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px]">
            <span className="text-[#94a3b8] mr-1">DTE</span>
            <input
              aria-label="Minimum DTE"
              type="number"
              min={0}
              value={minDte}
              onChange={(e) => {
                const nextMin = Math.max(0, Number(e.target.value) || 0);
                setField('minDte', nextMin);
                if (nextMin > maxDte) {
                  setField('maxDte', Math.max(1, nextMin));
                }
              }}
              className="w-8 bg-transparent font-mono text-right text-[#f8fafc] focus:outline-none"
            />
            <span className="text-slate-600 mx-1">–</span>
            <input
              aria-label="Maximum DTE"
              type="number"
              min={1}
              value={maxDte}
              onChange={(e) => {
                const nextMax = Math.max(1, Number(e.target.value) || 1);
                setField('maxDte', nextMax);
                if (minDte > nextMax) {
                  setField('minDte', nextMax);
                }
              }}
              className="w-9 bg-transparent font-mono text-[#f8fafc] focus:outline-none"
            />
          </div>

          <div
            className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px] gap-1"
            title="Auto Peak-Tent automatically finds the best structure across front DTE 3–14d and picks each structure's most favorable tent horizon (targeting 25% profit take, peak tent shape, or breakeven proximity exit). Switch to manual days only if you want a fixed horizon."
          >
            <button
              type="button"
              onClick={() => setField('holdDays', holdDays === 0 ? 5 : 0)}
              className={`px-1.5 py-0.5 rounded text-[10px] font-medium cursor-pointer transition ${
                holdDays === 0
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              {holdDays === 0 ? 'Auto 3–14d' : 'Fixed Hold'}
            </button>
            {holdDays > 0 && (
              <>
                <input
                  aria-label="Target hold days"
                  type="number"
                  min={0.25}
                  step={0.5}
                  value={holdDays}
                  onChange={(e) => setField('holdDays', Math.max(0.25, Number(e.target.value)))}
                  className="w-8 bg-transparent font-mono text-[#f8fafc] focus:outline-none"
                />
                <span className="text-[#94a3b8]">d</span>
                <button
                  type="button"
                  onClick={() => setField('holdDays', 0)}
                  title="Switch back to Auto Peak-Tent horizon"
                  className="text-[9px] text-cyan-300 hover:underline cursor-pointer pl-0.5"
                >
                  Auto
                </button>
              </>
            )}
          </div>

          <div
            className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px]"
            title="Maximum Capital / BPR limit in USD (0 = Unlimited)"
          >
            <span className="text-[#94a3b8] mr-1">Max$</span>
            <input
              aria-label="Maximum capital limit"
              type="number"
              min={0}
              step={250}
              value={maxCapital}
              onChange={(e) => setField('maxCapital', Math.max(0, Number(e.target.value)))}
              className="w-12 bg-transparent font-mono text-[#f8fafc] focus:outline-none"
            />
          </div>

          <div
            className="flex items-center bg-[#090d14] border border-[#1e293b] rounded px-1.5 h-7 text-[11px]"
            title="Target minimum symmetric green band around ATM (in standard deviations)"
          >
            <span className="text-[#94a3b8] mr-1">Target</span>
            <select
              aria-label="Target green sigma band"
              value={minBandSigma}
              onChange={(e) => setField('minBandSigma', Number(e.target.value))}
              className="bg-transparent font-mono text-[#67e8f9] focus:outline-none cursor-pointer"
            >
              <option value={0.5} className="bg-[#090d14]">±0.5σ</option>
              <option value={0.75} className="bg-[#090d14]">±0.75σ</option>
              <option value={1.0} className="bg-[#090d14]">±1.0σ</option>
              <option value={1.25} className="bg-[#090d14]">±1.25σ</option>
              <option value={1.5} className="bg-[#090d14]">±1.5σ</option>
              <option value={2.0} className="bg-[#090d14]">±2.0σ</option>
            </select>
          </div>

          <button
            type="button"
            disabled={isScanning}
            onClick={runScan}
            className="h-7 px-3 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold text-[11px] flex items-center gap-1.5 transition cursor-pointer shrink-0"
          >
            {isScanning ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Radar className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{isScanning ? 'Solving MILP…' : 'Scan MILP'}</span>
          </button>
        </div>
      </div>

      {/* Compact Term-Structure & Implied Forward Strip (24px) */}
      {expirations.length > 0 && (
        <div className="h-6 px-3 border-t border-[#1e293b]/80 bg-[#0c121d] flex items-center gap-2 overflow-x-auto text-[10px] font-mono">
          <span className="text-[#94a3b8] font-sans font-medium shrink-0">
            Surface ({contractsLoaded} legs):
          </span>
          {expirations.map((e) => (
            <span
              key={e.exp}
              className="px-1.5 py-[1px] rounded bg-[#101723] border border-[#1e293b] text-slate-200 shrink-0 flex items-center gap-1"
              title={`Exp ${e.exp} | Implied Forward $${e.forward.toFixed(2)}${
                e.cum_div > 0 ? ` | Cum Ex-Div -$${e.cum_div.toFixed(2)}` : ''
              }`}
            >
              <span className="text-[#94a3b8]">{e.dte.toFixed(e.dte < 1 ? 1 : 0)}d</span>
              <span className="text-cyan-300 font-semibold">{e.atm_iv.toFixed(1)}%</span>
              <span className="text-[#94a3b8]">F:{e.forward.toFixed(1)}</span>
              {e.div_amount > 0 && (
                <span className="text-amber-300 font-semibold">Div-${e.div_amount.toFixed(2)}</span>
              )}
            </span>
          ))}
        </div>
      )}
    </header>
  );
};
