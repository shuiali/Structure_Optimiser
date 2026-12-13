import React, { useEffect, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  Download,
  FileText,
  RefreshCw,
  Repeat,
  Trash2,
  X,
} from 'lucide-react';
import { CurveBundle, black76GreeksScalar, projectForward } from '../math/black76';
import { PaperLegRecord, PaperPositionRecord, useAppStore } from '../store/useAppStore';

interface DrawerProps {
  bundle: CurveBundle;
  onClose: () => void;
}

export const SavePaperPositionDrawer: React.FC<DrawerProps> = ({ bundle, onClose }) => {
  const {
    activeName,
    activeFamily,
    symbol,
    spot,
    activeLegs,
    forwardCurve,
    fetchPaperPortfolio,
    setField,
  } = useAppStore();

  const [posName, setPosName] = useState(activeName);
  const [useLabEntryFills, setUseLabEntryFills] = useState(true);
  const [slippagePct, setSlippagePct] = useState(30); // % of half-spread
  const [notes, setNotes] = useState('');
  const [tags, setTags] = useState(activeFamily);
  const [saving, setSaving] = useState(false);
  const [overrideUndefinedBpr, setOverrideUndefinedBpr] = useState(false);
  const [manualBprInput, setManualBprInput] = useState('');
  const [drawerError, setDrawerError] = useState<string | null>(null);

  const isUndefinedRisk = !bundle.isDefinedRisk || bundle.capital === null;
  const parsedManualBpr = Number(manualBprInput);
  const effectiveBpr: number | null = isUndefinedRisk
    ? overrideUndefinedBpr && Number.isFinite(parsedManualBpr) && parsedManualBpr > 0
      ? parsedManualBpr
      : null
    : bundle.capital;

  const enabledLegs = activeLegs.filter((l) => l.enabled && l.qty !== 0);

  const computedLegs = enabledLegs.map((l) => {
    if (useLabEntryFills) {
      return { ...l, computedFill: Number(l.entryPrice.toFixed(4)) };
    }
    const halfSp = Math.max(0, (l.ask - l.bid) * 0.5);
    const slip = (slippagePct / 100.0) * halfSp;
    const fill = Number((l.mid + (l.qty > 0 ? slip : -slip)).toFixed(4));
    return { ...l, computedFill: fill };
  });

  const totalDebit = computedLegs.reduce((acc, l) => acc + l.computedFill * l.qty * 100.0, 0);

  const handleSave = async () => {
    if (computedLegs.length === 0) return;
    if (effectiveBpr === null) {
      setDrawerError('Undefined-risk position requires an explicit finite BPR override before saving.');
      return;
    }
    setDrawerError(null);
    setSaving(true);
    try {
      const payloadLegs = computedLegs.map((l) => {
        const { F, dF_dS, carryRate, r } = projectForward(
          forwardCurve,
          l.expiration,
          l.dte,
          spot,
          0
        );
        const g = black76GreeksScalar(
          F,
          l.strike,
          l.dte,
          l.currentIvPct / 100.0,
          l.right,
          r,
          dF_dS,
          carryRate
        );
        return {
          option_symbol: l.symbol,
          expiration: l.expiration,
          strike: l.strike,
          right: l.right,
          qty: l.qty,
          entry_price: l.computedFill,
          current_price: l.mid,
          entry_iv: l.currentIvPct / 100.0,
          current_iv: l.currentIvPct / 100.0,
          delta: g.delta,
          gamma: g.gamma,
          theta: g.theta,
          vega: g.vega,
          dte: l.dte,
        };
      });

      const resp = await fetch('/api/paper/positions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: posName.trim() || activeName,
          symbol,
          family: activeFamily,
          entry_spot: spot,
          current_spot: spot,
          entry_debit: Number(totalDebit.toFixed(2)),
          capital_bpr: Number(effectiveBpr.toFixed(2)),
          allow_undefined_risk: isUndefinedRisk && overrideUndefinedBpr,
          lower_trigger: bundle.lowerTrigger ? Number(bundle.lowerTrigger.toFixed(2)) : null,
          upper_trigger: bundle.upperTrigger ? Number(bundle.upperTrigger.toFixed(2)) : null,
          notes,
          tags,
          audit: bundle.audit,
          legs: payloadLegs,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || 'Failed to save paper position');
      }
      await fetchPaperPortfolio();
      onClose();
      setField('activeTab', 'paper');
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Open paper trade position"
      className="fixed inset-0 z-50 bg-black/70 flex justify-end"
    >
      <div className="w-full max-w-md bg-[#101723] border-l border-[#334155] h-full flex flex-col shadow-2xl">
        <div className="px-4 py-3 border-b border-[#1e293b] flex items-center justify-between bg-[#0c121d]">
          <div>
            <h2 className="text-[13px] font-semibold text-[#f8fafc]">
              Stage & Commit Paper Position
            </h2>
            <p className="text-[11px] text-[#94a3b8]">
              {symbol} @ ${spot.toFixed(2)} · Truth Audit {bundle.audit.pass_count}/
              {bundle.audit.gates?.length ?? 7} {bundle.audit.overall}
            </p>
          </div>
          <button
            type="button"
            aria-label="Close drawer"
            onClick={onClose}
            className="p-1 rounded hover:bg-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3 text-[12px]">
          <div>
            <label className="block text-[11px] text-[#94a3b8] mb-1">Position Name</label>
            <input
              value={posName}
              onChange={(e) => setPosName(e.target.value)}
              className="w-full h-8 px-2.5 rounded bg-[#090d14] border border-[#1e293b] text-[#f8fafc] text-[12px] focus:outline-none focus:border-cyan-400"
            />
          </div>

          <div className="grid grid-cols-3 gap-2 font-mono bg-[#090d14] p-2.5 rounded border border-[#1e293b]">
            <div>
              <div className="text-[10px] font-sans text-[#94a3b8]">Net Entry</div>
              <div className="font-bold text-[#f8fafc]">
                {totalDebit >= 0 ? `Dr $${totalDebit.toFixed(2)}` : `Cr $${Math.abs(totalDebit).toFixed(2)}`}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-sans text-[#94a3b8]">Capital / BPR</div>
              {effectiveBpr !== null ? (
                <div className="font-bold text-amber-300">${effectiveBpr.toFixed(2)}</div>
              ) : (
                <div className="font-bold text-rose-400">Undefined Risk</div>
              )}
            </div>
            <div>
              <div className="text-[10px] font-sans text-[#94a3b8]">Stop Triggers</div>
              <div className="text-[11px] text-rose-300">
                {bundle.lowerTrigger ? `$${bundle.lowerTrigger.toFixed(0)}` : '—'} /{' '}
                {bundle.upperTrigger ? `$${bundle.upperTrigger.toFixed(0)}` : '—'}
              </div>
            </div>
          </div>

          {isUndefinedRisk && (
            <div className="p-2.5 rounded bg-rose-950/40 border border-rose-500/40 space-y-2 text-[11px]">
              <div className="font-semibold text-rose-300">
                Undefined Risk Detected — Finite BPR Cannot Be Computed Automatically
              </div>
              <label className="flex items-center gap-1.5 text-rose-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={overrideUndefinedBpr}
                  onChange={(e) => setOverrideUndefinedBpr(e.target.checked)}
                  className="accent-rose-500"
                />
                <span>Explicitly acknowledge undefined risk &amp; override broker BPR</span>
              </label>
              {overrideUndefinedBpr && (
                <input
                  type="number"
                  min={50}
                  step={100}
                  placeholder="Enter explicit broker BPR ($)"
                  value={manualBprInput}
                  onChange={(e) => setManualBprInput(e.target.value)}
                  className="w-full h-7 px-2 rounded bg-[#090d14] border border-rose-500/50 font-mono text-[#f8fafc]"
                />
              )}
            </div>
          )}

          {drawerError && (
            <div className="p-2 rounded bg-rose-950/60 border border-rose-700 text-rose-200 text-[11px]">
              {drawerError}
            </div>
          )}

          {/* Entry Fill Mode & Slippage Control (preserves custom LegBuilderDock fills by default) */}
          <div className="space-y-1.5">
            <label className="flex items-center gap-1.5 text-[11px] text-[#cbd5e1] cursor-pointer">
              <input
                type="checkbox"
                checked={useLabEntryFills}
                onChange={(e) => setUseLabEntryFills(e.target.checked)}
                className="accent-emerald-500"
              />
              <span>Preserve custom Leg Builder entry fills</span>
            </label>
            {!useLabEntryFills && (
              <div>
                <div className="flex justify-between text-[11px] mb-1">
                  <span className="text-[#94a3b8]">Simulated Entry Fill Slippage (% Half-Spread)</span>
                  <span className="font-mono text-cyan-300">{slippagePct}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={slippagePct}
                  onChange={(e) => setSlippagePct(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            )}
          </div>

          {/* Staged Legs Preview */}
          <div className="border border-[#1e293b] rounded overflow-hidden">
            <table className="w-full text-[11px] font-mono border-collapse">
              <thead className="bg-[#090d14] text-[#94a3b8] text-[10px]">
                <tr>
                  <th className="py-1 px-2 text-left">Qty</th>
                  <th className="py-1 px-2 text-left">Contract</th>
                  <th className="py-1 px-2 text-right">Mid</th>
                  <th className="py-1 px-2 text-right">Fill</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e293b]/70">
                {computedLegs.map((l) => (
                  <tr key={l.uid}>
                    <td
                      className={`py-1 px-2 font-bold ${
                        l.qty > 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {l.qty > 0 ? `+${l.qty}` : l.qty}
                    </td>
                    <td className="py-1 px-2 text-[#f8fafc]">
                      {l.expiration} {l.strike}
                      {l.right}
                    </td>
                    <td className="py-1 px-2 text-right text-[#94a3b8]">${l.mid.toFixed(2)}</td>
                    <td className="py-1 px-2 text-right text-[#f8fafc] font-semibold">
                      ${l.computedFill.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div>
            <label className="block text-[11px] text-[#94a3b8] mb-1">Tags (comma-separated)</label>
            <input
              value={tags}
              onChange={(e) => setTags(e.target.value)}
              placeholder="e.g. 3-exp, cpi-hedge, flat-tent"
              className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] text-[#f8fafc]"
            />
          </div>

          <div>
            <label className="block text-[11px] text-[#94a3b8] mb-1">
              Trade Journal — Entry Thesis & Exit Plan
            </label>
            <textarea
              rows={3}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Document regime context, profit target (e.g. +25% max profit), and stop rule..."
              className="w-full p-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] text-[#f8fafc] focus:outline-none focus:border-cyan-400"
            />
          </div>
        </div>

        <div className="p-3 border-t border-[#1e293b] bg-[#0c121d] flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded border border-[#334155] text-[12px] text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={saving || computedLegs.length === 0 || effectiveBpr === null}
            onClick={handleSave}
            className="px-4 py-1.5 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold text-[12px] flex items-center gap-1.5 cursor-pointer"
          >
            <Check className="w-3.5 h-3.5" />
            <span>{saving ? 'Recording…' : 'Commit Paper Trade'}</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export const PaperTradeDesk: React.FC = () => {
  const {
    paperSummary,
    paperPositions,
    isPaperLoading,
    symbol,
    source,
    spot,
    liveOnly,
    clientSecret,
    refreshToken,
    fetchPaperPortfolio,
    loadPaperPositionIntoLab,
  } = useAppStore();

  const [markingAll, setMarkingAll] = useState(false);
  const [deskError, setDeskError] = useState<string | null>(null);
  const [deskNotice, setDeskNotice] = useState<string | null>(null);
  const [editingJournalId, setEditingJournalId] = useState<number | null>(null);
  const [journalNotes, setJournalNotes] = useState('');
  const [journalTags, setJournalTags] = useState('');

  // Roll leg modal state
  const [rollingTarget, setRollingTarget] = useState<{
    pos: PaperPositionRecord;
    leg: PaperLegRecord;
  } | null>(null);
  const [rollCloseFill, setRollCloseFill] = useState('');
  const [rollNewExp, setRollNewExp] = useState('');
  const [rollNewStrike, setRollNewStrike] = useState('');
  const [rollNewPrice, setRollNewPrice] = useState('');
  const [rollQuote, setRollQuote] = useState<{
    mid: number;
    iv: number;
    delta: number;
    gamma: number;
    theta: number;
    vega: number;
    dte: number;
    source: string;
  } | null>(null);
  const [rollFetchingQuote, setRollFetchingQuote] = useState(false);
  const [rollError, setRollError] = useState<string | null>(null);
  const [rollAllowUndefined, setRollAllowUndefined] = useState(false);

  const parseErrorDetail = async (resp: Response, fallback: string): Promise<string> => {
    try {
      const body = await resp.json();
      if (typeof body?.detail === 'string') return body.detail;
      if (Array.isArray(body?.detail) && body.detail[0]?.msg) return String(body.detail[0].msg);
    } catch {
      // ignore non-json error bodies
    }
    return `${fallback} (HTTP ${resp.status})`;
  };

  useEffect(() => {
    fetchPaperPortfolio();
  }, [fetchPaperPortfolio]);

  const handleMtmAll = async () => {
    setMarkingAll(true);
    setDeskError(null);
    setDeskNotice(null);
    try {
      const syntheticSpots =
        source === 'synthetic' && symbol && Number.isFinite(spot) && spot > 0
          ? { [symbol.toUpperCase()]: spot }
          : undefined;
      const resp = await fetch('/api/paper/mtm-all', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prefer_live: source === 'tastytrade',
          live_only: liveOnly,
          synthetic_spot: 0,
          synthetic_spots: syntheticSpots,
          client_secret: clientSecret,
          refresh_token: refreshToken,
        }),
      });
      if (!resp.ok) {
        setDeskError(await parseErrorDetail(resp, 'Mark-to-market failed'));
        return;
      }
      await fetchPaperPortfolio();
      setDeskNotice('Updated mark-to-market prices for open paper positions.');
    } catch (err) {
      setDeskError(err instanceof Error ? err.message : 'Network error during mark-to-market.');
    } finally {
      setMarkingAll(false);
    }
  };

  const handleClosePosition = async (pos: PaperPositionRecord) => {
    setDeskError(null);
    setDeskNotice(null);
    try {
      const resp = await fetch(`/api/paper/positions/${pos.id}/close`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      if (!resp.ok) {
        setDeskError(await parseErrorDetail(resp, `Failed to close position #${pos.id}`));
        return;
      }
      await fetchPaperPortfolio();
      setDeskNotice(`Closed position #${pos.id} (${pos.symbol}).`);
    } catch (err) {
      setDeskError(err instanceof Error ? err.message : 'Network error closing position.');
    }
  };

  const handleCloseSingleLeg = async (
    posId: number,
    leg: PaperLegRecord,
    allowUndefinedRisk: boolean = false
  ) => {
    setDeskError(null);
    setDeskNotice(null);
    try {
      const resp = await fetch(`/api/paper/positions/${posId}/legs/${leg.id}/close-or-roll`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          close_price: leg.current_price,
          allow_undefined_risk: allowUndefinedRisk,
        }),
      });
      if (!resp.ok) {
        const msg = await parseErrorDetail(resp, 'Failed to close leg');
        if (!allowUndefinedRisk && msg.toLowerCase().includes('undefined (naked) risk')) {
          const confirmed = window.confirm(
            `${msg}\n\nClosing this protective leg will leave an undefined-risk naked short. Confirm anyway?`
          );
          if (confirmed) {
            await handleCloseSingleLeg(posId, leg, true);
          } else {
            setDeskError(msg);
          }
          return;
        }
        setDeskError(msg);
        return;
      }
      await fetchPaperPortfolio();
      setDeskNotice(`Closed leg ${leg.expiration} ${leg.strike}${leg.right}.`);
    } catch (err) {
      setDeskError(err instanceof Error ? err.message : 'Network error closing leg.');
    }
  };

  const fetchRollTargetQuote = async (
    pos: PaperPositionRecord,
    leg: PaperLegRecord,
    exp: string,
    strikeStr: string
  ) => {
    const strikeNum = Number(strikeStr);
    if (!exp || !Number.isFinite(strikeNum) || strikeNum <= 0) {
      setRollError('Enter a valid target expiration and positive strike first.');
      return;
    }
    setRollFetchingQuote(true);
    setRollError(null);
    try {
      const targetSym = `${pos.symbol}_${exp}_${strikeNum}${leg.right}`;
      const resp = await fetch('/api/marks/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbol: pos.symbol,
          spot: pos.current_spot,
          prefer_live: source === 'tastytrade',
          live_only: liveOnly,
          client_secret: clientSecret,
          refresh_token: refreshToken,
          legs: [
            {
              option_symbol: targetSym,
              expiration: exp,
              strike: strikeNum,
              right: leg.right,
              current_iv: leg.current_iv > 2.5 ? leg.current_iv / 100.0 : leg.current_iv,
            },
          ],
        }),
      });
      if (!resp.ok) {
        setRollError(await parseErrorDetail(resp, 'Failed to fetch quote for roll target'));
        setRollQuote(null);
        return;
      }
      const data = await resp.json();
      const m = data.marks?.[targetSym];
      if (!m || !Number.isFinite(Number(m.mid))) {
        setRollError('No quote returned for selected roll contract.');
        setRollQuote(null);
        return;
      }
      setRollQuote({
        mid: Number(m.mid),
        iv: Number(m.iv),
        delta: Number(m.delta ?? 0),
        gamma: Number(m.gamma ?? 0),
        theta: Number(m.theta ?? 0),
        vega: Number(m.vega ?? 0),
        dte: Number(m.dte ?? 0),
        source: String(m.data_source || data.data_source || 'SYNTHETIC'),
      });
      setRollNewPrice(Number(m.mid).toFixed(2));
    } catch (err) {
      setRollError(err instanceof Error ? err.message : 'Network error fetching roll quote.');
      setRollQuote(null);
    } finally {
      setRollFetchingQuote(false);
    }
  };

  const submitRollLeg = async () => {
    if (!rollingTarget) return;
    const { pos, leg } = rollingTarget;
    setRollError(null);

    if (rollCloseFill.trim() === '' || rollNewPrice.trim() === '' || !rollNewExp.trim()) {
      setRollError('Close fill, target expiration, and new entry fill are all required.');
      return;
    }
    const closeFillNum = Number(rollCloseFill);
    const newStrikeNum = Number(rollNewStrike);
    const newPriceNum = Number(rollNewPrice);
    if (!Number.isFinite(closeFillNum) || closeFillNum < 0) {
      setRollError('Close leg fill must be a valid non-negative number (0.00 is allowed).');
      return;
    }
    if (!Number.isFinite(newStrikeNum) || newStrikeNum <= 0) {
      setRollError('New strike must be a positive number.');
      return;
    }
    if (!Number.isFinite(newPriceNum) || newPriceNum < 0) {
      setRollError('New entry fill must be a valid non-negative number.');
      return;
    }
    if (!rollQuote) {
      setRollError('Fetch a fresh quote for the target contract before executing the roll.');
      return;
    }

    try {
      const resp = await fetch(`/api/paper/positions/${pos.id}/legs/${leg.id}/close-or-roll`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          close_price: closeFillNum,
          allow_undefined_risk: rollAllowUndefined,
          new_leg: {
            expiration: rollNewExp,
            strike: newStrikeNum,
            right: leg.right,
            qty: leg.qty,
            entry_price: newPriceNum,
            current_price: rollQuote.mid,
            entry_iv: rollQuote.iv,
            current_iv: rollQuote.iv,
            delta: rollQuote.delta,
            gamma: rollQuote.gamma,
            theta: rollQuote.theta,
            vega: rollQuote.vega,
            dte: rollQuote.dte,
          },
        }),
      });
      if (!resp.ok) {
        setRollError(await parseErrorDetail(resp, 'Roll rejected by server'));
        return;
      }
      setRollingTarget(null);
      setRollQuote(null);
      setRollError(null);
      setRollAllowUndefined(false);
      await fetchPaperPortfolio();
      setDeskNotice(`Rolled leg to ${rollNewExp} ${newStrikeNum}${leg.right}.`);
    } catch (err) {
      setRollError(err instanceof Error ? err.message : 'Network error submitting roll.');
    }
  };

  const saveJournal = async (posId: number) => {
    setDeskError(null);
    try {
      const resp = await fetch(`/api/paper/positions/${posId}/journal`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ notes: journalNotes, tags: journalTags }),
      });
      if (!resp.ok) {
        setDeskError(await parseErrorDetail(resp, 'Failed to save journal'));
        return;
      }
      setEditingJournalId(null);
      await fetchPaperPortfolio();
      setDeskNotice(`Saved journal notes for position #${posId}.`);
    } catch (err) {
      setDeskError(err instanceof Error ? err.message : 'Network error saving journal.');
    }
  };

  const deletePosition = async (posId: number) => {
    setDeskError(null);
    try {
      const resp = await fetch(`/api/paper/positions/${posId}`, { method: 'DELETE' });
      if (!resp.ok) {
        setDeskError(await parseErrorDetail(resp, `Failed to delete position #${posId}`));
        return;
      }
      await fetchPaperPortfolio();
      setDeskNotice(`Deleted position #${posId}.`);
    } catch (err) {
      setDeskError(err instanceof Error ? err.message : 'Network error deleting position.');
    }
  };

  return (
    <main className="flex-1 overflow-y-auto p-4 space-y-4 bg-[#090d14]">
      {(deskError || deskNotice) && (
        <div
          className={`px-3 py-2 rounded border text-[11px] flex items-center justify-between ${
            deskError
              ? 'bg-rose-950/60 border-rose-700/70 text-rose-200'
              : 'bg-emerald-950/50 border-emerald-700/60 text-emerald-200'
          }`}
        >
          <span>{deskError || deskNotice}</span>
          <button
            type="button"
            onClick={() => {
              setDeskError(null);
              setDeskNotice(null);
            }}
            className="underline text-[10px] ml-3 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Portfolio KPI Summary Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#101723] border border-[#1e293b] rounded p-3">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 flex-1 font-mono">
          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Open Positions</div>
            <div className="text-[15px] font-bold text-[#f8fafc]">
              {paperSummary.open_count}{' '}
              <span className="text-[11px] text-[#94a3b8] font-normal">
                ({paperSummary.closed_count} closed)
              </span>
            </div>
          </div>

          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Capital Deployed</div>
            <div className="text-[15px] font-bold text-amber-300">
              ${paperSummary.total_capital_deployed.toFixed(0)}
            </div>
          </div>

          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Unrealized P&L</div>
            <div
              className={`text-[15px] font-bold ${
                paperSummary.total_unrealized_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {paperSummary.total_unrealized_pnl >= 0 ? '+' : '-'}$
              {Math.abs(paperSummary.total_unrealized_pnl).toFixed(2)}
            </div>
          </div>

          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Realized P&L</div>
            <div
              className={`text-[15px] font-bold ${
                paperSummary.total_realized_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {paperSummary.total_realized_pnl >= 0 ? '+' : '-'}$
              {Math.abs(paperSummary.total_realized_pnl).toFixed(2)}
            </div>
          </div>

          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Closed Win Rate</div>
            <div className="text-[15px] font-bold text-cyan-300">
              {paperSummary.win_rate_pct.toFixed(1)}%
            </div>
          </div>

          <div>
            <div className="text-[10px] font-sans text-[#94a3b8]">Portfolio Δ / Θ / W-ν</div>
            <div className="text-[12px] font-semibold text-[#f8fafc]">
              {paperSummary.portfolio_net_delta.toFixed(1)} /{' '}
              <span
                className={
                  paperSummary.portfolio_net_theta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }
              >
                {paperSummary.portfolio_net_theta >= 0 ? '+' : ''}
                {paperSummary.portfolio_net_theta.toFixed(0)}
              </span>{' '}
              / <span className="text-cyan-300">{paperSummary.portfolio_net_wvega.toFixed(0)}</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={markingAll || paperSummary.open_count === 0}
            onClick={handleMtmAll}
            className="h-8 px-3 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 font-semibold text-[11px] flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${markingAll ? 'animate-spin' : ''}`} />
            <span>Mark All to Market</span>
          </button>

          <a
            href="/api/paper/export.csv"
            download="option_architect_paper_ledger.csv"
            className="h-8 px-3 rounded bg-[#172133] hover:bg-[#1e293b] border border-[#334155] text-[#f8fafc] font-medium text-[11px] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-cyan-400" />
            <span>Export CSV</span>
          </a>
        </div>
      </div>

      {/* Positions List */}
      {isPaperLoading && paperPositions.length === 0 ? (
        <div className="p-10 text-center text-[12px] text-[#94a3b8]">Loading paper ledger…</div>
      ) : paperPositions.length === 0 ? (
        <div className="p-12 text-center bg-[#101723] border border-[#1e293b] rounded space-y-2">
          <div className="text-[13px] font-semibold text-[#f8fafc]">
            No Saved Paper Positions Yet
          </div>
          <p className="text-[12px] text-[#94a3b8] max-w-md mx-auto">
            Select or customize any structure in the Payoff Lab and click "Paper Trade" to track live
            mark-to-market P&L, roll legs, and log your trade journal.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {paperPositions.map((pos) => {
            const isOpen = pos.status === 'OPEN';
            return (
              <article
                key={pos.id}
                className="bg-[#101723] border border-[#1e293b] rounded overflow-hidden"
              >
                {/* Position Header */}
                <div className="px-3.5 py-2.5 bg-[#0c121d] border-b border-[#1e293b] flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${
                        isOpen
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                          : 'bg-slate-800 text-slate-400 border border-slate-700'
                      }`}
                    >
                      {pos.status}
                    </span>
                    <span className="text-[13px] font-semibold text-[#f8fafc]">
                      #{pos.id} {pos.symbol} — {pos.name}
                    </span>
                    {pos.tags && (
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#172133] text-cyan-300 border border-[#1e293b]">
                        {pos.tags}
                      </span>
                    )}
                    <span className="text-[11px] font-mono text-[#94a3b8]">
                      Spot ${pos.entry_spot.toFixed(2)} → ${pos.current_spot.toFixed(2)}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                    <div>
                      <span className="text-[#94a3b8] font-sans mr-1">BPR:</span>
                      <span className="text-amber-300">${pos.capital_bpr.toFixed(0)}</span>
                    </div>
                    <div>
                      <span className="text-[#94a3b8] font-sans mr-1">Total P&L:</span>
                      <span
                        className={`font-bold ${
                          pos.total_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {pos.total_pnl >= 0 ? '+' : '-'}${Math.abs(pos.total_pnl).toFixed(2)}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 font-sans">
                      <button
                        type="button"
                        onClick={() => loadPaperPositionIntoLab(pos)}
                        className="px-2 py-1 rounded bg-[#172133] hover:bg-[#1e293b] border border-[#334155] text-[11px] text-cyan-300 flex items-center gap-1 cursor-pointer"
                      >
                        <ArrowUpRight className="w-3 h-3" />
                        <span>Open in Lab</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          setEditingJournalId(editingJournalId === pos.id ? null : pos.id);
                          setJournalNotes(pos.notes || '');
                          setJournalTags(pos.tags || '');
                        }}
                        className="px-2 py-1 rounded bg-[#090d14] hover:bg-[#172133] border border-[#1e293b] text-[11px] text-slate-300 flex items-center gap-1 cursor-pointer"
                      >
                        <FileText className="w-3 h-3" />
                        <span>Journal</span>
                      </button>

                      {isOpen && (
                        <button
                          type="button"
                          onClick={() => handleClosePosition(pos)}
                          className="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/40 text-[11px] text-rose-300 font-medium cursor-pointer"
                        >
                          Close Trade
                        </button>
                      )}

                      <button
                        type="button"
                        aria-label={`Delete position ${pos.id}`}
                        onClick={() => deletePosition(pos.id)}
                        className="p-1 rounded hover:bg-rose-500/20 text-[#94a3b8] hover:text-rose-400 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Legs Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] font-mono border-collapse">
                    <thead className="bg-[#090d14] text-[#94a3b8] text-[10px] border-b border-[#1e293b]">
                      <tr>
                        <th className="py-1 px-3 text-left">Status</th>
                        <th className="py-1 px-2 text-left">Side / Qty</th>
                        <th className="py-1 px-2 text-left">Expiration</th>
                        <th className="py-1 px-2 text-left">Contract</th>
                        <th className="py-1 px-2 text-right">Entry Fill</th>
                        <th className="py-1 px-2 text-right">Mark / Exit</th>
                        <th className="py-1 px-2 text-right">Leg P&L</th>
                        <th className="py-1 px-3 text-right">Leg Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e293b]/60">
                      {pos.legs.map((l) => {
                        const refPrice =
                          l.status === 'CLOSED' && l.closed_price !== null
                            ? l.closed_price
                            : l.current_price;
                        const legPnl = (refPrice - l.entry_price) * l.qty * 100.0;
                        return (
                          <tr key={l.id} className={l.status === 'CLOSED' ? 'opacity-60' : ''}>
                            <td className="py-1 px-3">
                              <span
                                className={`text-[9px] px-1.5 py-[1px] rounded ${
                                  l.status === 'OPEN'
                                    ? 'bg-emerald-500/15 text-emerald-300'
                                    : 'bg-slate-800 text-slate-400'
                                }`}
                              >
                                {l.status}
                              </span>
                            </td>
                            <td
                              className={`py-1 px-2 font-bold ${
                                l.qty > 0 ? 'text-emerald-400' : 'text-rose-400'
                              }`}
                            >
                              {l.qty > 0 ? `+${l.qty}` : l.qty}
                            </td>
                            <td className="py-1 px-2 text-[#f8fafc]">{l.expiration}</td>
                            <td className="py-1 px-2 text-[#f8fafc]">
                              {l.strike}
                              {l.right}
                            </td>
                            <td className="py-1 px-2 text-right text-[#94a3b8]">
                              ${l.entry_price.toFixed(2)}
                            </td>
                            <td className="py-1 px-2 text-right text-[#f8fafc]">
                              ${refPrice.toFixed(2)}
                            </td>
                            <td
                              className={`py-1 px-2 text-right font-semibold ${
                                legPnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
                              }`}
                            >
                              {legPnl >= 0 ? '+' : '-'}${Math.abs(legPnl).toFixed(2)}
                            </td>
                            <td className="py-1 px-3 text-right font-sans">
                              {l.status === 'OPEN' && isOpen && (
                                <div className="inline-flex items-center gap-1">
                                  <button
                                    type="button"
                                    onClick={() => {
                                      setRollingTarget({ pos, leg: l });
                                      setRollCloseFill(l.current_price.toFixed(2));
                                      setRollNewExp(l.expiration);
                                      setRollNewStrike(String(l.strike));
                                      setRollNewPrice('');
                                      setRollQuote(null);
                                      setRollError(null);
                                      setRollAllowUndefined(false);
                                      void fetchRollTargetQuote(pos, l, l.expiration, String(l.strike));
                                    }}
                                    className="px-1.5 py-0.5 rounded bg-[#172133] hover:bg-[#1e293b] border border-[#334155] text-[10px] text-cyan-300 inline-flex items-center gap-1 cursor-pointer"
                                  >
                                    <Repeat className="w-2.5 h-2.5" />
                                    <span>Roll</span>
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => handleCloseSingleLeg(pos.id, l)}
                                    className="px-1.5 py-0.5 rounded bg-[#090d14] hover:bg-rose-500/20 border border-[#1e293b] text-[10px] text-slate-300 hover:text-rose-300 cursor-pointer"
                                  >
                                    Close Leg
                                  </button>
                                </div>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Snapshot History Strip & Journal Notes */}
                {(pos.notes || pos.snapshots.length > 1) && editingJournalId !== pos.id && (
                  <div className="px-3.5 py-2 border-t border-[#1e293b] bg-[#090d14]/60 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <div className="text-[#94a3b8] truncate max-w-2xl">
                      {pos.notes ? (
                        <>
                          <span className="text-slate-300 font-medium">Notes:</span> {pos.notes}
                        </>
                      ) : (
                        <span>{pos.snapshots.length} MTM snapshots recorded</span>
                      )}
                    </div>
                    {pos.snapshots.length > 0 && (
                      <div className="flex items-center gap-1.5 font-mono text-[10px] text-[#94a3b8]">
                        <span>MTM Trail:</span>
                        {pos.snapshots.slice(-5).map((sn) => (
                          <span
                            key={sn.id}
                            className={`px-1.5 py-[1px] rounded bg-[#101723] border border-[#1e293b] ${
                              sn.mark_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
                            }`}
                          >
                            {sn.mark_pnl >= 0 ? '+' : ''}${sn.mark_pnl.toFixed(0)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Inline Journal Editor */}
                {editingJournalId === pos.id && (
                  <div className="p-3 border-t border-[#1e293b] bg-[#0c121d] space-y-2">
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                      <input
                        value={journalTags}
                        onChange={(e) => setJournalTags(e.target.value)}
                        placeholder="Tags (comma-separated)"
                        className="h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] text-[#f8fafc]"
                      />
                      <input
                        value={journalNotes}
                        onChange={(e) => setJournalNotes(e.target.value)}
                        placeholder="Entry thesis, adjustment notes, or exit post-mortem..."
                        className="md:col-span-2 h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] text-[11px] text-[#f8fafc]"
                      />
                    </div>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setEditingJournalId(null)}
                        className="px-2.5 py-1 rounded text-[11px] text-[#94a3b8] cursor-pointer"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        onClick={() => saveJournal(pos.id)}
                        className="px-3 py-1 rounded bg-emerald-500 text-slate-950 font-semibold text-[11px] cursor-pointer"
                      >
                        Save Journal
                      </button>
                    </div>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      {/* Roll Leg Modal */}
      {rollingTarget && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Roll option leg"
          className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
        >
          <div className="w-full max-w-sm rounded bg-[#101723] border border-[#334155] p-4 space-y-3 shadow-2xl text-[12px]">
            <div className="flex items-center justify-between border-b border-[#1e293b] pb-2">
              <span className="font-semibold text-[#f8fafc]">
                Roll Leg: {rollingTarget.leg.qty > 0 ? '+' : ''}
                {rollingTarget.leg.qty} {rollingTarget.leg.expiration} {rollingTarget.leg.strike}
                {rollingTarget.leg.right}
              </span>
              <button
                type="button"
                onClick={() => setRollingTarget(null)}
                className="text-[#94a3b8] hover:text-[#f8fafc] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] text-[#94a3b8] mb-1">Close Leg Fill ($)</label>
                <input
                  type="number"
                  step="0.01"
                  value={rollCloseFill}
                  onChange={(e) => setRollCloseFill(e.target.value)}
                  className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] font-mono text-[#f8fafc]"
                />
              </div>
              <div>
                <label className="block text-[10px] text-[#94a3b8] mb-1">New Expiration</label>
                <input
                  type="date"
                  value={rollNewExp}
                  onChange={(e) => {
                    setRollNewExp(e.target.value);
                    setRollQuote(null);
                  }}
                  className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] font-mono text-[#f8fafc]"
                />
              </div>
              <div>
                <label className="block text-[10px] text-[#94a3b8] mb-1">New Strike</label>
                <input
                  type="number"
                  step="1"
                  value={rollNewStrike}
                  onChange={(e) => {
                    setRollNewStrike(e.target.value);
                    setRollQuote(null);
                  }}
                  className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] font-mono text-[#f8fafc]"
                />
              </div>
              <div>
                <label className="block text-[10px] text-[#94a3b8] mb-1">New Entry Fill ($)</label>
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  value={rollNewPrice}
                  onChange={(e) => setRollNewPrice(e.target.value)}
                  className="w-full h-7 px-2 rounded bg-[#090d14] border border-[#1e293b] font-mono text-[#f8fafc]"
                />
              </div>
            </div>

            <div className="flex items-center justify-between gap-2 bg-[#090d14] border border-[#1e293b] rounded p-2 text-[10px] font-mono">
              {rollQuote ? (
                <div className="text-slate-300">
                  Quote ({rollQuote.source}): Mid ${rollQuote.mid.toFixed(2)} · IV {(rollQuote.iv * 100).toFixed(1)}% · DTE {rollQuote.dte.toFixed(1)}d · Δ {rollQuote.delta.toFixed(2)}
                </div>
              ) : (
                <div className="text-amber-300">Fetch fresh target quote to compute DTE, IV &amp; Greeks.</div>
              )}
              <button
                type="button"
                disabled={rollFetchingQuote}
                onClick={() =>
                  fetchRollTargetQuote(
                    rollingTarget.pos,
                    rollingTarget.leg,
                    rollNewExp,
                    rollNewStrike
                  )
                }
                className="px-2 py-1 rounded bg-[#172133] hover:bg-[#1e293b] border border-[#334155] text-cyan-300 shrink-0 cursor-pointer"
              >
                {rollFetchingQuote ? 'Fetching…' : 'Fetch Quote'}
              </button>
            </div>

            {rollError && (
              <div className="p-2 rounded bg-rose-950/60 border border-rose-700 text-rose-200 text-[11px] space-y-1">
                <div>{rollError}</div>
                {rollError.toLowerCase().includes('undefined (naked) risk') && (
                  <label className="flex items-center gap-1.5 text-rose-100 cursor-pointer pt-1">
                    <input
                      type="checkbox"
                      checked={rollAllowUndefined}
                      onChange={(e) => setRollAllowUndefined(e.target.checked)}
                      className="accent-rose-500"
                    />
                    <span>Confirm roll with undefined residual risk</span>
                  </label>
                )}
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => {
                  setRollingTarget(null);
                  setRollQuote(null);
                  setRollError(null);
                }}
                className="px-3 py-1 rounded border border-[#334155] text-[#94a3b8] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={rollFetchingQuote || !rollQuote}
                onClick={submitRollLeg}
                className="px-3 py-1 rounded bg-emerald-500 disabled:opacity-40 text-slate-950 font-semibold cursor-pointer"
              >
                Execute Roll
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
};
