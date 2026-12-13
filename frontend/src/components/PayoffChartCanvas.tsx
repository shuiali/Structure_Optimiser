import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Eye, Maximize2, RotateCcw } from 'lucide-react';
import {
  ActiveLeg,
  CurveBundle,
  EvalParams,
  PointGreeks,
  evaluateOptionStratReference,
  evaluatePositionAtPoint,
  normPdf,
} from '../math/black76';
import { ChartSubMode, useAppStore } from '../store/useAppStore';
import { HeatmapMatrix } from './HeatmapMatrix';

interface Props {
  bundle: CurveBundle;
  evalParams: EvalParams;
  legs: ActiveLeg[];
  frontDte: number;
}

const SUB_TABS: { id: ChartSubMode; label: string }[] = [
  { id: 'pnl_dollar', label: 'P&L ($)' },
  { id: 'pnl_roc', label: 'P&L (% ROC)' },
  { id: 'delta', label: 'Delta (Δ)' },
  { id: 'gamma', label: 'Gamma (Γ)' },
  { id: 'theta', label: 'Theta (Θ)' },
  { id: 'vega', label: 'Vega (ν)' },
  { id: 'wvega', label: 'W-Vega' },
  { id: 'heatmap', label: 'Heatmap Matrix' },
];

export const PayoffChartCanvas: React.FC<Props> = ({
  bundle,
  evalParams,
  legs,
  frontDte,
}) => {
  const {
    chartMode,
    pricingMode,
    applyBetaAtExpiry,
    showT0Curve,
    showExpiryCurve,
    showConstIvGhost,
    zoomMinPrice,
    zoomMaxPrice,
    setField,
  } = useAppStore();

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 900, h: 400 });
  const [yZoomMult, setYZoomMult] = useState<number>(1.0);
  const [hoverInfo, setHoverInfo] = useState<{
    xPx: number;
    yPx: number;
    price: number;
    t0Pnl: number;
    expPnl: number;
    ghostPnl: number;
    point: PointGreeks;
  } | null>(null);

  const dragRef = useRef<{ active: boolean; startX: number; startMin: number; startMax: number }>({
    active: false,
    startX: 0,
    startMin: 0,
    startMax: 0,
  });

  // Track responsive container size via ResizeObserver
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 40 && cr.height > 40) {
          setDims({ w: Math.floor(cr.width), h: Math.floor(cr.height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const activeSeries = useMemo(() => {
    switch (chartMode) {
      case 'pnl_roc':
        return { y: bundle.selectedRoc, unit: '%', label: 'Selected Time ROC %', isPnl: true };
      case 'delta':
        return { y: bundle.deltaCurve, unit: 'Δ', label: 'Position Delta (sh)', isPnl: false };
      case 'gamma':
        return { y: bundle.gammaCurve, unit: 'Γ', label: 'Position Gamma', isPnl: false };
      case 'theta':
        return { y: bundle.thetaCurve, unit: '$/d', label: 'Position Theta ($/day)', isPnl: false };
      case 'vega':
        return { y: bundle.vegaCurve, unit: '$', label: 'Position Vega ($/1%)', isPnl: false };
      case 'wvega':
        return { y: bundle.wvegaCurve, unit: '$', label: 'Weighted Vega ($)', isPnl: false };
      default:
        return { y: bundle.selectedPnl, unit: '$', label: 'Selected Time P&L ($)', isPnl: true };
    }
  }, [bundle, chartMode]);

  // Draw 60 FPS HiDPI Canvas
  useEffect(() => {
    if (chartMode === 'heatmap') return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const W = dims.w;
    const H = dims.h;
    const targetW = Math.round(W * dpr);
    const targetH = Math.round(H * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = { top: 20, right: 20, bottom: 32, left: 64 };
    const plotW = Math.max(10, W - pad.left - pad.right);
    const plotH = Math.max(10, H - pad.top - pad.bottom);

    // Clear canvas
    ctx.fillStyle = '#090d14';
    ctx.fillRect(0, 0, W, H);

    const prices = bundle.prices;
    if (prices.length < 2) return;

    const minX = prices[0];
    const maxX = prices[prices.length - 1];
    const cap = Math.max(bundle.capital, 50);

    // Determine Y domain across visible series
    let minY = Infinity;
    let maxY = -Infinity;
    const pushRange = (arr: number[], scale: number = 1) => {
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i] * scale;
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    };

    pushRange(activeSeries.y);
    if (chartMode === 'pnl_dollar' || chartMode === 'pnl_roc') {
      const s = chartMode === 'pnl_roc' ? 100.0 / cap : 1.0;
      // Always lock Y-axis bounds across T+0 and Front Expiry so scrubbing/morphing never shifts the Y-scale
      pushRange(bundle.t0Pnl, s);
      pushRange(bundle.expiryPnl, s);
      if (showConstIvGhost) pushRange(bundle.constIvGhostPnl, s);
    }

    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0);
    const rawSpan = Math.max(maxY - minY, chartMode === 'gamma' ? 0.05 : 10);
    const midY = 0.5 * (maxY + minY);
    const halfSpan = 0.58 * rawSpan * yZoomMult;
    const yLo = midY - halfSpan;
    const yHi = midY + halfSpan;

    const xToPx = (x: number) => pad.left + ((x - minX) / Math.max(maxX - minX, 1e-6)) * plotW;
    const yToPx = (y: number) => pad.top + (1 - (y - yLo) / Math.max(yHi - yLo, 1e-6)) * plotH;

    // Clip inner plot area for curves & shading
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // 1. Danger Exit Trigger Shaded Zones (left of lowerTrigger, right of upperTrigger)
    if (bundle.lowerTrigger && bundle.lowerTrigger > minX) {
      const tx = xToPx(bundle.lowerTrigger);
      const grad = ctx.createLinearGradient(pad.left, 0, tx, 0);
      grad.addColorStop(0, 'rgba(244, 63, 94, 0.14)');
      grad.addColorStop(1, 'rgba(244, 63, 94, 0.03)');
      ctx.fillStyle = grad;
      ctx.fillRect(pad.left, pad.top, tx - pad.left, plotH);

      ctx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, pad.top);
      ctx.lineTo(tx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (bundle.upperTrigger && bundle.upperTrigger < maxX) {
      const tx = xToPx(bundle.upperTrigger);
      const grad = ctx.createLinearGradient(tx, 0, pad.left + plotW, 0);
      grad.addColorStop(0, 'rgba(244, 63, 94, 0.03)');
      grad.addColorStop(1, 'rgba(244, 63, 94, 0.14)');
      ctx.fillStyle = grad;
      ctx.fillRect(tx, pad.top, pad.left + plotW - tx, plotH);

      ctx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, pad.top);
      ctx.lineTo(tx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 2. +-1 SD and +-2 SD subtle vertical bands & bottom probability bell curve
    const spot = evalParams.spot;
    const sd1 = Math.max(bundle.sd1Move, spot * 0.005);
    const x1L = xToPx(spot - sd1);
    const x1R = xToPx(spot + sd1);
    ctx.fillStyle = 'rgba(148, 163, 184, 0.035)';
    ctx.fillRect(x1L, pad.top, x1R - x1L, plotH);

    // Bottom probability density silhouette (54px tall along bottom axis)
    const bellMaxH = Math.min(54, plotH * 0.22);
    const peakPdf = normPdf(0);
    ctx.beginPath();
    ctx.moveTo(xToPx(prices[0]), pad.top + plotH);
    for (let i = 0; i < prices.length; i++) {
      const z = (prices[i] - spot) / sd1;
      const hFrac = normPdf(z) / peakPdf;
      ctx.lineTo(xToPx(prices[i]), pad.top + plotH - hFrac * bellMaxH);
    }
    ctx.lineTo(xToPx(prices[prices.length - 1]), pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(34, 211, 238, 0.055)';
    ctx.fill();

    // 3. Grid lines (Y & X)
    ctx.strokeStyle = '#162032';
    ctx.lineWidth = 1;
    const yTicks = 6;
    for (let i = 0; i <= yTicks; i++) {
      const val = yLo + (i / yTicks) * (yHi - yLo);
      const py = yToPx(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
    }
    const xTicks = 8;
    for (let i = 0; i <= xTicks; i++) {
      const val = minX + (i / xTicks) * (maxX - minX);
      const px = xToPx(val);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
    }

    // Zero Y horizontal line
    const zeroY = yToPx(0);
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(pad.left + plotW, zeroY);
    ctx.stroke();

    // Current Spot vertical slice (Amber dashed)
    const spotX = xToPx(spot);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(spotX, pad.top);
    ctx.lineTo(spotX, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. Translucent Green (>0) and Coral (<0) fills to zero line for Primary Curve
    const primY = activeSeries.y;

    // Positive clip fill
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, Math.max(0, zeroY - pad.top));
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(xToPx(prices[0]), zeroY);
    for (let i = 0; i < prices.length; i++) {
      ctx.lineTo(xToPx(prices[i]), yToPx(primY[i]));
    }
    ctx.lineTo(xToPx(prices[prices.length - 1]), zeroY);
    ctx.closePath();
    const posGrad = ctx.createLinearGradient(0, pad.top, 0, zeroY);
    posGrad.addColorStop(0, 'rgba(16, 185, 129, 0.24)');
    posGrad.addColorStop(1, 'rgba(16, 185, 129, 0.03)');
    ctx.fillStyle = posGrad;
    ctx.fill();
    ctx.restore();

    // Negative clip fill
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, zeroY, plotW, Math.max(0, pad.top + plotH - zeroY));
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(xToPx(prices[0]), zeroY);
    for (let i = 0; i < prices.length; i++) {
      ctx.lineTo(xToPx(prices[i]), yToPx(primY[i]));
    }
    ctx.lineTo(xToPx(prices[prices.length - 1]), zeroY);
    ctx.closePath();
    const negGrad = ctx.createLinearGradient(0, zeroY, 0, pad.top + plotH);
    negGrad.addColorStop(0, 'rgba(244, 63, 94, 0.03)');
    negGrad.addColorStop(1, 'rgba(244, 63, 94, 0.22)');
    ctx.fillStyle = negGrad;
    ctx.fill();
    ctx.restore();

    // 5. Secondary comparison curves (in P&L modes)
    const drawLine = (
      arr: number[],
      scale: number,
      color: string,
      width: number,
      dash: number[] = []
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < prices.length; i++) {
        const px = xToPx(prices[i]);
        const py = yToPx(arr[i] * scale);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    if (chartMode === 'pnl_dollar' || chartMode === 'pnl_roc') {
      const s = chartMode === 'pnl_roc' ? 100.0 / cap : 1.0;
      if (showExpiryCurve) {
        drawLine(bundle.expiryPnl, s, '#94a3b8', 1.4, [5, 4]);
      }
      if (showConstIvGhost) {
        drawLine(bundle.constIvGhostPnl, s, '#c084fc', 1.5, [2, 3]);
      }
      if (showT0Curve) {
        drawLine(bundle.t0Pnl, s, '#22d3ee', 1.75, []);
      }
    }

    // 6. Primary Curve (Two-tone Emerald >= 0, Coral < 0)
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, Math.max(0, zeroY - pad.top));
    ctx.clip();
    drawLine(primY, 1.0, '#10b981', 2.6);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, zeroY, plotW, Math.max(0, pad.top + plotH - zeroY));
    ctx.clip();
    drawLine(primY, 1.0, '#f43f5e', 2.6);
    ctx.restore();

    // 7. Breakeven pills directly on the zero line
    if (chartMode === 'pnl_dollar' || chartMode === 'pnl_roc') {
      ctx.font = '600 10px "JetBrains Mono", monospace';
      for (const be of bundle.breakevens) {
        if (be < minX || be > maxX) continue;
        const bx = xToPx(be);
        ctx.fillStyle = '#f8fafc';
        ctx.beginPath();
        ctx.arc(bx, zeroY, 3.5, 0, Math.PI * 2);
        ctx.fill();

        const txt = `BE $${be.toFixed(1)}`;
        const tw = ctx.measureText(txt).width + 10;
        const pillY = Math.max(pad.top + 12, Math.min(pad.top + plotH - 16, zeroY - 18));
        ctx.fillStyle = 'rgba(16, 23, 35, 0.92)';
        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx - tw / 2, pillY, tw, 15, 3);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#e2e8f0';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(txt, bx, pillY + 7.5);
      }
    }

    // 8. Crosshair cursor lines & active dot
    if (hoverInfo) {
      const hx = xToPx(hoverInfo.price);
      let hoverVal = hoverInfo.point.pnl;
      if (chartMode === 'pnl_roc') hoverVal = (hoverInfo.point.pnl / cap) * 100.0;
      else if (chartMode === 'delta') hoverVal = hoverInfo.point.delta;
      else if (chartMode === 'gamma') hoverVal = hoverInfo.point.gamma;
      else if (chartMode === 'theta') hoverVal = hoverInfo.point.theta;
      else if (chartMode === 'vega') hoverVal = hoverInfo.point.vega;
      else if (chartMode === 'wvega') hoverVal = hoverInfo.point.weightedVega;

      const hy = yToPx(hoverVal);

      ctx.strokeStyle = 'rgba(248, 250, 252, 0.35)';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.moveTo(pad.left, hy);
      ctx.lineTo(pad.left + plotW, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = hoverVal >= 0 ? '#10b981' : '#f43f5e';
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore(); // end plot clip

    // 9. Outer Axes Labels (JetBrains Mono)
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    for (let i = 0; i <= yTicks; i++) {
      const val = yLo + (i / yTicks) * (yHi - yLo);
      const py = yToPx(val);
      let lbl: string;
      if (chartMode === 'pnl_dollar' || chartMode === 'theta' || chartMode === 'vega' || chartMode === 'wvega') {
        lbl = `${val >= 0 ? '+' : '-'}$${Math.abs(val).toFixed(Math.abs(val) >= 100 ? 0 : 1)}`;
      } else if (chartMode === 'pnl_roc') {
        lbl = `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`;
      } else if (chartMode === 'gamma') {
        lbl = val.toFixed(2);
      } else {
        lbl = val.toFixed(1);
      }
      ctx.fillText(lbl, pad.left - 7, py);
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= xTicks; i++) {
      const val = minX + (i / xTicks) * (maxX - minX);
      const px = xToPx(val);
      ctx.fillText(`$${val.toFixed(val >= 1000 ? 0 : 1)}`, px, pad.top + plotH + 7);
    }

    // SD markers on bottom axis
    for (const mult of [-2, -1, 1, 2]) {
      const sx = xToPx(spot + mult * sd1);
      if (sx > pad.left + 20 && sx < pad.left + plotW - 20) {
        ctx.fillStyle = 'rgba(34, 211, 238, 0.7)';
        ctx.fillText(`${mult > 0 ? '+' : ''}${mult}σ`, sx, pad.top + 3);
      }
    }

    // Spot tag at top
    if (spotX >= pad.left && spotX <= pad.left + plotW) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillText(`Spot $${spot.toFixed(2)}`, spotX, pad.top + 3);
    }
  }, [
    bundle,
    dims,
    chartMode,
    activeSeries,
    showT0Curve,
    showExpiryCurve,
    showConstIvGhost,
    yZoomMult,
    hoverInfo,
    evalParams.spot,
  ]);

  const getPriceFromClientX = (clientX: number): number | null => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return null;
    const rect = canvas.getBoundingClientRect();
    const padLeft = 64;
    const padRight = 20;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const relX = clientX - rect.left - padLeft;
    const frac = Math.min(1, Math.max(0, relX / plotW));
    const minX = bundle.prices[0];
    const maxX = bundle.prices[bundle.prices.length - 1];
    return minX + frac * (maxX - minX);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return;
    const rect = canvas.getBoundingClientRect();

    if (dragRef.current.active) {
      const padLeft = 64;
      const padRight = 20;
      const plotW = Math.max(10, rect.width - padLeft - padRight);
      const dxPx = e.clientX - dragRef.current.startX;
      const span = dragRef.current.startMax - dragRef.current.startMin;
      const shiftPrice = -(dxPx / plotW) * span;
      const nextMin = Math.max(0.5, dragRef.current.startMin + shiftPrice);
      const nextMax = Math.max(nextMin + 1.0, dragRef.current.startMax + shiftPrice);
      setField('zoomMinPrice', nextMin);
      setField('zoomMaxPrice', nextMax);
      return;
    }

    const hoveredPrice = getPriceFromClientX(e.clientX);
    if (hoveredPrice === null) return;

    const clampedDays = Math.min(Math.max(evalParams.daysForward, 0), frontDte);
    const pt = evaluatePositionAtPoint(legs, hoveredPrice, clampedDays, evalParams);
    pt.pnlPct = (pt.pnl / Math.max(bundle.capital, 50.0)) * 100.0;
    const t0 = evaluatePositionAtPoint(legs, hoveredPrice, 0.0, evalParams);
    const exp = evaluatePositionAtPoint(
      legs,
      hoveredPrice,
      frontDte,
      evalParams,
      evalParams.applyBetaAtExpiry ? undefined : 0.0
    );
    const ghost = evaluateOptionStratReference(legs, hoveredPrice, clampedDays, evalParams);

    setHoverInfo({
      xPx: e.clientX - rect.left,
      yPx: e.clientY - rect.top,
      price: hoveredPrice,
      t0Pnl: t0.pnl,
      expPnl: exp.pnl,
      ghostPnl: ghost.pnl,
      point: pt,
    });
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (bundle.prices.length < 2) return;
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startMin: bundle.prices[0],
      startMax: bundle.prices[bundle.prices.length - 1],
    };
  };

  const stopDrag = () => {
    dragRef.current.active = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (bundle.prices.length < 2) return;
    const factor = e.deltaY > 0 ? 1.14 : 0.88;

    // Shift+Wheel zooms Y axis independently; normal wheel zooms X price axis around cursor
    if (e.shiftKey) {
      setYZoomMult((prev) => Math.min(4.0, Math.max(0.25, prev * factor)));
      return;
    }

    const anchor = getPriceFromClientX(e.clientX) ?? evalParams.spot;
    const curMin = bundle.prices[0];
    const curMax = bundle.prices[bundle.prices.length - 1];
    const nextMin = Math.max(0.5, anchor - (anchor - curMin) * factor);
    const nextMax = Math.max(nextMin + 1.0, anchor + (curMax - anchor) * factor);
    setField('zoomMinPrice', nextMin);
    setField('zoomMaxPrice', nextMax);
  };

  const resetZoom = () => {
    setField('zoomMinPrice', null);
    setField('zoomMaxPrice', null);
    setYZoomMult(1.0);
  };

  const fitRange = (halfWidth: number) => {
    const s = evalParams.spot;
    setField('zoomMinPrice', Math.max(0.5, s - halfWidth));
    setField('zoomMaxPrice', s + halfWidth);
    setYZoomMult(1.0);
  };

  return (
    <div className="h-[520px] xl:h-[580px] shrink-0 flex flex-col bg-[#090d14] border-b border-[#1e293b] relative select-none overflow-hidden">
      {/* Sub-Mode Tabs + Curve Visibility + Zoom Toolbar */}
      <div className="px-3 py-1.5 bg-[#0c121d] border-b border-[#1e293b] flex flex-wrap items-center justify-between gap-2 shrink-0">
        {/* Thinkorswim-style Sub-Mode Tabs */}
        <div role="tablist" aria-label="Payoff chart sub-modes" className="flex flex-wrap items-center gap-1">
          {SUB_TABS.map((tab) => (
            <button
              key={tab.id}
              role="tab"
              aria-selected={chartMode === tab.id}
              type="button"
              onClick={() => setField('chartMode', tab.id)}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition cursor-pointer ${
                chartMode === tab.id
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'text-[#94a3b8] hover:text-[#f8fafc] border border-transparent'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Curve Toggles, Pricing Mode & Quick Zoom Presets */}
        {chartMode !== 'heatmap' && (
          <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
            {(chartMode === 'pnl_dollar' || chartMode === 'pnl_roc') && (
              <>
                <div
                  role="group"
                  aria-label="Chart pricing mode"
                  className="inline-flex items-center bg-[#090d14] border border-[#1e293b] rounded p-0.5"
                >
                  <button
                    type="button"
                    onClick={() => setField('pricingMode', 'realistic')}
                    title="Realistic (Spot-Vol / Slippage)"
                    className={`px-1.5 py-0.5 rounded font-medium cursor-pointer ${
                      pricingMode === 'realistic'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'text-[#94a3b8] hover:text-[#f8fafc]'
                    }`}
                  >
                    Realistic
                  </button>
                  <button
                    type="button"
                    onClick={() => setField('pricingMode', 'optionstrat')}
                    title="OptionStrat (Mid / Const-IV)"
                    className={`px-1.5 py-0.5 rounded font-medium cursor-pointer ${
                      pricingMode === 'optionstrat'
                        ? 'bg-purple-500/25 text-purple-300'
                        : 'text-[#94a3b8] hover:text-[#f8fafc]'
                    }`}
                  >
                    OptionStrat
                  </button>
                </div>
                <button
                  type="button"
                  onClick={() => setField('showT0Curve', !showT0Curve)}
                  className={`px-1.5 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${
                    showT0Curve
                      ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                      : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                  }`}
                >
                  <span className="w-2 h-0.5 bg-cyan-400 inline-block" />
                  <span>T+0 Now</span>
                </button>
                <button
                  type="button"
                  onClick={() => setField('showExpiryCurve', !showExpiryCurve)}
                  className={`px-1.5 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${
                    showExpiryCurve
                      ? 'border-slate-500/50 bg-slate-800/70 text-slate-200'
                      : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                  }`}
                >
                  <span className="w-2 h-0.5 border-t border-dashed border-slate-300 inline-block" />
                  <span>Front Exp</span>
                </button>
                <button
                  type="button"
                  onClick={() => setField('applyBetaAtExpiry', !applyBetaAtExpiry)}
                  title="Apply Spot-Vol β to Front Expiry tent (default off to match OptionStrat expiration tent)"
                  className={`px-1.5 py-0.5 rounded border cursor-pointer font-mono ${
                    applyBetaAtExpiry
                      ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                      : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                  }`}
                >
                  Exp β
                </button>
                <button
                  type="button"
                  onClick={() => setField('showConstIvGhost', !showConstIvGhost)}
                  title="Pure OptionStrat Reference (Mid fills, β = 0, no forward-variance scaling, zero slippage)"
                  className={`px-1.5 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${
                    showConstIvGhost
                      ? 'border-purple-500/50 bg-purple-500/15 text-purple-300'
                      : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                  }`}
                >
                  <Eye className="w-3 h-3" aria-hidden="true" />
                  <span>OptionStrat Ghost</span>
                </button>
                <div className="h-3.5 w-px bg-[#1e293b]" />
              </>
            )}

            <button
              type="button"
              onClick={() => fitRange(Math.max(bundle.sd1Move * 2, evalParams.spot * 0.02))}
              className="px-1.5 py-0.5 rounded bg-[#101723] border border-[#1e293b] hover:border-[#334155] text-[#94a3b8] hover:text-[#f8fafc] font-mono cursor-pointer"
            >
              ±2σ
            </button>
            <button
              type="button"
              onClick={() => fitRange(evalParams.spot * 0.05)}
              className="px-1.5 py-0.5 rounded bg-[#101723] border border-[#1e293b] hover:border-[#334155] text-[#94a3b8] hover:text-[#f8fafc] font-mono cursor-pointer"
            >
              ±5%
            </button>
            <button
              type="button"
              onClick={resetZoom}
              title="Reset X/Y Zoom (or double-click chart)"
              className={`px-1.5 py-0.5 rounded bg-[#101723] border flex items-center gap-1 cursor-pointer ${
                zoomMinPrice !== null || yZoomMult !== 1.0
                  ? 'border-amber-500/40 text-amber-300'
                  : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              {zoomMinPrice !== null ? (
                <RotateCcw className="w-3 h-3" aria-hidden="true" />
              ) : (
                <Maximize2 className="w-3 h-3" aria-hidden="true" />
              )}
              <span>Reset</span>
            </button>
          </div>
        )}
      </div>

      {/* Main Chart Body: Canvas or OptionStrat Heatmap Matrix */}
      {chartMode === 'heatmap' ? (
        <HeatmapMatrix
          legs={legs}
          evalParams={evalParams}
          frontDte={frontDte}
          capital={bundle.capital}
          sd1Move={bundle.sd1Move}
        />
      ) : (
        <div ref={containerRef} className="flex-1 relative w-full h-full">
          <canvas
            ref={canvasRef}
            onMouseMove={handleMouseMove}
            onMouseDown={handleMouseDown}
            onMouseUp={stopDrag}
            onMouseLeave={() => {
              stopDrag();
              setHoverInfo(null);
            }}
            onWheel={handleWheel}
            onDoubleClick={resetZoom}
            className="w-full h-full block cursor-crosshair"
          />

          {/* Floating Precision Crosshair HUD */}
          {hoverInfo && (
            <div
              style={{
                left:
                  hoverInfo.xPx > dims.w - 285
                    ? Math.max(70, hoverInfo.xPx - 268)
                    : hoverInfo.xPx + 14,
                top: Math.max(12, Math.min(dims.h - 148, hoverInfo.yPx - 30)),
              }}
              className="pointer-events-none absolute z-20 w-[254px] rounded bg-[#101723]/95 border border-[#334155] p-2 shadow-2xl text-[10px] font-mono space-y-1"
            >
              <div className="flex items-center justify-between border-b border-[#1e293b] pb-1">
                <span className="text-[#f8fafc] font-bold text-[11px]">
                  ${hoverInfo.price.toFixed(2)}
                </span>
                <span className="text-[#94a3b8]">
                  {(((hoverInfo.price - evalParams.spot) / evalParams.spot) * 100 >= 0 ? '+' : '') +
                    (((hoverInfo.price - evalParams.spot) / evalParams.spot) * 100).toFixed(2)}
                  % (
                  {((hoverInfo.price - evalParams.spot) / Math.max(bundle.sd1Move, 0.01) >= 0
                    ? '+'
                    : '') +
                    ((hoverInfo.price - evalParams.spot) / Math.max(bundle.sd1Move, 0.01)).toFixed(
                      2
                    )}
                  σ)
                </span>
              </div>

              <div className="grid grid-cols-2 gap-x-2 gap-y-0.5">
                <span className="text-[#94a3b8] font-sans">Selected Time:</span>
                <span
                  className={`text-right font-bold ${
                    hoverInfo.point.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {hoverInfo.point.pnl >= 0 ? '+' : '-'}$
                  {Math.abs(hoverInfo.point.pnl).toFixed(2)} ({hoverInfo.point.pnlPct >= 0 ? '+' : ''}
                  {hoverInfo.point.pnlPct.toFixed(1)}%)
                </span>

                <span className="text-cyan-400 font-sans">T+0 Now:</span>
                <span className="text-right text-cyan-300">
                  {hoverInfo.t0Pnl >= 0 ? '+' : '-'}${Math.abs(hoverInfo.t0Pnl).toFixed(2)}
                </span>

                <span className="text-slate-400 font-sans">Front Expiry:</span>
                <span className="text-right text-slate-200">
                  {hoverInfo.expPnl >= 0 ? '+' : '-'}${Math.abs(hoverInfo.expPnl).toFixed(2)}
                </span>

                {showConstIvGhost && (
                  <>
                    <span className="text-purple-300 font-sans">Const-IV Ghost:</span>
                    <span className="text-right text-purple-300">
                      {hoverInfo.ghostPnl >= 0 ? '+' : '-'}$
                      {Math.abs(hoverInfo.ghostPnl).toFixed(2)}
                    </span>
                  </>
                )}
              </div>

              <div className="border-t border-[#1e293b] pt-1 grid grid-cols-5 gap-1 text-center">
                <div>
                  <div className="text-[9px] text-[#94a3b8]">Δ</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.delta.toFixed(1)}</div>
                </div>
                <div>
                  <div className="text-[9px] text-[#94a3b8]">Γ</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.gamma.toFixed(2)}</div>
                </div>
                <div>
                  <div className="text-[9px] text-[#94a3b8]">Θ/d</div>
                  <div className={hoverInfo.point.theta >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    {hoverInfo.point.theta >= 0 ? '+' : ''}
                    {hoverInfo.point.theta.toFixed(0)}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] text-[#94a3b8]">Vega</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.vega.toFixed(0)}</div>
                </div>
                <div>
                  <div className="text-[9px] text-[#94a3b8]">W-ν</div>
                  <div className="text-cyan-300">{hoverInfo.point.weightedVega.toFixed(0)}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
