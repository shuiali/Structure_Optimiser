import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Focus, Maximize2, RotateCcw } from 'lucide-react';
import {
  ActiveLeg,
  CurveBundle,
  EvalParams,
  evaluatePositionAtPoint,
  lognormalPdfAtPrice,
  lognormalQuantilePrice,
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
  { id: 'heatmap', label: 'Heatmap' },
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
    showT0Curve,
    showExpiryCurve,
    zoomMinPrice,
    zoomMaxPrice,
    setField,
  } = useAppStore();

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 900, h: 420 });
  const [yZoomMult, setYZoomMult] = useState<number>(1.0);
  const [yFocusCore, setYFocusCore] = useState<boolean>(false);
  const [hoverCursor, setHoverCursor] = useState<{
    price: number;
    xPx: number;
    yPx: number;
  } | null>(null);

  const dragRef = useRef<{
    active: boolean;
    pointerId: number | null;
    startX: number;
    startMin: number;
    startMax: number;
    moved: boolean;
  }>({
    active: false,
    pointerId: null,
    startX: 0,
    startMin: 0,
    startMax: 0,
    moved: false,
  });

  const activePointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchRef = useRef<{
    active: boolean;
    startDist: number;
    anchorPrice: number;
    anchorFrac: number;
    startMin: number;
    startMax: number;
  }>({
    active: false,
    startDist: 0,
    anchorPrice: 0,
    anchorFrac: 0.5,
    startMin: 0,
    startMax: 0,
  });

  const activeLegs = useMemo(
    () => legs.filter((l) => l.enabled && l.qty !== 0),
    [legs]
  );

  // Re-attach ResizeObserver whenever switching back from Heatmap Matrix to Canvas
  useEffect(() => {
    if (chartMode === 'heatmap') return;
    const el = containerRef.current;
    if (!el) return;

    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 40 && rect.height > 40) {
        setDims((prev) => {
          const nw = Math.floor(rect.width);
          const nh = Math.floor(rect.height);
          return prev.w === nw && prev.h === nh ? prev : { w: nw, h: nh };
        });
      }
    };

    measure();
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 40 && cr.height > 40) {
          const nw = Math.floor(cr.width);
          const nh = Math.floor(cr.height);
          setDims((prev) => (prev.w === nw && prev.h === nh ? prev : { w: nw, h: nh }));
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [chartMode]);

  // Clear hover when switching away from canvas
  useEffect(() => {
    if (chartMode === 'heatmap') setHoverCursor(null);
  }, [chartMode]);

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

  const expiryLabel = 'Front Exp';

  // Live-derived hover evaluation so scrubbing time/IV/mode keeps crosshair locked onto curve
  const hoverInfo = useMemo(() => {
    if (!hoverCursor || activeLegs.length === 0) return null;
    const clampedDays = Math.min(Math.max(evalParams.daysForward, 0), frontDte);
    const pt = evaluatePositionAtPoint(activeLegs, hoverCursor.price, clampedDays, evalParams);
    pt.pnlPct =
      bundle.capital !== null && bundle.capital > 0
        ? (pt.pnl / Math.max(bundle.capital, 50.0)) * 100.0
        : null;
    const t0 = evaluatePositionAtPoint(activeLegs, hoverCursor.price, 0.0, evalParams);
    const exp = evaluatePositionAtPoint(activeLegs, hoverCursor.price, frontDte, evalParams);
    return {
      xPx: hoverCursor.xPx,
      yPx: hoverCursor.yPx,
      price: hoverCursor.price,
      t0Pnl: t0.pnl,
      expPnl: exp.pnl,
      point: pt,
    };
  }, [hoverCursor, activeLegs, evalParams, frontDte, bundle.capital]);

  // Native non-passive wheel listener so zooming never scrolls the page or logs passive warnings
  const wheelHandlerRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (e: WheelEvent) => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return;
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.14 : 0.88;

    // Shift+Wheel zooms Y axis around $0; normal wheel zooms X price axis around cursor
    if (e.shiftKey) {
      setYZoomMult((prev) => Math.min(4.0, Math.max(0.2, prev * factor)));
      return;
    }

    const rect = canvas.getBoundingClientRect();
    const padLeft = 66;
    const padRight = 22;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const relX = e.clientX - rect.left - padLeft;
    const frac = Math.min(1, Math.max(0, relX / plotW));
    const curMin = bundle.prices[0];
    const curMax = bundle.prices[bundle.prices.length - 1];
    const anchor = curMin + frac * (curMax - curMin);
    const nextMin = Math.max(0.5, anchor - (anchor - curMin) * factor);
    const nextMax = Math.max(nextMin + 1.0, anchor + (curMax - anchor) * factor);
    setField('zoomMinPrice', nextMin);
    setField('zoomMaxPrice', nextMax);
  };

  useEffect(() => {
    if (chartMode === 'heatmap') return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const listener = (e: WheelEvent) => wheelHandlerRef.current(e);
    canvas.addEventListener('wheel', listener, { passive: false });
    return () => canvas.removeEventListener('wheel', listener);
  }, [chartMode]);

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

    const pad = { top: 24, right: 22, bottom: 34, left: 66 };
    const plotW = Math.max(10, W - pad.left - pad.right);
    const plotH = Math.max(10, H - pad.top - pad.bottom);

    // Clear canvas
    ctx.fillStyle = '#090d14';
    ctx.fillRect(0, 0, W, H);

    const prices = bundle.prices;
    if (prices.length < 2 || activeLegs.length === 0) {
      ctx.fillStyle = '#64748b';
      ctx.font = '500 12px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        'Select a discovered structure on the left or click "+ Add Leg" below to visualize its payoff.',
        W / 2,
        H / 2
      );
      return;
    }

    const minX = prices[0];
    const maxX = prices[prices.length - 1];
    const hasFiniteCap = bundle.capital !== null && bundle.capital > 0;
    const cap = hasFiniteCap ? Math.max(bundle.capital as number, 50) : null;
    const spot = evalParams.spot;
    const isPnlMode = chartMode === 'pnl_dollar' || chartMode === 'pnl_roc';

    // Anchor Y-axis domain across the full time-evolution envelope [t0, selected, expiry]
    // and anchor core tent width to frontDte so scrubbing the time slider NEVER jumps the frame.
    let minY = Infinity;
    let maxY = -Infinity;
    const sigmaFrame = Math.max(bundle.sigmaPhys || 0.2, 0.08);
    const sd1Front = Math.max(spot * sigmaFrame * Math.sqrt(Math.max(frontDte, 0.5) / 365.0), spot * 0.008);
    const coreLo = Math.max(minX, spot - Math.max(2.5 * sd1Front, spot * 0.03));
    const coreHi = Math.min(maxX, spot + Math.max(2.5 * sd1Front, spot * 0.03));

    const pushRange = (arr: number[], scale: number = 1, coreOnly: boolean = false) => {
      for (let i = 0; i < arr.length; i++) {
        if (coreOnly && (prices[i] < coreLo || prices[i] > coreHi)) continue;
        const v = arr[i] * scale;
        if (!Number.isFinite(v)) continue;
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    };

    const useCore = isPnlMode && yFocusCore && coreHi > coreLo + 0.5;
    pushRange(activeSeries.y, 1.0, useCore);
    if (isPnlMode) {
      const s = chartMode === 'pnl_roc' ? (cap !== null ? 100.0 / cap : Number.NaN) : 1.0;
      pushRange(bundle.t0Pnl, s, useCore);
      pushRange(bundle.expiryPnl, s, useCore);
    }

    if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
      minY = -100;
      maxY = 100;
    }

    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0);
    const minPad = chartMode === 'gamma' ? 0.02 : isPnlMode ? 12 : 2;
    const rawSpan = Math.max(maxY - minY, minPad);

    // Zero-anchored Y-zoom: zooming IN with Shift+Wheel preserves $0 visibility and focuses the tent
    let yLo: number;
    let yHi: number;
    if (isPnlMode && maxY > 0 && minY < 0) {
      const topRoom = Math.max(maxY, rawSpan * 0.12) * 1.18 * yZoomMult;
      const botRoom = Math.max(-minY, rawSpan * 0.12) * 1.14 * yZoomMult;
      yHi = topRoom;
      yLo = -botRoom;
    } else {
      const midY = 0.5 * (maxY + minY);
      const halfSpan = 0.58 * rawSpan * yZoomMult;
      yLo = midY - halfSpan;
      yHi = midY + halfSpan;
    }

    const xToPx = (x: number) => pad.left + ((x - minX) / Math.max(maxX - minX, 1e-6)) * plotW;
    const yToPx = (y: number) => pad.top + (1 - (y - yLo) / Math.max(yHi - yLo, 1e-6)) * plotH;

    const zeroYRaw = yToPx(0);
    const zeroY = Math.max(pad.top, Math.min(pad.top + plotH, zeroYRaw));
    const zeroInPlot = zeroYRaw >= pad.top && zeroYRaw <= pad.top + plotH;

    // Clip inner plot area for curves & shading
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // 1. Danger Exit Trigger Shaded Zones (only in P&L modes)
    if (isPnlMode && bundle.lowerTrigger && bundle.lowerTrigger > minX) {
      const tx = Math.min(pad.left + plotW, xToPx(bundle.lowerTrigger));
      if (tx > pad.left) {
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

        if (tx > pad.left + 32 && tx < pad.left + plotW - 32) {
          ctx.font = '500 9px "JetBrains Mono", monospace';
          ctx.fillStyle = 'rgba(251, 113, 133, 0.85)';
          ctx.textAlign = 'right';
          ctx.textBaseline = 'top';
          ctx.fillText(`Stop $${bundle.lowerTrigger.toFixed(0)}`, tx - 4, pad.top + 26);
        }
      }
    }
    if (isPnlMode && bundle.upperTrigger && bundle.upperTrigger < maxX) {
      const tx = Math.max(pad.left, xToPx(bundle.upperTrigger));
      if (tx < pad.left + plotW) {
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

        if (tx > pad.left + 32 && tx < pad.left + plotW - 32) {
          ctx.font = '500 9px "JetBrains Mono", monospace';
          ctx.fillStyle = 'rgba(251, 113, 133, 0.85)';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'top';
          ctx.fillText(`Stop $${bundle.upperTrigger.toFixed(0)}`, tx + 4, pad.top + 26);
        }
      }
    }

    // 2. Rolling ±1σ and ±2σ lognormal vertical bands + bottom lognormal PDF (rolls live with time slider)
    const sigmaPdf = Math.max(bundle.sigmaPhys || 0.2, 1e-4);
    const tPdf = Math.max(bundle.evalTimeYears || 0.05 / 365.0, 1e-6);
    const driftPdf = Number.isFinite(bundle.rnDrift) ? bundle.rnDrift : 0.0;
    const lo2SdPrice = lognormalQuantilePrice(spot, sigmaPdf, tPdf, driftPdf, -2);
    const hi2SdPrice = lognormalQuantilePrice(spot, sigmaPdf, tPdf, driftPdf, 2);
    const lo1SdPrice = lognormalQuantilePrice(spot, sigmaPdf, tPdf, driftPdf, -1);
    const hi1SdPrice = lognormalQuantilePrice(spot, sigmaPdf, tPdf, driftPdf, 1);

    const x2L = xToPx(lo2SdPrice);
    const x2R = xToPx(hi2SdPrice);
    ctx.fillStyle = 'rgba(148, 163, 184, 0.025)';
    ctx.fillRect(x2L, pad.top, x2R - x2L, plotH);

    const x1L = xToPx(lo1SdPrice);
    const x1R = xToPx(hi1SdPrice);
    ctx.fillStyle = 'rgba(34, 211, 238, 0.055)';
    ctx.fillRect(x1L, pad.top, x1R - x1L, plotH);

    // Crisp vertical rolling ±1σ (cyan) and ±2σ (slate) guide lines
    for (const [qPrice, color, dash] of [
      [lo2SdPrice, 'rgba(148, 163, 184, 0.30)', [3, 4]],
      [hi2SdPrice, 'rgba(148, 163, 184, 0.30)', [3, 4]],
      [lo1SdPrice, 'rgba(34, 211, 238, 0.42)', [4, 4]],
      [hi1SdPrice, 'rgba(34, 211, 238, 0.42)', [4, 4]],
    ] as [number, string, number[]][]) {
      const gx = xToPx(qPrice);
      if (gx > pad.left + 2 && gx < pad.left + plotW - 2) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(gx, pad.top);
        ctx.lineTo(gx, pad.top + plotH);
        ctx.stroke();
        ctx.restore();
      }
    }

    const bellMaxH = Math.min(54, plotH * 0.22);
    const modePrice = Math.max(
      1e-4,
      spot * Math.exp((driftPdf - 1.5 * sigmaPdf * sigmaPdf) * tPdf)
    );
    let peakPdf = lognormalPdfAtPrice(modePrice, spot, sigmaPdf, tPdf, driftPdf);
    const pdfVals = new Array<number>(prices.length);
    for (let i = 0; i < prices.length; i++) {
      const pVal = lognormalPdfAtPrice(prices[i], spot, sigmaPdf, tPdf, driftPdf);
      pdfVals[i] = pVal;
      if (pVal > peakPdf) peakPdf = pVal;
    }
    const safePeak = Math.max(peakPdf, 1e-12);
    ctx.beginPath();
    ctx.moveTo(xToPx(prices[0]), pad.top + plotH);
    for (let i = 0; i < prices.length; i++) {
      const hFrac = pdfVals[i] / safePeak;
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
    if (zeroInPlot) {
      ctx.strokeStyle = '#475569';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(pad.left, zeroY);
      ctx.lineTo(pad.left + plotW, zeroY);
      ctx.stroke();

      // Robust ATM Interval [L_rob, U_rob] cyan accent bar along zero line
      if (isPnlMode && bundle.robustAtmBufferPct > 0) {
        const robL = bundle.robustLowerBe ?? minX;
        const robU = bundle.robustUpperBe ?? maxX;
        const rxL = Math.max(pad.left, xToPx(robL));
        const rxR = Math.min(pad.left + plotW, xToPx(robU));
        if (rxR > rxL + 2) {
          ctx.fillStyle = 'rgba(34, 211, 238, 0.35)';
          ctx.fillRect(rxL, zeroY - 2, rxR - rxL, 4);
        }
      }
    }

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

    if (zeroY > pad.top + 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, plotW, zeroY - pad.top);
      ctx.clip();
      ctx.beginPath();
      ctx.moveTo(xToPx(prices[0]), zeroY);
      for (let i = 0; i < prices.length; i++) {
        const py = Number.isFinite(primY[i]) ? yToPx(primY[i]) : zeroY;
        ctx.lineTo(xToPx(prices[i]), py);
      }
      ctx.lineTo(xToPx(prices[prices.length - 1]), zeroY);
      ctx.closePath();
      const posGrad = ctx.createLinearGradient(0, pad.top, 0, zeroY);
      posGrad.addColorStop(0, 'rgba(16, 185, 129, 0.24)');
      posGrad.addColorStop(1, 'rgba(16, 185, 129, 0.03)');
      ctx.fillStyle = posGrad;
      ctx.fill();
      ctx.restore();
    }

    if (pad.top + plotH - zeroY > 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.left, zeroY, plotW, pad.top + plotH - zeroY);
      ctx.clip();
      ctx.beginPath();
      ctx.moveTo(xToPx(prices[0]), zeroY);
      for (let i = 0; i < prices.length; i++) {
        const py = Number.isFinite(primY[i]) ? yToPx(primY[i]) : zeroY;
        ctx.lineTo(xToPx(prices[i]), py);
      }
      ctx.lineTo(xToPx(prices[prices.length - 1]), zeroY);
      ctx.closePath();
      const negGrad = ctx.createLinearGradient(0, zeroY, 0, pad.top + plotH);
      negGrad.addColorStop(0, 'rgba(244, 63, 94, 0.03)');
      negGrad.addColorStop(1, 'rgba(244, 63, 94, 0.22)');
      ctx.fillStyle = negGrad;
      ctx.fill();
      ctx.restore();
    }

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
      let started = false;
      for (let i = 0; i < prices.length; i++) {
        const v = arr[i] * scale;
        if (!Number.isFinite(v)) {
          started = false;
          continue;
        }
        const px = xToPx(prices[i]);
        const py = yToPx(v);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();
    };

    if (isPnlMode) {
      const s = chartMode === 'pnl_roc' ? (cap !== null ? 100.0 / cap : Number.NaN) : 1.0;
      if (showExpiryCurve) {
        drawLine(bundle.expiryPnl, s, '#94a3b8', 1.4, [5, 4]);
      }
      if (showT0Curve) {
        drawLine(bundle.t0Pnl, s, '#22d3ee', 1.75, []);
      }
    }

    // 6. Primary Curve (Two-tone Emerald >= 0, Coral < 0)
    if (zeroY > pad.top) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, plotW, zeroY - pad.top);
      ctx.clip();
      drawLine(primY, 1.0, '#10b981', 2.6);
      ctx.restore();
    }

    if (pad.top + plotH > zeroY) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.left, zeroY, plotW, pad.top + plotH - zeroY);
      ctx.clip();
      drawLine(primY, 1.0, '#f43f5e', 2.6);
      ctx.restore();
    }

    // 7. Active Leg Strike Markers along bottom border (emerald ▲ long, coral ▼ short)
    const strikeMap = new Map<number, { longQty: number; shortQty: number }>();
    for (const l of activeLegs) {
      const cur = strikeMap.get(l.strike) ?? { longQty: 0, shortQty: 0 };
      if (l.qty > 0) cur.longQty += l.qty;
      else cur.shortQty += Math.abs(l.qty);
      strikeMap.set(l.strike, cur);
    }
    const sortedStrikes = Array.from(strikeMap.entries()).sort((a, b) => a[0] - b[0]);
    let lastStrikeLabelX = -1e9;
    ctx.font = '500 9px "JetBrains Mono", monospace';
    for (const [k, info] of sortedStrikes) {
      if (k < minX || k > maxX) continue;
      const kx = xToPx(k);
      const baseY = pad.top + plotH;
      const isMixed = info.longQty > 0 && info.shortQty > 0;
      const isLong = info.longQty > 0 && info.shortQty === 0;
      ctx.fillStyle = isMixed ? '#f59e0b' : isLong ? '#10b981' : '#f43f5e';
      ctx.beginPath();
      if (isLong) {
        ctx.moveTo(kx, baseY - 7);
        ctx.lineTo(kx - 4, baseY - 1);
        ctx.lineTo(kx + 4, baseY - 1);
      } else {
        ctx.moveTo(kx, baseY - 1);
        ctx.lineTo(kx - 4, baseY - 7);
        ctx.lineTo(kx + 4, baseY - 7);
      }
      ctx.closePath();
      ctx.fill();

      if (kx - lastStrikeLabelX > 36 && kx > pad.left + 16 && kx < pad.left + plotW - 16) {
        ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${k}`, kx, baseY - 9);
        lastStrikeLabelX = kx;
      }
    }

    // 8. Breakeven pills directly on the zero line with horizontal collision staggering & edge clamping
    if (isPnlMode && zeroInPlot) {
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const visibleBes = bundle.breakevens.filter((be) => be >= minX && be <= maxX);
      const placed: { xL: number; xR: number; row: number }[] = [];

      for (const be of visibleBes) {
        const bx = xToPx(be);
        ctx.fillStyle = '#f8fafc';
        ctx.beginPath();
        ctx.arc(bx, zeroY, 3.5, 0, Math.PI * 2);
        ctx.fill();

        const txt = `BE $${be.toFixed(1)}`;
        const tw = ctx.measureText(txt).width + 10;
        const clampedCx = Math.max(
          pad.left + tw / 2 + 2,
          Math.min(pad.left + plotW - tw / 2 - 2, bx)
        );
        const xL = clampedCx - tw / 2;
        const xR = clampedCx + tw / 2;

        let row = 0;
        while (
          placed.some((p) => p.row === row && !(xR + 4 < p.xL || xL - 4 > p.xR)) &&
          row < 3
        ) {
          row += 1;
        }
        placed.push({ xL, xR, row });

        const rawPillY = zeroY - 20 - row * 17;
        const pillY = Math.max(pad.top + 22, Math.min(pad.top + plotH - 22, rawPillY));

        ctx.fillStyle = 'rgba(16, 23, 35, 0.94)';
        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(xL, pillY, tw, 15, 3);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#e2e8f0';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(txt, clampedCx, pillY + 7.5);
      }
    }

    // 9. Lognormal SD markers tucked cleanly at bottom inside probability density curve
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    for (const mult of [-2, -1, 1, 2]) {
      const qPrice = lognormalQuantilePrice(spot, sigmaPdf, tPdf, driftPdf, mult);
      const sx = xToPx(qPrice);
      if (sx > pad.left + 18 && sx < pad.left + plotW - 18) {
        ctx.fillStyle = 'rgba(34, 211, 238, 0.72)';
        ctx.fillText(`${mult > 0 ? '+' : ''}${mult}σ`, sx, pad.top + plotH - 20);
      }
    }

    // 10. Compact on-canvas Curve Legend (top-left)
    const legendItems: { label: string; color: string; dash: number[] }[] = [
      {
        label: isPnlMode
          ? `Selected (t+${Math.min(evalParams.daysForward, frontDte).toFixed(1)}d)`
          : activeSeries.label,
        color: '#10b981',
        dash: [],
      },
    ];
    if (isPnlMode) {
      if (showT0Curve) legendItems.push({ label: 'T+0 Now', color: '#22d3ee', dash: [] });
      if (showExpiryCurve) legendItems.push({ label: expiryLabel, color: '#94a3b8', dash: [4, 3] });
    }
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    let lx = pad.left + 8;
    const ly = pad.top + 10;
    for (const item of legendItems) {
      const itemW = 16 + ctx.measureText(item.label).width + 10;
      if (lx + itemW > pad.left + plotW - 8) break;
      ctx.save();
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(item.dash);
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(lx + 12, ly);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#cbd5e1';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(item.label, lx + 16, ly);
      lx += itemW;
    }

    // 10b. Live Rolling Green-Sigma Band Pill (top-right inside plot)
    if (isPnlMode) {
      const gSym = bundle.greenSigmaSym;
      const gDn = bundle.greenSigmaDown;
      const gUp = bundle.greenSigmaUp;
      const badgeTxt =
        gSym > 0
          ? `Green Band ±${gSym.toFixed(2)}σ (-${gDn.toFixed(1)}σ/+${gUp.toFixed(1)}σ)${
              gSym >= 2.0 ? ' ✓±2σ' : gSym >= 1.0 ? ' ✓±1σ' : ''
            }`
          : 'ATM Core Red (0.00σ)';
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const bw = ctx.measureText(badgeTxt).width + 14;
      const bx = pad.left + plotW - bw - 8;
      const by = pad.top + 4;
      if (bx > lx + 8) {
        const bgCol =
          gSym >= 2.0
            ? 'rgba(34, 211, 238, 0.16)'
            : gSym >= 1.0
              ? 'rgba(16, 185, 129, 0.16)'
              : gSym > 0
                ? 'rgba(245, 158, 11, 0.15)'
                : 'rgba(244, 63, 94, 0.16)';
        const bdCol =
          gSym >= 2.0
            ? 'rgba(34, 211, 238, 0.55)'
            : gSym >= 1.0
              ? 'rgba(16, 185, 129, 0.55)'
              : gSym > 0
                ? 'rgba(245, 158, 11, 0.5)'
                : 'rgba(244, 63, 94, 0.55)';
        const txCol =
          gSym >= 2.0 ? '#67e8f9' : gSym >= 1.0 ? '#34d399' : gSym > 0 ? '#fcd34d' : '#fda4af';
        ctx.fillStyle = bgCol;
        ctx.strokeStyle = bdCol;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, 18, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = txCol;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeTxt, bx + bw / 2, by + 9);
      }
    }

    // 11. Crosshair cursor lines & active dot (always locked onto curve)
    if (hoverInfo) {
      const hx = xToPx(hoverInfo.price);
      let hoverVal = hoverInfo.point.pnl;
      if (chartMode === 'pnl_roc') hoverVal = cap !== null ? (hoverInfo.point.pnl / cap) * 100.0 : 0.0;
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

    // 12. Outer Axes Labels (JetBrains Mono)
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
      ctx.fillText(`$${val.toFixed(val >= 1000 ? 0 : 1)}`, px, pad.top + plotH + 8);
    }

    // Spot pill at top axis (never collides with +-1 SD markers)
    if (spotX >= pad.left && spotX <= pad.left + plotW) {
      const sTxt = `Spot $${spot.toFixed(2)}`;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const sw = ctx.measureText(sTxt).width + 10;
      const sxClamped = Math.max(pad.left + sw / 2, Math.min(pad.left + plotW - sw / 2, spotX));
      ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(sxClamped - sw / 2, 4, sw, 16, 3);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#fbbf24';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(sTxt, sxClamped, 12);
    }
  }, [
    bundle,
    dims,
    chartMode,
    activeSeries,
    activeLegs,
    showT0Curve,
    showExpiryCurve,
    yZoomMult,
    yFocusCore,
    hoverInfo,
    evalParams.spot,
    evalParams.daysForward,
    frontDte,
    expiryLabel,
  ]);

  const getPriceFromClientX = (clientX: number): number | null => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return null;
    const rect = canvas.getBoundingClientRect();
    const padLeft = 66;
    const padRight = 22;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const relX = clientX - rect.left - padLeft;
    const frac = Math.min(1, Math.max(0, relX / plotW));
    const minX = bundle.prices[0];
    const maxX = bundle.prices[bundle.prices.length - 1];
    return minX + frac * (maxX - minX);
  };

  const updateHoverAtClient = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    const hoveredPrice = getPriceFromClientX(clientX);
    if (hoveredPrice === null) return;
    setHoverCursor({
      price: hoveredPrice,
      xPx: clientX - rect.left,
      yPx: clientY - rect.top,
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic pointer events without an active browser capture target
    }
    activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (activePointersRef.current.size === 2) {
      // Enter two-finger pinch-to-zoom mode
      const pts = Array.from(activePointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const midX = 0.5 * (pts[0].x + pts[1].x);
      const rect = canvas.getBoundingClientRect();
      const padLeft = 66;
      const padRight = 22;
      const plotW = Math.max(10, rect.width - padLeft - padRight);
      const frac = Math.min(1, Math.max(0, (midX - rect.left - padLeft) / plotW));
      const curMin = bundle.prices[0];
      const curMax = bundle.prices[bundle.prices.length - 1];
      dragRef.current.active = false;
      pinchRef.current = {
        active: true,
        startDist: Math.max(dist, 8),
        anchorPrice: curMin + frac * (curMax - curMin),
        anchorFrac: frac,
        startMin: curMin,
        startMax: curMax,
      };
      return;
    }

    if (activePointersRef.current.size === 1) {
      dragRef.current = {
        active: true,
        pointerId: e.pointerId,
        startX: e.clientX,
        startMin: bundle.prices[0],
        startMax: bundle.prices[bundle.prices.length - 1],
        moved: false,
      };
      // Tap-to-inspect crosshair for touch/pen immediately shows HUD at tapped strike
      if (e.pointerType !== 'mouse') {
        updateHoverAtClient(e.clientX, e.clientY);
      }
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || bundle.prices.length < 2) return;
    const rect = canvas.getBoundingClientRect();

    if (activePointersRef.current.has(e.pointerId)) {
      activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (pinchRef.current.active && activePointersRef.current.size >= 2) {
      const pts = Array.from(activePointersRef.current.values());
      const curDist = Math.max(8, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
      const scale = Math.min(5.0, Math.max(0.2, pinchRef.current.startDist / curDist));
      const anchor = pinchRef.current.anchorPrice;
      const nextMin = Math.max(0.5, anchor - (anchor - pinchRef.current.startMin) * scale);
      const nextMax = Math.max(nextMin + 1.0, anchor + (pinchRef.current.startMax - anchor) * scale);
      setField('zoomMinPrice', nextMin);
      setField('zoomMaxPrice', nextMax);
      return;
    }

    if (dragRef.current.active && dragRef.current.pointerId === e.pointerId) {
      const dxPx = e.clientX - dragRef.current.startX;
      if (Math.abs(dxPx) > 4 || dragRef.current.moved) {
        dragRef.current.moved = true;
        const padLeft = 66;
        const padRight = 22;
        const plotW = Math.max(10, rect.width - padLeft - padRight);
        const span = dragRef.current.startMax - dragRef.current.startMin;
        const shiftPrice = -(dxPx / plotW) * span;
        const nextMin = Math.max(0.5, dragRef.current.startMin + shiftPrice);
        const nextMax = Math.max(nextMin + 1.0, dragRef.current.startMax + shiftPrice);
        setField('zoomMinPrice', nextMin);
        setField('zoomMaxPrice', nextMax);
      }
      return;
    }

    if (activePointersRef.current.size === 0) {
      updateHoverAtClient(e.clientX, e.clientY);
    }
  };

  const endPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic events
    }
    activePointersRef.current.delete(e.pointerId);

    if (activePointersRef.current.size < 2) {
      pinchRef.current.active = false;
    }

    if (activePointersRef.current.size === 1) {
      // Seamlessly hand off remaining finger to single-pointer pan without jump
      const [[remId, pt]] = Array.from(activePointersRef.current.entries());
      dragRef.current = {
        active: true,
        pointerId: remId,
        startX: pt.x,
        startMin: bundle.prices[0],
        startMax: bundle.prices[bundle.prices.length - 1],
        moved: true,
      };
    } else if (activePointersRef.current.size === 0) {
      dragRef.current.active = false;
      dragRef.current.pointerId = null;
    }
  };

  const handlePointerLeave = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.pointerType === 'mouse' && activePointersRef.current.size === 0) {
      dragRef.current.active = false;
      setHoverCursor(null);
    }
  };

  const resetZoom = () => {
    setField('zoomMinPrice', null);
    setField('zoomMaxPrice', null);
    setYZoomMult(1.0);
    setYFocusCore(false);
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
                    title="Flat-IV Reference (Mid fills, β = 0, constant IV)"
                    className={`px-1.5 py-0.5 rounded font-medium cursor-pointer ${
                      pricingMode === 'optionstrat'
                        ? 'bg-purple-500/25 text-purple-300'
                        : 'text-[#94a3b8] hover:text-[#f8fafc]'
                    }`}
                  >
                    Flat IV (β=0)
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
                  <span>{expiryLabel}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setYFocusCore((v) => !v);
                    setYZoomMult(1.0);
                  }}
                  title="Fit Y-axis to +-2.5 SD core tent so extreme tail wings don't compress ATM profit"
                  className={`px-1.5 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${
                    yFocusCore
                      ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                      : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
                  }`}
                >
                  <Focus className="w-3 h-3" aria-hidden="true" />
                  <span>Fit Tent</span>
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
              title="Reset X/Y Zoom (or double-click chart; Shift+Wheel zooms Y around $0)"
              className={`px-1.5 py-0.5 rounded bg-[#101723] border flex items-center gap-1 cursor-pointer ${
                zoomMinPrice !== null || yZoomMult !== 1.0 || yFocusCore
                  ? 'border-amber-500/40 text-amber-300'
                  : 'border-[#1e293b] text-[#94a3b8] hover:text-[#f8fafc]'
              }`}
            >
              {zoomMinPrice !== null || yZoomMult !== 1.0 || yFocusCore ? (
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
        <div ref={containerRef} className="flex-1 min-h-0 relative w-full overflow-hidden">
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={endPointer}
            onPointerCancel={endPointer}
            onLostPointerCapture={endPointer}
            onPointerLeave={handlePointerLeave}
            onDoubleClick={resetZoom}
            style={{ touchAction: 'none' }}
            className="absolute inset-0 w-full h-full block cursor-crosshair"
          />

          {/* Undefined-Risk ROC % Guard Overlay */}
          {chartMode === 'pnl_roc' && (!bundle.isDefinedRisk || bundle.capital === null) && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#070b12]/80 backdrop-blur-[2px] p-4">
              <div className="max-w-sm rounded-lg bg-[#0d1420] border border-rose-500/40 px-4 py-3 text-center shadow-2xl space-y-2">
                <div className="text-[12px] font-semibold text-rose-300">
                  % ROC Unavailable — Undefined Risk Position
                </div>
                <p className="text-[11px] text-[#94a3b8] leading-relaxed">
                  Unbounded risk positions have no finite defined-risk capital denominator, so % ROC
                  is intentionally suppressed rather than fabricated.
                </p>
                <button
                  type="button"
                  onClick={() => setField('chartMode', 'pnl_dollar')}
                  className="px-3 py-1 rounded-md bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 text-[11px] font-semibold cursor-pointer"
                >
                  Switch to P&amp;L ($)
                </button>
              </div>
            </div>
          )}

          {/* Floating Precision Crosshair HUD */}
          {hoverInfo && (
            <div
              style={{
                left:
                  hoverInfo.xPx > dims.w - 295
                    ? Math.max(70, hoverInfo.xPx - 280)
                    : hoverInfo.xPx + 14,
                top: Math.max(12, Math.min(dims.h - 196, hoverInfo.yPx - 30)),
              }}
              className="pointer-events-none absolute z-20 w-[268px] rounded-lg surface-glass border border-[#334155]/90 p-2.5 shadow-2xl text-[10px] font-mono space-y-1"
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
                  {Math.abs(hoverInfo.point.pnl).toFixed(2)} (
                  {hoverInfo.point.pnlPct !== null
                    ? `${hoverInfo.point.pnlPct >= 0 ? '+' : ''}${hoverInfo.point.pnlPct.toFixed(1)}%`
                    : 'ROC N/A'}
                  )
                </span>

                <span className="text-cyan-400 font-sans">T+0 Now:</span>
                <span className="text-right text-cyan-300">
                  {hoverInfo.t0Pnl >= 0 ? '+' : '-'}${Math.abs(hoverInfo.t0Pnl).toFixed(2)}
                </span>

                <span className="text-slate-400 font-sans">{expiryLabel}:</span>
                <span className="text-right text-slate-200">
                  {hoverInfo.expPnl >= 0 ? '+' : '-'}${Math.abs(hoverInfo.expPnl).toFixed(2)}
                </span>
              </div>

              <div className="border-t border-[#1e293b] pt-1 grid grid-cols-7 gap-0.5 text-center">
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Δ</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.delta.toFixed(1)}</div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Γ</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.gamma.toFixed(2)}</div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Θ/d</div>
                  <div className={hoverInfo.point.theta >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    {hoverInfo.point.theta >= 0 ? '+' : ''}
                    {hoverInfo.point.theta.toFixed(0)}
                  </div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">ν</div>
                  <div className="text-[#f8fafc]">{hoverInfo.point.vega.toFixed(0)}</div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Wν</div>
                  <div className="text-cyan-300">{hoverInfo.point.weightedVega.toFixed(0)}</div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Vg</div>
                  <div className={hoverInfo.point.volga >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                    {hoverInfo.point.volga.toFixed(1)}
                  </div>
                </div>
                <div>
                  <div className="text-[8.5px] text-[#94a3b8]">Vn</div>
                  <div className="text-cyan-200">{hoverInfo.point.vanna.toFixed(1)}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
