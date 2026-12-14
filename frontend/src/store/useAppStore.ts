import { create } from 'zustand';
import {
  ActiveLeg,
  ChainContract,
  ChartPricingMode,
  DataSourceTag,
  ForwardCurveData,
  RobustPolicy,
  ScenarioResult,
  TruthAuditResult,
  defaultRvIvRatio,
  defaultSpotVolBeta,
} from '../math/black76';

export type RankMode = 'balanced' | 'buffer' | 'expectancy';

export interface MilpSolverRunStatus {
  window: string;
  sigma: number;
  objective: string;
  status: string;
  mip_gap: number | null;
  solve_ms: number;
  accepted?: boolean;
}

export interface SearchCoverageStats {
  expirations_loaded: number;
  windows?: { window: string; pool: number; eval_days: number }[];
  candidates_generated: number;
  candidates_evaluated: number;
  rejected_by_reason: Record<string, number>;
  milp_status: MilpSolverRunStatus[];
  milp_summary: {
    runs: number;
    optimal: number;
    time_limit: number;
    infeasible: number;
    accepted?: number;
    max_mip_gap: number | null;
    hit_time_limit: boolean;
    budget_exhausted?: boolean;
  };
  band_feasibility?: Record<string, { solves: number; feasible: number }>;
  eligibility_counts: {
    qualified: number;
    warn: number;
    rejected: number;
    pareto: number;
  };
}

export interface ExitPlan {
  mode: 'auto_peak_tent' | 'fixed_hold';
  optimal_hold_days: number;
  front_dte: number;
  profit_target_25_usd: number;
  profit_target_25_roc_pct: number;
  est_days_to_25pct: number | null;
  peak_tent_pnl_atm: number;
  peak_tent_sigma_sym: number;
  breakeven_exit_lower: number | null;
  breakeven_exit_upper: number | null;
  lower_be: number | null;
  upper_be: number | null;
}

export interface DiscoveredCandidate {
  id: string;
  name: string;
  family: string;
  num_exps: number;
  expirations: string[];
  legs: {
    symbol: string;
    expiration: string;
    dte: number;
    strike: number;
    right: 'C' | 'P';
    qty: number;
    bid: number;
    ask: number;
    mid: number;
    entry_price: number;
    iv: number;
    delta: number;
    gamma: number;
    theta: number;
    vega: number;
    weighted_vega: number;
    oi: number;
    volume: number;
    forward: number;
    quote_ts?: string | null;
    underlying_ts?: string | null;
    quote_age_sec?: number | null;
    data_source?: DataSourceTag;
    one_sided?: boolean;
    quote_flags?: string[];
  }[];
  capital: number;
  estimated_broker_bpr?: number;
  modelled_worst_loss?: number;
  stress_loss_12pct_crush?: number;
  data_source?: DataSourceTag;
  net_debit: number;
  pop: number;
  modelled_pop?: number;
  ev: number;
  physical_ev?: number;
  fair_ev_rn?: number;
  expected_shortfall_5pct?: number;
  roc_ev: number;
  max_profit: number;
  worst_grid: number;
  pnl_atm: number;
  pnl_dn1: number;
  pnl_up1: number;
  lower_be: number | null;
  upper_be: number | null;
  lower_search_bound?: number | null;
  upper_search_bound?: number | null;
  lower_censored?: boolean;
  upper_censored?: boolean;
  buffer_pct: number;
  downside_buffer_pct?: number;
  upside_buffer_pct?: number;
  symmetric_atm_buffer_pct?: number;
  robust_atm_buffer_pct?: number;
  sd_move_pct?: number;
  green_sigma_down?: number;
  green_sigma_up?: number;
  green_sigma_sym?: number;
  beta0_green_sigma_sym?: number;
  rolling_green?: { hold_frac: number; days: number; sd_pct: number; green_sigma_sym: number }[];
  lower_trigger: number | null;
  upper_trigger: number | null;
  iv_shock_span: number;
  net_delta: number;
  net_gamma: number;
  net_theta: number;
  net_vega: number;
  net_volga?: number;
  net_vanna?: number;
  net_wvega: number;
  score: number;
  eval_days: number;
  auto_hold?: boolean;
  exit_plan?: ExitPlan;
  eligibility?: 'QUALIFIED' | 'WARN' | 'REJECTED';
  rejection_reasons?: string[];
  pareto_optimal?: boolean;
  iv_deterioration?: number;
  convexity_score?: number;
  scenarios?: ScenarioResult[];
  scenarios_passing_atm?: number;
  audit: TruthAuditResult;
}

export interface TermSummaryItem {
  exp: string;
  dte: number;
  atm_iv: number;
  forward: number;
  div_amount: number;
  cum_div: number;
}

export interface PaperLegRecord {
  id: number;
  position_id: number;
  option_symbol: string;
  expiration: string;
  strike: number;
  right: 'C' | 'P';
  qty: number;
  entry_price: number;
  current_price: number;
  entry_iv: number;
  current_iv: number;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  dte: number;
  status: 'OPEN' | 'CLOSED';
  closed_price: number | null;
}

export interface PaperSnapshotRecord {
  id: number;
  position_id: number;
  timestamp: string;
  spot: number;
  mark_pnl: number;
  net_delta: number;
  net_gamma: number;
  net_theta: number;
  net_vega: number;
  net_wvega: number;
}

export interface PaperPositionRecord {
  id: number;
  name: string;
  symbol: string;
  family: string;
  status: 'OPEN' | 'CLOSED';
  opened_at: string;
  closed_at: string | null;
  entry_spot: number;
  current_spot: number;
  entry_debit: number;
  capital_bpr: number;
  realized_pnl: number;
  unrealized_pnl: number;
  total_pnl: number;
  lower_trigger: number | null;
  upper_trigger: number | null;
  notes: string;
  tags: string;
  audit: TruthAuditResult;
  legs: PaperLegRecord[];
  snapshots: PaperSnapshotRecord[];
  net_delta: number;
  net_gamma: number;
  net_theta: number;
  net_vega: number;
  net_wvega: number;
}

export interface PaperPortfolioSummary {
  open_count: number;
  closed_count: number;
  total_capital_deployed: number;
  total_unrealized_pnl: number;
  total_realized_pnl: number;
  win_rate_pct: number;
  portfolio_net_delta: number;
  portfolio_net_gamma: number;
  portfolio_net_theta: number;
  portfolio_net_vega: number;
  portfolio_net_wvega: number;
}

export type ChartSubMode =
  | 'pnl_dollar'
  | 'pnl_roc'
  | 'delta'
  | 'gamma'
  | 'theta'
  | 'vega'
  | 'wvega'
  | 'heatmap';

export interface PendingContractSubstitution {
  uid: string;
  requested: { expiration: string; strike: number; right: 'C' | 'P' };
  candidate: ChainContract;
  distance: number;
  isTie: boolean;
  isStale: boolean;
}

export type ContractMatchResolution =
  | { kind: 'exact'; contract: ChainContract }
  | { kind: 'substitute'; contract: ChainContract; distance: number; isTie: boolean; isStale: boolean }
  | { kind: 'missing'; reason: string };

export function resolveLegContractChange(
  chain: ChainContract[],
  expiration: string,
  strike: number,
  right: 'C' | 'P'
): ContractMatchResolution {
  const pool = chain.filter((c) => c.expiration === expiration && c.right === right);
  if (pool.length === 0) {
    return {
      kind: 'missing',
      reason: `No ${right === 'C' ? 'CALL' : 'PUT'} contracts are loaded for ${expiration}.`,
    };
  }
  const exact = pool.find((c) => Math.abs(c.strike - strike) < 1e-4);
  if (exact) {
    return { kind: 'exact', contract: exact };
  }
  const sorted = [...pool].sort((a, b) => {
    const da = Math.abs(a.strike - strike);
    const db = Math.abs(b.strike - strike);
    if (Math.abs(da - db) > 1e-6) return da - db;
    return a.strike - b.strike;
  });
  const best = sorted[0];
  const distance = Math.abs(best.strike - strike);
  const isTie = sorted.length > 1 && Math.abs(Math.abs(sorted[1].strike - strike) - distance) <= 1e-4;
  const isStale = Boolean(
    best.one_sided ||
      (best.quote_flags && best.quote_flags.some((f) => f === 'stale' || f === 'synthetic_placeholder'))
  );
  return { kind: 'substitute', contract: best, distance, isTie, isStale };
}

export interface AppState {
  // Navigation & layout
  activeTab: 'lab' | 'paper';
  sidebarCollapsed: boolean;
  paperDrawerOpen: boolean;

  // Scanner parameters
  symbol: string;
  source: 'synthetic' | 'tastytrade';
  termRegime: 'normal' | 'backwardation' | 'flat';
  syntheticSpot: number;
  dividendAmount: string; // empty string = auto realistic
  clientSecret: string; // session-only memory, never persisted
  refreshToken: string; // session-only memory, never persisted
  hasEnvCredentials: boolean;
  minDte: number;
  maxDte: number;
  holdDays: number;
  maxCapital: number;
  minBandSigma: number;
  rankMode: RankMode;

  // Loaded market surface
  isScanning: boolean;
  scanError: string | null;
  fallbackWarning: string | null;
  sourceUsed: string;
  dataSource: DataSourceTag;
  liveOnly: boolean;
  quoteHygiene: Record<string, number> | null;
  spot: number;
  timeAnchor: string | null;
  contractsLoaded: number;
  expirations: TermSummaryItem[];
  forwardCurve: ForwardCurveData | null;
  chain: ChainContract[];
  candidates: DiscoveredCandidate[];
  searchCoverage: SearchCoverageStats | null;
  selectedCandidateId: string | null;

  // Active Payoff Lab Structure & 60 FPS Interactive Controls
  activeName: string;
  activeFamily: string;
  activeLegs: ActiveLeg[];
  minutesForward: number; // 1-minute resolution from 0 to frontDte * 1440
  isPlayingTimeLapse: boolean;
  tradingHoursOnly: boolean;
  globalIvOffsetPct: number; // -15 to +15
  spotVolBeta: number; // -2.5 to +0.5
  betaUserOverridden: boolean;
  termTiltPct: number; // -10 to +10
  useRealisticSlippage: boolean;
  rvIvRatio: number; // 0.50 to 1.50 physical vol ratio (0.80 index / 0.90 single stock default)
  rvIvUserOverridden: boolean;
  robustPolicy: RobustPolicy; // 'iv_robust' | 'long_vol_convexity'

  // Chart visibility & mode
  chartMode: ChartSubMode;
  pricingMode: ChartPricingMode;
  applyBetaAtExpiry: boolean;
  showT0Curve: boolean;
  showExpiryCurve: boolean;
  showConstIvGhost: boolean;
  zoomMinPrice: number | null;
  zoomMaxPrice: number | null;

  // Paper trading state
  paperSummary: PaperPortfolioSummary;
  paperPositions: PaperPositionRecord[];
  isPaperLoading: boolean;

  // Explicit contract substitution confirmation (never silently swap strikes)
  pendingContractSubstitution: PendingContractSubstitution | null;
  contractNotice: string | null;

  // Actions
  setField: <K extends keyof AppState>(key: K, val: AppState[K]) => void;
  runScan: () => Promise<void>;
  selectCandidate: (id: string) => void;
  cloneActiveToCustom: () => void;
  updateLeg: (uid: string, patch: Partial<ActiveLeg>) => void;
  changeLegContract: (
    uid: string,
    expiration: string,
    strike: number,
    right: 'C' | 'P',
    allowSubstitute?: boolean
  ) => void;
  confirmPendingContractSubstitution: () => void;
  dismissPendingContractSubstitution: () => void;
  addCustomLeg: () => void;
  removeLeg: (uid: string) => void;
  resetAllLegIvs: () => void;
  refreshActiveMarks: () => Promise<void>;
  fetchPaperPortfolio: () => Promise<void>;
  loadPaperPositionIntoLab: (pos: PaperPositionRecord) => void;
}

let legCounter = 1;
let scanRequestSeq = 0;
let activeScanAbort: AbortController | null = null;

function makeUid(): string {
  legCounter += 1;
  return `leg_${Date.now()}_${legCounter}`;
}

export const useAppStore = create<AppState>((set, get) => ({
  activeTab: 'lab',
  sidebarCollapsed: false,
  paperDrawerOpen: false,

  symbol: 'SPY',
  source: 'synthetic',
  termRegime: 'normal',
  syntheticSpot: 704,
  dividendAmount: '',
  clientSecret: '',
  refreshToken: '',
  hasEnvCredentials: false,
  minDte: 3,
  maxDte: 45,
  holdDays: 0, // 0 = Auto Peak-Tent horizon
  maxCapital: 0,
  minBandSigma: 1.0,
  rankMode: 'balanced',

  isScanning: false,
  scanError: null,
  fallbackWarning: null,
  sourceUsed: 'synthetic',
  dataSource: 'SYNTHETIC',
  liveOnly: false,
  quoteHygiene: null,
  spot: 704,
  timeAnchor: null,
  contractsLoaded: 0,
  expirations: [],
  forwardCurve: null,
  chain: [],
  candidates: [],
  searchCoverage: null,
  selectedCandidateId: null,

  activeName: 'No Structure Loaded',
  activeFamily: 'custom',
  activeLegs: [],
  minutesForward: 3 * 1440,
  isPlayingTimeLapse: false,
  tradingHoursOnly: false,
  globalIvOffsetPct: 0.0,
  spotVolBeta: -1.0,
  betaUserOverridden: false,
  termTiltPct: 0.0,
  useRealisticSlippage: true,
  rvIvRatio: 0.8,
  rvIvUserOverridden: false,
  robustPolicy: 'iv_robust',

  chartMode: 'pnl_dollar',
  pricingMode: 'realistic',
  applyBetaAtExpiry: true,
  showT0Curve: false,
  showExpiryCurve: false,
  showConstIvGhost: false,
  zoomMinPrice: null,
  zoomMaxPrice: null,

  paperSummary: {
    open_count: 0,
    closed_count: 0,
    total_capital_deployed: 0,
    total_unrealized_pnl: 0,
    total_realized_pnl: 0,
    win_rate_pct: 0,
    portfolio_net_delta: 0,
    portfolio_net_gamma: 0,
    portfolio_net_theta: 0,
    portfolio_net_vega: 0,
    portfolio_net_wvega: 0,
  },
  paperPositions: [],
  isPaperLoading: false,
  pendingContractSubstitution: null,
  contractNotice: null,

  setField: (key, val) => set({ [key]: val } as Partial<AppState>),

  runScan: async () => {
    const s = get();
    scanRequestSeq += 1;
    const reqId = scanRequestSeq;
    if (activeScanAbort) {
      activeScanAbort.abort();
    }
    const controller = new AbortController();
    activeScanAbort = controller;

    set({ isScanning: true, scanError: null, isPlayingTimeLapse: false });
    try {
      const cleanSym = s.symbol.trim().toUpperCase() || 'SPY';
      const divNum = Number(s.dividendAmount);
      const divParsed =
        s.dividendAmount.trim() !== '' && Number.isFinite(divNum) && divNum >= 0
          ? divNum
          : null;
      const safeMinDte = Number.isFinite(s.minDte) ? Math.max(0, s.minDte) : 3;
      const safeMaxDte = Number.isFinite(s.maxDte) ? Math.max(safeMinDte, s.maxDte) : Math.max(safeMinDte, 45);
      const safeHoldDays = Number.isFinite(s.holdDays) ? Math.max(0, s.holdDays) : 0;
      const safeMaxCap = Number.isFinite(s.maxCapital) ? Math.max(0, s.maxCapital) : 0;
      const safeSynthSpot =
        s.source === 'synthetic' && Number.isFinite(s.syntheticSpot) ? Math.max(0, s.syntheticSpot) : 0;
      const effRvIv = s.rvIvUserOverridden
        ? Math.min(5.0, Math.max(0.05, Number.isFinite(s.rvIvRatio) ? s.rvIvRatio : defaultRvIvRatio(cleanSym)))
        : defaultRvIvRatio(cleanSym);

      const resp = await fetch('/api/scan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          symbol: cleanSym,
          source: s.source,
          term_regime: s.termRegime,
          synthetic_spot: safeSynthSpot,
          dividend_amount: divParsed,
          client_secret: s.clientSecret,
          refresh_token: s.refreshToken,
          min_dte: safeMinDte,
          max_dte: safeMaxDte,
          hold_days: safeHoldDays,
          max_capital: safeMaxCap,
          min_band_sigma: Number.isFinite(s.minBandSigma) ? Math.max(0, s.minBandSigma) : 1.0,
          spot_vol_beta: s.betaUserOverridden ? s.spotVolBeta : null,
          rank_mode: s.rankMode,
          allow_fallback: !s.liveOnly,
          live_only: s.liveOnly,
          rv_iv_ratio: effRvIv,
          robust_policy: s.robustPolicy,
        }),
      });
      const data = await resp.json();
      // Ignore stale overlapping scan responses
      if (reqId !== scanRequestSeq) return;
      if (!resp.ok) {
        let msg = 'Surface scan failed';
        if (typeof data.detail === 'string') {
          msg = data.detail;
        } else if (Array.isArray(data.detail) && data.detail.length > 0) {
          msg = data.detail
            .map((e: { loc?: (string | number)[]; msg?: string }) => {
              const field = Array.isArray(e.loc) ? e.loc.filter((x) => x !== 'body').join('.') : '';
              return field ? `${field}: ${e.msg ?? 'invalid'}` : (e.msg ?? 'invalid');
            })
            .join('; ');
        }
        throw new Error(msg);
      }

      const nextCandidates: DiscoveredCandidate[] = data.candidates || [];
      set({
        symbol: data.symbol,
        spot: data.spot,
        timeAnchor: data.time_anchor || null,
        spotVolBeta:
          s.betaUserOverridden
            ? s.spotVolBeta
            : (data.spot_vol_beta ?? defaultSpotVolBeta(data.symbol)),
        rvIvRatio:
          s.rvIvUserOverridden
            ? s.rvIvRatio
            : (data.rv_iv_ratio ?? defaultRvIvRatio(data.symbol)),
        sourceUsed: data.source_used,
        dataSource: data.data_source || (data.source_used === 'tastytrade' ? 'LIVE' : 'SYNTHETIC'),
        quoteHygiene: data.quote_hygiene || null,
        fallbackWarning: data.fallback_warning || null,
        contractsLoaded: data.contracts_loaded,
        expirations: data.expirations || [],
        forwardCurve: data.forward_curve || null,
        chain: data.chain || [],
        candidates: nextCandidates,
        searchCoverage: data.search_coverage || null,
        zoomMinPrice: null,
        zoomMaxPrice: null,
        ...(nextCandidates.length === 0
          ? {
              selectedCandidateId: null,
              activeName: `No Matching Structures (${data.symbol})`,
              activeFamily: 'custom',
              activeLegs: [],
              minutesForward: 0,
            }
          : {}),
      });

      if (nextCandidates.length > 0) {
        get().selectCandidate(nextCandidates[0].id);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (reqId !== scanRequestSeq) return;
      set({ scanError: err instanceof Error ? err.message : String(err) });
    } finally {
      if (reqId === scanRequestSeq) {
        set({ isScanning: false });
      }
    }
  },

  selectCandidate: (id: string) => {
    const s = get();
    const cand = s.candidates.find((c) => c.id === id);
    if (!cand) return;

    const mappedLegs: ActiveLeg[] = cand.legs.map((l) => ({
      uid: makeUid(),
      enabled: true,
      symbol: l.symbol,
      expiration: l.expiration,
      dte: l.dte,
      strike: l.strike,
      right: l.right,
      qty: l.qty,
      bid: l.bid,
      ask: l.ask,
      mid: l.mid,
      entryPrice: l.entry_price ?? l.mid,
      baseIvPct: Number(l.iv.toFixed(4)),
      currentIvPct: Number(l.iv.toFixed(4)),
      ivLocked: false,
      oi: l.oi ?? 500,
      volume: l.volume ?? 150,
      quote_ts: l.quote_ts ?? null,
      underlying_ts: l.underlying_ts ?? null,
      quote_age_sec: l.quote_age_sec ?? null,
      data_source: l.data_source,
      one_sided: l.one_sided ?? false,
      quote_flags: l.quote_flags ?? [],
    }));

    const frontDte = Math.min(...mappedLegs.map((l) => l.dte));
    const defaultMin = Math.round(Math.min(cand.eval_days, frontDte) * 1440);

    set({
      selectedCandidateId: id,
      activeName: cand.name,
      activeFamily: cand.family,
      activeLegs: mappedLegs,
      minutesForward: defaultMin,
      globalIvOffsetPct: 0.0,
      termTiltPct: 0.0,
      isPlayingTimeLapse: false,
      zoomMinPrice: null,
      zoomMaxPrice: null,
    });
  },

  cloneActiveToCustom: () => {
    const s = get();
    set({
      selectedCandidateId: null,
      activeFamily: 'custom',
      activeName: s.activeName.endsWith(' (Custom)') ? s.activeName : `${s.activeName} (Custom)`,
    });
  },

  updateLeg: (uid, patch) => {
    set((state) => ({
      activeLegs: state.activeLegs.map((l) => (l.uid === uid ? { ...l, ...patch } : l)),
    }));
  },

  changeLegContract: (uid, expiration, strike, right, allowSubstitute = false) => {
    const s = get();
    const current = s.activeLegs.find((l) => l.uid === uid);
    if (!current) return;

    const resolution = resolveLegContractChange(s.chain, expiration, strike, right);
    if (resolution.kind === 'missing') {
      set({
        pendingContractSubstitution: null,
        contractNotice: `${resolution.reason} Leg ${current.symbol} was left unchanged.`,
      });
      return;
    }

    if (resolution.kind === 'substitute' && !allowSubstitute) {
      // Never silently substitute a missing strike or overwrite price/IV without user confirmation
      set({
        pendingContractSubstitution: {
          uid,
          requested: { expiration, strike, right },
          candidate: resolution.contract,
          distance: resolution.distance,
          isTie: resolution.isTie,
          isStale: resolution.isStale,
        },
        contractNotice: null,
      });
      return;
    }

    const match = resolution.contract;
    const halfSp = Math.max(0, (match.ask - match.bid) * 0.5);
    const fill = Number(
      (match.mid + (current.qty > 0 ? 0.3 * halfSp : -0.3 * halfSp)).toFixed(4)
    );
    const ivPct = Number(((match.iv > 2.5 ? match.iv : match.iv * 100)).toFixed(4));

    set((state) => {
      const nextLegs = state.activeLegs.map((l) =>
        l.uid === uid
          ? {
              ...l,
              symbol: match.symbol,
              expiration: match.expiration,
              dte: match.dte,
              strike: match.strike,
              right: match.right,
              bid: match.bid,
              ask: match.ask,
              mid: match.mid,
              entryPrice: fill,
              baseIvPct: ivPct,
              currentIvPct: ivPct,
              oi: match.oi,
              volume: match.volume,
              quote_ts: match.quote_ts ?? null,
              underlying_ts: match.underlying_ts ?? null,
              quote_age_sec: match.quote_age_sec ?? null,
              data_source: match.data_source,
              one_sided: match.one_sided ?? false,
              quote_flags: match.quote_flags ?? [],
            }
          : l
      );
      const frontDte = Math.min(...nextLegs.map((nl) => nl.dte));
      return {
        activeLegs: nextLegs,
        pendingContractSubstitution: null,
        contractNotice: null,
        minutesForward: Math.min(state.minutesForward, Math.round(frontDte * 1440)),
      };
    });
  },

  confirmPendingContractSubstitution: () => {
    const pending = get().pendingContractSubstitution;
    if (!pending) return;
    get().changeLegContract(
      pending.uid,
      pending.candidate.expiration,
      pending.candidate.strike,
      pending.candidate.right,
      true
    );
  },

  dismissPendingContractSubstitution: () => {
    set({ pendingContractSubstitution: null, contractNotice: null });
  },

  addCustomLeg: () => {
    const s = get();
    if (s.chain.length === 0) return;
    const defaultExp = s.expirations[Math.min(1, s.expirations.length - 1)]?.exp ?? s.chain[0].expiration;
    const pool = s.chain.filter((c) => c.expiration === defaultExp && c.right === 'C');
    const pick =
      pool.length > 0
        ? pool.reduce((best, c) => (Math.abs(c.strike - s.spot) < Math.abs(best.strike - s.spot) ? c : best))
        : s.chain[0];

    const ivPct = Number(((pick.iv > 2.5 ? pick.iv : pick.iv * 100)).toFixed(4));
    const halfSp = Math.max(0, (pick.ask - pick.bid) * 0.5);

    const newLeg: ActiveLeg = {
      uid: makeUid(),
      enabled: true,
      symbol: pick.symbol,
      expiration: pick.expiration,
      dte: pick.dte,
      strike: pick.strike,
      right: pick.right,
      qty: 1,
      bid: pick.bid,
      ask: pick.ask,
      mid: pick.mid,
      entryPrice: Number((pick.mid + 0.3 * halfSp).toFixed(4)),
      baseIvPct: ivPct,
      currentIvPct: ivPct,
      ivLocked: false,
      oi: pick.oi,
      volume: pick.volume,
      quote_ts: pick.quote_ts ?? null,
      underlying_ts: pick.underlying_ts ?? null,
      quote_age_sec: pick.quote_age_sec ?? null,
      data_source: pick.data_source,
      one_sided: pick.one_sided ?? false,
      quote_flags: pick.quote_flags ?? [],
    };

    set((state) => ({
      selectedCandidateId: null,
      activeFamily: 'custom',
      activeName: state.activeLegs.length === 0 ? `${state.symbol} Custom Structure` : state.activeName,
      activeLegs: [...state.activeLegs, newLeg],
    }));
  },

  removeLeg: (uid) => {
    set((state) => ({
      activeLegs: state.activeLegs.filter((l) => l.uid !== uid),
    }));
  },

  resetAllLegIvs: () => {
    set((state) => ({
      globalIvOffsetPct: 0.0,
      termTiltPct: 0.0,
      activeLegs: state.activeLegs.map((l) => ({
        ...l,
        currentIvPct: l.baseIvPct,
        ivLocked: false,
      })),
    }));
  },

  refreshActiveMarks: async () => {
    const s = get();
    if (s.activeLegs.length === 0) return;
    const reqSymbol = s.symbol;
    try {
      const resp = await fetch('/api/marks/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbol: reqSymbol,
          spot: s.spot,
          prefer_live: s.source === 'tastytrade',
          live_only: s.liveOnly,
          client_secret: s.clientSecret,
          refresh_token: s.refreshToken,
          legs: s.activeLegs.map((l) => ({
            option_symbol: l.symbol,
            expiration: l.expiration,
            strike: l.strike,
            right: l.right,
            current_iv: l.currentIvPct / 100.0,
          })),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        set({
          scanError:
            typeof data.detail === 'string' ? data.detail : 'Failed to refresh leg marks',
        });
        return;
      }
      // Drop stale response if user switched symbols mid-flight
      if (get().symbol !== reqSymbol) return;
      const nextDs: DataSourceTag = data.data_source || 'SYNTHETIC';
      set((state) => {
        const nextLegs = state.activeLegs.map((l) => {
          const m = data.marks?.[l.symbol];
          if (!m) return l;
          const ivPct = Number(((m.iv > 2.5 ? m.iv : m.iv * 100)).toFixed(4));
          const nextDte =
            typeof m.dte === 'number' && Number.isFinite(m.dte) ? Math.max(0.0, m.dte) : l.dte;
          return {
            ...l,
            dte: nextDte,
            bid: m.bid ?? l.bid,
            ask: m.ask ?? l.ask,
            mid: m.mid ?? l.mid,
            baseIvPct: ivPct,
            currentIvPct: l.ivLocked ? l.currentIvPct : ivPct,
            data_source: m.data_source ?? l.data_source,
            quote_ts: m.quote_ts ?? l.quote_ts,
            underlying_ts: m.underlying_ts ?? l.underlying_ts,
            quote_age_sec: m.quote_age_sec ?? l.quote_age_sec,
            one_sided: m.one_sided ?? l.one_sided,
            quote_flags: m.quote_flags ?? l.quote_flags,
          };
        });
        const enabled = nextLegs.filter((l) => l.enabled && l.qty !== 0);
        const nextFrontDte =
          enabled.length > 0 ? Math.max(1 / 1440, Math.min(...enabled.map((l) => l.dte))) : 7.0;
        return {
          scanError: null,
          spot: data.spot ?? state.spot,
          timeAnchor: data.time_anchor ?? state.timeAnchor,
          forwardCurve: data.forward_curve ?? state.forwardCurve,
          dataSource: nextDs,
          fallbackWarning:
            nextDs === 'MIXED'
              ? 'Mixed quote provenance: some active legs updated from LIVE DXLink and missing legs filled SYNTHETICally.'
              : nextDs === 'LIVE'
                ? null
                : state.fallbackWarning,
          activeLegs: nextLegs,
          minutesForward: Math.min(state.minutesForward, Math.round(nextFrontDte * 1440)),
        };
      });
    } catch (err) {
      set({
        scanError:
          err instanceof Error
            ? `Failed to refresh marks: ${err.message}`
            : 'Failed to refresh marks (network error).',
      });
    }
  },

  fetchPaperPortfolio: async () => {
    set({ isPaperLoading: true });
    try {
      const resp = await fetch('/api/paper/positions');
      if (!resp.ok) return;
      const data = await resp.json();
      set({
        paperSummary: data.summary,
        paperPositions: data.positions,
      });
    } finally {
      set({ isPaperLoading: false });
    }
  },

  loadPaperPositionIntoLab: (pos) => {
    const prev = get();
    const openLegs = pos.legs.filter((l) => l.status === 'OPEN');
    const sourceLegs = openLegs.length > 0 ? openLegs : pos.legs;
    const sameSymbol = prev.symbol.toUpperCase() === pos.symbol.toUpperCase();

    const mapped: ActiveLeg[] = sourceLegs.map((l) => {
      const ivPct = Number(((l.current_iv > 2.5 ? l.current_iv : l.current_iv * 100)).toFixed(4));
      return {
        uid: makeUid(),
        enabled: true,
        symbol: l.option_symbol,
        expiration: l.expiration,
        dte: Math.max(l.dte, 0.0),
        strike: l.strike,
        right: l.right,
        qty: l.qty,
        bid: Number(Math.max(0.0, l.current_price * 0.98).toFixed(2)),
        ask: Number(Math.max(0.01, l.current_price * 1.02).toFixed(2)),
        mid: l.current_price,
        entryPrice: l.entry_price,
        baseIvPct: ivPct,
        currentIvPct: ivPct,
        ivLocked: false,
        oi: 0,
        volume: 0,
        data_source: 'SYNTHETIC',
        quote_flags: ['synthetic_placeholder'],
      };
    });

    // Clear incompatible prior-symbol market context so another symbol's curve/dividends/chain never leak
    set({
      activeTab: 'lab',
      selectedCandidateId: null,
      symbol: pos.symbol.toUpperCase(),
      spot: pos.current_spot,
      spotVolBeta: defaultSpotVolBeta(pos.symbol),
      betaUserOverridden: false,
      activeName: `${pos.name} (Paper #${pos.id})`,
      activeFamily: pos.family,
      activeLegs: mapped,
      minutesForward: 0,
      globalIvOffsetPct: 0,
      termTiltPct: 0,
      zoomMinPrice: null,
      zoomMaxPrice: null,
      dataSource: 'SYNTHETIC',
      fallbackWarning:
        'Loaded saved paper position with placeholder ±2% bid/ask; refreshing matching forward curve & marks…',
      ...(sameSymbol
        ? {}
        : {
            forwardCurve: null,
            chain: [],
            expirations: [],
            candidates: [],
            searchCoverage: null,
            quoteHygiene: null,
            contractsLoaded: 0,
            timeAnchor: null,
          }),
    });

    // Automatically refresh matching symbol's forward curve, DTE, and quotes
    void get().refreshActiveMarks();
  },
}));
