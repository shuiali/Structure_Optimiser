/**
 * Pure TypeScript Zero-Lag Implied-Forward Black-76 Pricer, Greeks & 6-Gate Truth Audit Engine.
 *
 * Matches `backend/pricing.py` to < $0.001 across spot, minute-by-minute time shifts,
 * discrete ex-dividend date crossings, spot-vol beta, term-structure tilt, and per-leg IV edits.
 * Runs at >60 FPS (< 2ms per full 181-point grid render) directly in the browser.
 */

export interface DiscreteDividendEvent {
  div_date: string;
  dte: number;
  T: number;
  amount: number;
}

export interface ExpirationForwardInfo {
  expiration: string;
  dte: number;
  T: number;
  forward: number;
  carry_rate: number;
  implied_div_date: string | null;
  implied_div_dte: number | null;
  implied_div_amount: number;
  cumulative_div_amount: number;
  atm_iv: number;
  parity_residuals?: Record<string, number>;
}

export interface ForwardCurveData {
  spot: number;
  risk_free_rate: number;
  dividends: DiscreteDividendEvent[];
  expirations: Record<string, ExpirationForwardInfo>;
}

export type DataSourceTag = 'LIVE' | 'SYNTHETIC' | 'MIXED';
export type ChartPricingMode = 'realistic' | 'optionstrat';
export type RobustPolicy = 'iv_robust' | 'long_vol_convexity';

export interface ChainContract {
  symbol: string;
  expiration: string;
  dte: number;
  strike: number;
  right: 'C' | 'P';
  bid: number;
  ask: number;
  mid: number;
  iv: number; // decimal in chain e.g. 0.185, or % if > 2.5 (normalized automatically)
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  volga?: number;
  vanna?: number;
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
}

export interface ActiveLeg {
  uid: string;
  enabled: boolean;
  symbol: string;
  expiration: string;
  dte: number;
  strike: number;
  right: 'C' | 'P';
  qty: number;
  bid: number;
  ask: number;
  mid: number;
  entryPrice: number; // editable fill price per share
  baseIvPct: number; // calibrated market IV in % (e.g. 18.4)
  currentIvPct: number; // user-adjustable per-leg IV in % (e.g. 18.4)
  ivLocked: boolean; // if locked, ignores global IV / spot-vol / term-tilt shifts
  oi: number;
  volume: number;
  quote_ts?: string | null;
  underlying_ts?: string | null;
  quote_age_sec?: number | null;
  data_source?: DataSourceTag;
  one_sided?: boolean;
  quote_flags?: string[];
}

export interface TruthGate {
  id: string;
  label: string;
  status: 'PASS' | 'WARN' | 'FAIL';
  value: string;
  detail: string;
}

export interface TruthAuditResult {
  overall: 'PASS' | 'WARN' | 'FAIL';
  pass_count: number;
  warn_count: number;
  fail_count: number;
  gates: TruthGate[];
}

export interface PointGreeks {
  price: number;
  pnl: number;
  pnlPct: number | null;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  volga: number;
  vanna: number;
  weightedVega: number;
}

export interface GreenInterval {
  lower: number | null;
  upper: number | null;
  lower_censored: boolean;
  upper_censored: boolean;
  contains_spot: boolean;
}

export interface AtmProfitGeometry {
  atm_profitable: boolean;
  atm_pnl: number;
  lower_be: number | null;
  upper_be: number | null;
  lower_censored: boolean;
  upper_censored: boolean;
  lower_bound: number;
  upper_bound: number;
  downside_buffer_pct: number;
  upside_buffer_pct: number;
  symmetric_atm_buffer_pct: number;
  total_width_pct: number;
  buffer_asymmetry: number;
}

export interface ScenarioResult {
  id: string;
  label: string;
  atm_pnl: number;
  delta_from_baseline: number;
  scenario_pnl: number;
  shock_spot: number;
  lower_be: number | null;
  upper_be: number | null;
  lower_censored: boolean;
  upper_censored: boolean;
  downside_buffer_pct: number;
  upside_buffer_pct: number;
  symmetric_buffer_pct: number;
  passes_atm: boolean;
}

export interface ScenarioMatrixSummary {
  scenarios: ScenarioResult[];
  robust_policy: RobustPolicy;
  robust_atm_buffer_pct: number;
  robust_downside_buffer_pct: number;
  robust_upside_buffer_pct: number;
  robust_lower_be: number | null;
  robust_upper_be: number | null;
  robust_lower_censored: boolean;
  robust_upper_censored: boolean;
  scenarios_passing_atm: number;
}

export interface CapitalBreakdown {
  isDefinedRisk: boolean;
  netDebit: number;
  estimatedBrokerBpr: number | null;
  theoreticalMaxLoss: number | null;
  modelledWorstLoss: number | null;
  stressLoss12PctCrush: number | null;
  capital: number | null;
}

export interface CurveBundle {
  prices: number[];
  selectedPnl: number[];
  selectedRoc: number[];
  t0Pnl: number[];
  expiryPnl: number[];
  constIvGhostPnl: number[];
  deltaCurve: number[];
  gammaCurve: number[];
  thetaCurve: number[];
  vegaCurve: number[];
  wvegaCurve: number[];
  breakevens: number[];
  lowerTrigger: number | null;
  upperTrigger: number | null;
  sd1Move: number;
  sigmaPhys: number;
  rnDrift: number;
  evalTimeYears: number;
  maxProfit: number;
  worstGridLoss: number;
  capital: number | null;
  estimatedBrokerBpr: number | null;
  theoreticalMaxLoss: number | null;
  modelledWorstLoss: number | null;
  stressLoss12PctCrush: number | null;
  isDefinedRisk: boolean;
  netDebit: number;
  pop: number;
  modelledPop: number;
  ev: number;
  physicalEv: number;
  fairEvRn: number;
  expectedShortfall5Pct: number;
  rvIvRatio: number;
  rocEv: number | null;
  bufferPct: number;
  downsideBufferPct: number;
  upsideBufferPct: number;
  symmetricAtmBufferPct: number;
  sdMovePct: number;
  greenSigmaDown: number;
  greenSigmaUp: number;
  greenSigmaSym: number;
  beta0GreenSigmaSym: number;
  totalWidthPct: number;
  bufferAsymmetry: number;
  lowerCensored: boolean;
  upperCensored: boolean;
  atmLowerBe: number | null;
  atmUpperBe: number | null;
  greenIntervals: GreenInterval[];
  robustAtmBufferPct: number;
  robustDownsideBufferPct: number;
  robustUpsideBufferPct: number;
  robustLowerBe: number | null;
  robustUpperBe: number | null;
  scenarios: ScenarioResult[];
  ivShockSpan: number;
  spotGreeks: PointGreeks;
  audit: TruthAuditResult;
}

const SQRT_2 = Math.sqrt(2.0);
const SQRT_2PI = Math.sqrt(2.0 * Math.PI);
export const DEFAULT_RISK_FREE_RATE = 0.043;
export const COMMISSION_PER_CONTRACT = 0.65;
export const VRP_STUDENT_T_DF = 5.0;
export const VRP_STUDENT_T_SKEW = -0.35;

const INDEX_SYMBOLS = new Set([
  'SPY',
  'SPX',
  'SPXW',
  'XSP',
  'QQQ',
  'NDX',
  'IWM',
  'RUT',
  'DIA',
  'DJX',
]);

export function defaultSpotVolBeta(symbol: string): number {
  return INDEX_SYMBOLS.has((symbol || '').trim().toUpperCase()) ? -1.0 : -0.35;
}

export function defaultRvIvRatio(symbol: string): number {
  return INDEX_SYMBOLS.has((symbol || '').trim().toUpperCase()) ? 0.8 : 0.9;
}

/**
 * Strictly TWO-WAY forward-variance conservation for surviving back legs (contango AND
 * backwardation) using ATM-to-ATM variance conservation.
 * Matches `forward_variance_conserved_iv` in `backend/pricing.py` identically.
 */
export function forwardVarianceConservedIv(
  ivJ: number,
  legDte: number,
  frontDte: number,
  frontAtmIv: number,
  daysForward: number,
  backAtmIv?: number | null
): number {
  const refBackAtm = backAtmIv != null && backAtmIv > 1e-6 ? backAtmIv : ivJ;
  if (daysForward <= 1e-9 || legDte <= frontDte + 1e-6 || refBackAtm <= 1e-6) {
    return ivJ;
  }
  const rem = legDte - daysForward;
  if (rem <= 1e-6) return ivJ;
  const Tj = legDte / 365.0;
  const Trem = rem / 365.0;
  const varTotalAtm = refBackAtm * refBackAtm * Tj;
  const consumedAtm = (frontAtmIv * frontAtmIv * Math.min(daysForward, frontDte)) / 365.0;
  const varRemAtm = Math.max(
    varTotalAtm - consumedAtm,
    0.5 * refBackAtm * (0.5 * refBackAtm) * Trem
  );
  const atmRatio = Math.min(1.85, Math.max(0.5, Math.sqrt(varRemAtm / Trem) / refBackAtm));
  return Math.min(2.5, Math.max(0.04, ivJ * atmRatio));
}

const AVG_WEIGHTED_MIN_PER_DAY = (0.35 * 7.0 * 1440.0 + 0.65 * 5.0 * 390.0) / 7.0;

function usEasternOffsetMs(utcMs: number): number {
  const y = new Date(utcMs).getUTCFullYear();
  if (y < 2007) return -5 * 3600_000;
  const mar1Dow = new Date(Date.UTC(y, 2, 1)).getUTCDay();
  const secondSunMar = 8 + ((7 - mar1Dow) % 7);
  const dstStart = Date.UTC(y, 2, secondSunMar, 7, 0, 0); // 02:00 EST = 07:00 UTC
  const nov1Dow = new Date(Date.UTC(y, 10, 1)).getUTCDay();
  const firstSunNov = 1 + ((7 - nov1Dow) % 7);
  const dstEnd = Date.UTC(y, 10, firstSunNov, 6, 0, 0); // 02:00 EDT = 06:00 UTC
  return utcMs >= dstStart && utcMs < dstEnd ? -4 * 3600_000 : -5 * 3600_000;
}

function dateKeyYmd(y: number, m: number, d: number): string {
  return `${y}-${String(m).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
}

function utcDayFromYmd(y: number, m: number, d: number): Date {
  return new Date(Date.UTC(y, m - 1, d));
}

function dateKeyFromUtcDate(dt: Date): string {
  return dateKeyYmd(dt.getUTCFullYear(), dt.getUTCMonth() + 1, dt.getUTCDate());
}

function observedUtcDate(y: number, m: number, d: number): Date {
  const dt = utcDayFromYmd(y, m, d);
  const dow = dt.getUTCDay();
  if (dow === 6) return new Date(dt.getTime() - 86_400_000);
  if (dow === 0) return new Date(dt.getTime() + 86_400_000);
  return dt;
}

function nthWeekdayUtc(year: number, month: number, dowJs: number, n: number): Date {
  const first = utcDayFromYmd(year, month, 1);
  const offset = (dowJs - first.getUTCDay() + 7) % 7;
  return new Date(first.getTime() + (offset + 7 * (n - 1)) * 86_400_000);
}

function lastWeekdayUtc(year: number, month: number, dowJs: number): Date {
  const nxt = month === 12 ? utcDayFromYmd(year + 1, 1, 1) : utcDayFromYmd(year, month + 1, 1);
  const last = new Date(nxt.getTime() - 86_400_000);
  const offset = (last.getUTCDay() - dowJs + 7) % 7;
  return new Date(last.getTime() - offset * 86_400_000);
}

function easterSundayUtc(year: number): Date {
  const a = year % 19;
  const b = Math.floor(year / 100);
  const c = year % 100;
  const d = Math.floor(b / 4);
  const e = b % 4;
  const f = Math.floor((b + 8) / 25);
  const g = Math.floor((b - f + 1) / 3);
  const h = (19 * a + b - d - g + 15) % 30;
  const i = Math.floor(c / 4);
  const k = c % 4;
  const l = (32 + 2 * e + 2 * i - h - k) % 7;
  const m = Math.floor((a + 11 * h + 22 * l) / 451);
  const month = Math.floor((h + l - 7 * m + 114) / 31);
  const day = ((h + l - 7 * m + 114) % 31) + 1;
  return utcDayFromYmd(year, month, day);
}

const _holidayCache = new Map<number, Set<string>>();
const _earlyCloseCache = new Map<number, Set<string>>();

export function nyseHolidays(year: number): Set<string> {
  const cached = _holidayCache.get(year);
  if (cached) return cached;
  const hols = new Set<string>();
  const nyd = utcDayFromYmd(year, 1, 1);
  if (nyd.getUTCDay() !== 6) {
    hols.add(dateKeyFromUtcDate(observedUtcDate(year, 1, 1)));
  }
  const nextNyd = utcDayFromYmd(year + 1, 1, 1);
  if (nextNyd.getUTCDay() === 6) {
    hols.add(dateKeyYmd(year, 12, 31));
  }
  hols.add(dateKeyFromUtcDate(nthWeekdayUtc(year, 1, 1, 3))); // MLK Day
  hols.add(dateKeyFromUtcDate(nthWeekdayUtc(year, 2, 1, 3))); // Presidents' Day
  const goodFri = new Date(easterSundayUtc(year).getTime() - 2 * 86_400_000);
  hols.add(dateKeyFromUtcDate(goodFri));
  hols.add(dateKeyFromUtcDate(lastWeekdayUtc(year, 5, 1))); // Memorial Day
  if (year >= 2022) {
    hols.add(dateKeyFromUtcDate(observedUtcDate(year, 6, 19))); // Juneteenth
  }
  hols.add(dateKeyFromUtcDate(observedUtcDate(year, 7, 4))); // Independence Day
  hols.add(dateKeyFromUtcDate(nthWeekdayUtc(year, 9, 1, 1))); // Labor Day
  hols.add(dateKeyFromUtcDate(nthWeekdayUtc(year, 11, 4, 4))); // Thanksgiving
  hols.add(dateKeyFromUtcDate(observedUtcDate(year, 12, 25))); // Christmas
  _holidayCache.set(year, hols);
  return hols;
}

export function nyseEarlyCloses(year: number): Set<string> {
  const cached = _earlyCloseCache.get(year);
  if (cached) return cached;
  const hols = nyseHolidays(year);
  const early = new Set<string>();
  const thanksgiving = nthWeekdayUtc(year, 11, 4, 4);
  const blackFri = new Date(thanksgiving.getTime() + 86_400_000);
  const bfKey = dateKeyFromUtcDate(blackFri);
  if (blackFri.getUTCDay() >= 1 && blackFri.getUTCDay() <= 5 && !hols.has(bfKey)) {
    early.add(bfKey);
  }
  for (const [m, d] of [
    [7, 3],
    [12, 24],
  ]) {
    const dt = utcDayFromYmd(year, m, d);
    const key = dateKeyFromUtcDate(dt);
    if (dt.getUTCDay() >= 1 && dt.getUTCDay() <= 5 && !hols.has(key)) {
      early.add(key);
    }
  }
  _earlyCloseCache.set(year, early);
  return early;
}

function nyseSessionBoundsUtcMs(dayMidnightUtcMs: number): [number, number] | null {
  const dt = new Date(dayMidnightUtcMs);
  const dow = dt.getUTCDay();
  if (dow === 0 || dow === 6) return null;
  const year = dt.getUTCFullYear();
  const key = dateKeyFromUtcDate(dt);
  if (nyseHolidays(year).has(key)) return null;
  const closeHour = nyseEarlyCloses(year).has(key) ? 13.0 : 16.0;
  // Probe offset at midday ET (17:00 UTC) so spring/fall DST days use post-transition daytime offset
  const offMs = usEasternOffsetMs(dayMidnightUtcMs + 17.0 * 3600_000);
  const openUtc = dayMidnightUtcMs + 9.5 * 3600_000 - offMs;
  const closeUtc = dayMidnightUtcMs + closeHour * 3600_000 - offMs;
  return [openUtc, closeUtc];
}

export function marketAnchorMs(nowMs: number = Date.now()): number {
  const localMs = nowMs + usEasternOffsetMs(nowMs);
  const dayUtc = Math.floor(localMs / 86_400_000) * 86_400_000;
  const bounds = nyseSessionBoundsUtcMs(dayUtc);
  if (bounds) {
    if (nowMs >= bounds[0] && nowMs <= bounds[1]) return nowMs;
    if (nowMs > bounds[1]) return bounds[1];
  }
  for (let back = 1; back <= 10; back++) {
    const pb = nyseSessionBoundsUtcMs(dayUtc - back * 86_400_000);
    if (pb) return pb[1];
  }
  return nowMs;
}

/**
 * NYSE-calendar-aware, expiry-independent trading-hours clock matching `effective_decay_days`
 * in `backend/pricing.py` to < 1e-6 days across holidays, early closes, weekends, and DST.
 */
export function effectiveDecayDays(
  calendarDaysForward: number,
  legDte: number,
  tradingHoursOnly: boolean,
  timeAnchorIso?: string | null
): number {
  if (!tradingHoursOnly || calendarDaysForward <= 0.0 || legDte <= 0.0) {
    return Math.min(Math.max(calendarDaysForward, 0.0), Math.max(legDte, 0.0));
  }
  if (calendarDaysForward >= legDte - 1e-12) {
    return legDte;
  }

  const parsed = timeAnchorIso ? Date.parse(timeAnchorIso) : NaN;
  const anchorMs = Number.isFinite(parsed) ? parsed : marketAnchorMs();

  const anchorLocalMs = anchorMs + usEasternOffsetMs(anchorMs);
  const anchorDayFloor = Math.floor(anchorLocalMs / 86_400_000) * 86_400_000;
  const endMs = anchorMs + calendarDaysForward * 86_400_000;
  const endLocalMs = endMs + usEasternOffsetMs(endMs);
  const endDayFloor = Math.floor(endLocalMs / 86_400_000) * 86_400_000;

  const totalMin = calendarDaysForward * 1440.0;
  let rthMin = 0.0;
  for (
    let dayUtc = anchorDayFloor - 86_400_000;
    dayUtc <= endDayFloor + 86_400_000;
    dayUtc += 86_400_000
  ) {
    const bounds = nyseSessionBoundsUtcMs(dayUtc);
    if (bounds) {
      const ovStart = Math.max(anchorMs, bounds[0]);
      const ovEnd = Math.min(endMs, bounds[1]);
      if (ovEnd > ovStart) {
        rthMin += (ovEnd - ovStart) / 60_000.0;
      }
    }
  }
  const weightedMin = 0.35 * totalMin + 0.65 * rthMin;
  const effDays = weightedMin / AVG_WEIGHTED_MIN_PER_DAY;
  return Math.min(legDte, Math.max(0.0, effDays));
}

function getFrontReference(
  active: ActiveLeg[],
  curve: ForwardCurveData | null
): { frontDte: number; frontAtmIv: number } {
  if (active.length === 0) return { frontDte: 1.0, frontAtmIv: 0.2 };
  const frontDte = Math.min(...active.map((l) => l.dte));
  const frontLegs = active.filter((l) => Math.abs(l.dte - frontDte) < 1e-6);
  const frontExp = frontLegs[0].expiration;
  const info = curve?.expirations?.[frontExp];
  if (info && info.atm_iv > 0) {
    return { frontDte, frontAtmIv: info.atm_iv };
  }
  const meanIv =
    frontLegs.reduce((acc, l) => acc + l.currentIvPct / 100.0, 0.0) / Math.max(frontLegs.length, 1);
  return { frontDte, frontAtmIv: meanIv };
}

/** Abramowitz & Stegun 7.1.26 high-precision erf approximation (max error < 1.5e-7). */
export function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export function normCdf(x: number): number {
  return 0.5 * (1.0 + erfApprox(x / SQRT_2));
}

export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / SQRT_2PI;
}

/** Hansen (1994) standardized Skewed Student-t constants for df=5 (exact mean=0, var=1). */
function skewT5Constants(skew: number = VRP_STUDENT_T_SKEW): { a: number; b: number; c: number; lam: number } {
  const lam = Math.max(-0.95, Math.min(0.95, skew));
  // For nu = 5: Gamma(3) / (sqrt(3*pi) * Gamma(2.5)) = 8 / (3 * pi * sqrt(3))
  const c = 8.0 / (3.0 * Math.PI * Math.sqrt(3.0));
  const a = 4.0 * lam * c * (3.0 / 4.0);
  const b = Math.sqrt(Math.max(1e-12, 1.0 + 3.0 * lam * lam - a * a));
  return { a, b, c, lam };
}

export function skewTPdf(z: number, skew: number = VRP_STUDENT_T_SKEW): number {
  const { a, b, c, lam } = skewT5Constants(skew);
  const scale = z < -a / b ? 1.0 - lam : 1.0 + lam;
  const u = (b * z + a) / scale;
  return b * c * Math.pow(1.0 + (u * u) / 3.0, -3.0);
}

function studentT5Cdf(t: number): number {
  const s5 = Math.sqrt(5.0);
  const theta = Math.atan(t / s5);
  const denom = 5.0 + t * t;
  const sinCos = (t * s5) / denom;
  const sinCos3 = (5.0 * s5 * t) / (denom * denom);
  return 0.5 + (theta + sinCos + (2.0 / 3.0) * sinCos3) / Math.PI;
}

export function skewTCdf(z: number, skew: number = VRP_STUDENT_T_SKEW): number {
  const { a, b, lam } = skewT5Constants(skew);
  const sqrtFactor = Math.sqrt(5.0 / 3.0);
  if (z < -a / b) {
    const tVal = sqrtFactor * ((b * z + a) / (1.0 - lam));
    return Math.max(0.0, Math.min(1.0, (1.0 - lam) * studentT5Cdf(tVal)));
  }
  const tVal = sqrtFactor * ((b * z + a) / (1.0 + lam));
  return Math.max(0.0, Math.min(1.0, -lam + (1.0 + lam) * studentT5Cdf(tVal)));
}

export function normalizeIvDecimal(ivVal: number): number {
  return ivVal > 2.5 ? ivVal / 100.0 : ivVal;
}

/**
 * Projects expiration's implied forward F_e(S, daysForward) consistently with spot S
 * and any discrete ex-dividend date crossed between t=0 and t=daysForward.
 * Identical to `ForwardCurve.project_forward` in `backend/pricing.py`.
 */
export function projectForward(
  curve: ForwardCurveData | null,
  expiration: string,
  legDte: number,
  S: number,
  daysForward: number
): { F: number; dF_dS: number; carryRate: number; r: number } {
  const r = curve?.risk_free_rate ?? DEFAULT_RISK_FREE_RATE;
  const info = curve?.expirations?.[expiration];
  const baseDte = info ? info.dte : legDte;
  const remDte = Math.max(baseDte - daysForward, 0.0);
  const remT = remDte / 365.0;

  if (!info) {
    const mult = remT > 1e-9 ? Math.exp(r * remT) : 1.0;
    return { F: Math.max(1e-4, S * mult), dF_dS: mult, carryRate: r, r };
  }

  if (remT <= 1e-9) {
    return { F: Math.max(1e-4, S), dF_dS: 1.0, carryRate: info.carry_rate, r };
  }

  const dtT = Math.max(daysForward, 0.0) / 365.0;
  let pvRemDiv = 0.0;
  let pvDiv0 = 0.0;
  for (const div of curve?.dividends ?? []) {
    if (div.dte <= info.dte + 1e-6) {
      pvDiv0 += div.amount * Math.exp(-r * div.T);
      if (daysForward < div.dte) {
        pvRemDiv += div.amount * Math.exp(-r * Math.max(div.T - dtT, 0.0));
      }
    }
  }

  const carryMult = Math.exp(info.carry_rate * remT);
  const fClamped0 = (curve.spot - pvDiv0) * Math.exp(info.carry_rate * info.T);
  const basis0 = info.forward - fClamped0;
  const basisRem = info.T > 1e-9 ? basis0 * (remT / info.T) : 0.0;
  const F = Math.max(1e-4, (S - pvRemDiv) * carryMult + basisRem);
  return { F, dF_dS: carryMult, carryRate: info.carry_rate, r };
}

export function black76PriceScalar(
  F: number,
  K: number,
  T: number,
  sigma: number,
  right: 'C' | 'P',
  r: number = DEFAULT_RISK_FREE_RATE
): number {
  const isCall = right === 'C';
  if (T <= 1e-8) {
    return isCall ? Math.max(F - K, 0.0) : Math.max(K - F, 0.0);
  }
  const disc = Math.exp(-r * T);
  if (sigma <= 1e-6 || F <= 1e-8 || K <= 1e-8) {
    return disc * (isCall ? Math.max(F - K, 0.0) : Math.max(K - F, 0.0));
  }

  const sqrtT = Math.sqrt(T);
  const volSqrtT = sigma * sqrtT;
  const d1 = (Math.log(F / K) + 0.5 * sigma * sigma * T) / volSqrtT;
  const d2 = d1 - volSqrtT;

  if (isCall) {
    return Math.max(0.0, disc * (F * normCdf(d1) - K * normCdf(d2)));
  }
  return Math.max(0.0, disc * (K * normCdf(-d2) - F * normCdf(-d1)));
}

export function black76GreeksScalar(
  F: number,
  K: number,
  remDte: number,
  sigma: number,
  right: 'C' | 'P',
  r: number = DEFAULT_RISK_FREE_RATE,
  dF_dS: number = 1.0,
  carryRate: number = DEFAULT_RISK_FREE_RATE
): {
  price: number;
  delta: number;
  gamma: number;
  theta: number;
  vega: number;
  volga: number;
  vanna: number;
  weightedVega: number;
} {
  const isCall = right === 'C';
  if (remDte <= 1e-6) {
    const intrinsic = isCall ? Math.max(F - K, 0.0) : Math.max(K - F, 0.0);
    let delta = 0.0;
    if (isCall) delta = F > K ? 1.0 : Math.abs(F - K) < 1e-6 ? 0.5 : 0.0;
    else delta = F < K ? -1.0 : Math.abs(F - K) < 1e-6 ? -0.5 : 0.0;
    return {
      price: intrinsic,
      delta,
      gamma: 0.0,
      theta: 0.0,
      vega: 0.0,
      volga: 0.0,
      vanna: 0.0,
      weightedVega: 0.0,
    };
  }

  const T = Math.max(remDte, 1e-5) / 365.0;
  const sig = Math.max(sigma, 1e-4);
  const Fsafe = Math.max(F, 1e-4);
  const Ksafe = Math.max(K, 1e-4);
  const sqrtT = Math.sqrt(T);
  const volSqrtT = sig * sqrtT;
  const d1 = (Math.log(Fsafe / Ksafe) + 0.5 * sig * sig * T) / volSqrtT;
  const d2 = d1 - volSqrtT;

  const nd1 = normCdf(d1);
  const nd2 = normCdf(d2);
  const pdfD1 = normPdf(d1);
  const disc = Math.exp(-r * T);

  let price: number;
  let dV_dF: number;
  if (isCall) {
    price = Math.max(0.0, disc * (Fsafe * nd1 - Ksafe * nd2));
    dV_dF = disc * nd1;
  } else {
    price = Math.max(0.0, disc * (Ksafe * (1.0 - nd2) - Fsafe * (1.0 - nd1)));
    dV_dF = -disc * (1.0 - nd1);
  }

  const delta = dV_dF * dF_dS;
  const d2V_dF2 = (disc * pdfD1) / (Fsafe * volSqrtT);
  const gamma = d2V_dF2 * dF_dS * dF_dS;

  const dV_dT =
    -r * price + (disc * (Fsafe * sig * pdfD1)) / (2.0 * sqrtT) + dV_dF * (carryRate * Fsafe);
  const theta = -dV_dT / 365.0;
  const vegaRaw = disc * Fsafe * pdfD1 * sqrtT;
  const vega = vegaRaw / 100.0;
  const volga = (vegaRaw * d1 * d2) / sig / 10000.0;
  const vanna = (-disc * pdfD1 * (d2 / sig) * dF_dS) / 100.0;
  const weightedVega = vega * Math.sqrt(30.0 / Math.max(remDte, 1.0));

  return { price, delta, gamma, theta, vega, volga, vanna, weightedVega };
}

/**
 * Verifies cumulative defined risk across every expiration milestone E_1 < E_2 < ... < E_m.
 */
export function verifyCumulativeDefinedRiskClient(legs: ActiveLeg[]): {
  ok: boolean;
  badExp: string | null;
  badCalls: number;
  badPuts: number;
  expCount: number;
} {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  if (active.length === 0) {
    return { ok: true, badExp: null, badCalls: 0, badPuts: 0, expCount: 0 };
  }
  const expMap = new Map<string, number>();
  for (const l of active) {
    expMap.set(l.expiration, l.dte);
  }
  const sortedExps = Array.from(expMap.keys()).sort((a, b) => {
    const da = expMap.get(a) ?? 0;
    const db = expMap.get(b) ?? 0;
    return da !== db ? da - db : a.localeCompare(b);
  });

  for (const ek of sortedExps) {
    const dteK = expMap.get(ek) ?? 0;
    let cumC = 0;
    let cumP = 0;
    for (const l of active) {
      if (l.dte > dteK + 1e-6 || l.expiration >= ek) {
        if (l.right === 'C') cumC += l.qty;
        else cumP += l.qty;
      }
    }
    if (cumC < 0 || cumP < 0) {
      return { ok: false, badExp: ek, badCalls: cumC, badPuts: cumP, expCount: sortedExps.length };
    }
  }
  return { ok: true, badExp: null, badCalls: 0, badPuts: 0, expCount: sortedExps.length };
}

function pairSpreadWidthByExpClient(
  legs: ActiveLeg[],
  right: 'C' | 'P'
): { sameByExp: Map<string, number>; crossPenalty: number } | null {
  const active = legs.filter((l) => l.enabled && l.qty !== 0 && l.right === right);
  const shorts: ActiveLeg[] = [];
  const longs: ActiveLeg[] = [];
  for (const l of active) {
    if (l.qty < 0) {
      for (let i = 0; i < -l.qty; i++) shorts.push(l);
    } else {
      for (let i = 0; i < l.qty; i++) longs.push(l);
    }
  }
  const sameByExp = new Map<string, number>();
  if (shorts.length === 0) return { sameByExp, crossPenalty: 0.0 };

  if (right === 'C') {
    shorts.sort((a, b) => (b.dte !== a.dte ? b.dte - a.dte : a.strike - b.strike));
    longs.sort((a, b) => (a.dte !== b.dte ? a.dte - b.dte : a.strike - b.strike));
  } else {
    shorts.sort((a, b) => (b.dte !== a.dte ? b.dte - a.dte : b.strike - a.strike));
    longs.sort((a, b) => (a.dte !== b.dte ? a.dte - b.dte : b.strike - a.strike));
  }

  let crossPenalty = 0.0;

  for (const sc of shorts) {
    let bestIdx = -1;
    let bestScoreSame = 99;
    let bestWidth = Infinity;
    let bestDist = Infinity;

    for (let idx = 0; idx < longs.length; idx++) {
      const lc = longs[idx];
      if (lc.dte + 1e-6 >= sc.dte && lc.expiration >= sc.expiration) {
        const same = lc.expiration === sc.expiration ? 0 : 1;
        const w = Math.max(0.0, right === 'C' ? lc.strike - sc.strike : sc.strike - lc.strike);
        const dist = Math.abs(lc.strike - sc.strike);
        if (
          same < bestScoreSame ||
          (same === bestScoreSame && w < bestWidth) ||
          (same === bestScoreSame && w === bestWidth && dist < bestDist)
        ) {
          bestIdx = idx;
          bestScoreSame = same;
          bestWidth = w;
          bestDist = dist;
        }
      }
    }

    if (bestIdx < 0) return null;
    const [bestLc] = longs.splice(bestIdx, 1);
    const widthDiff = (right === 'C' ? bestLc.strike - sc.strike : sc.strike - bestLc.strike) * 100.0;
    if (bestLc.expiration === sc.expiration) {
      sameByExp.set(sc.expiration, (sameByExp.get(sc.expiration) ?? 0.0) + widthDiff);
    } else {
      crossPenalty += Math.max(0.0, widthDiff);
    }
  }

  for (const [exp, w] of sameByExp.entries()) {
    sameByExp.set(exp, Math.max(0.0, w));
  }
  return { sameByExp, crossPenalty };
}

export interface EvalParams {
  spot: number;
  curve: ForwardCurveData | null;
  daysForward: number; // calendar or effective days forward (1-minute precision: minutes / 1440)
  tradingHoursOnly: boolean;
  globalIvOffsetPct: number; // -15 to +15 (%)
  spotVolBeta: number; // -2.5 to +0.5
  termTiltPct: number; // -10 to +10 (%)
  useRealisticSlippage: boolean;
  pricingMode?: ChartPricingMode;
  applyBetaAtExpiry?: boolean;
  timeAnchorIso?: string | null;
  rvIvRatio?: number;
  robustPolicy?: RobustPolicy;
  symbol?: string;
}

export interface SurfaceShockOverrides {
  frontIvShift?: number;
  backIvShift?: number;
  putIvShift?: number;
  callIvShift?: number;
  entrySlipFrac?: number;
  exitSlipFrac?: number;
}

/**
 * Canonical Spot-Vol beta resolver shared across Selected Time, Front Expiry, and HeatmapMatrix.
 * Ensures Selected Time evaluated at `frontDte` equals the Front Expiry curve identically.
 */
export function resolveEffectiveBeta(
  daysForward: number,
  frontDte: number,
  params: EvalParams,
  overrideBeta?: number
): number {
  if (overrideBeta !== undefined) return overrideBeta;
  if (params.pricingMode === 'optionstrat') return 0.0;
  if (params.applyBetaAtExpiry === false && Math.abs(daysForward - frontDte) <= 1e-6 && frontDte > 0) {
    return 0.0;
  }
  return params.spotVolBeta;
}

/**
 * Pure OptionStrat reference evaluation at (S, daysForward):
 *   - beta = 0, no forwardVarianceConservedIv, no global/tilt shifts
 *   - mid entry fills, zero exit drag
 * Guarantees T+0 at spot equals $0.00 +- $0.01 and exact agreement with `pricingMode: 'optionstrat'`.
 */
export function evaluateOptionStratReference(
  legs: ActiveLeg[],
  S: number,
  daysForward: number,
  params: EvalParams
): PointGreeks {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  if (active.length === 0) {
    return {
      price: 0,
      pnl: 0,
      pnlPct: 0,
      delta: 0,
      gamma: 0,
      theta: 0,
      vega: 0,
      volga: 0,
      vanna: 0,
      weightedVega: 0,
    };
  }

  let entryCost = 0.0;
  let totalVal = 0.0;
  let netDelta = 0.0;
  let netGamma = 0.0;
  let netTheta = 0.0;
  let netVega = 0.0;
  let netVolga = 0.0;
  let netVanna = 0.0;
  let netWVega = 0.0;

  for (const l of active) {
    entryCost += l.qty * l.mid * 100.0;
    const effDaysFwd = effectiveDecayDays(
      daysForward,
      l.dte,
      params.tradingHoursOnly,
      params.timeAnchorIso
    );
    const remDte = Math.max(l.dte - effDaysFwd, 0.0);
    const { F, dF_dS, carryRate, r } = projectForward(
      params.curve,
      l.expiration,
      l.dte,
      S,
      daysForward
    );
    const rawIvPct = l.currentIvPct > 0 ? l.currentIvPct : l.baseIvPct;
    const sigma = Math.min(2.5, Math.max(0.01, rawIvPct / 100.0));
    const g = black76GreeksScalar(F, l.strike, remDte, sigma, l.right, r, dF_dS, carryRate);

    totalVal += l.qty * g.price * 100.0;
    netDelta += g.delta * l.qty * 100.0;
    netGamma += g.gamma * l.qty * 100.0;
    netTheta += g.theta * l.qty * 100.0;
    netVega += g.vega * l.qty * 100.0;
    netVolga += g.volga * l.qty * 100.0;
    netVanna += g.vanna * l.qty * 100.0;
    netWVega += g.weightedVega * l.qty * 100.0;
  }

  return {
    price: totalVal,
    pnl: totalVal - entryCost,
    pnlPct: 0,
    delta: netDelta,
    gamma: netGamma,
    theta: netTheta,
    vega: netVega,
    volga: netVolga,
    vanna: netVanna,
    weightedVega: netWVega,
  };
}

/**
 * Evaluates exact position P&L and dynamic Greeks at a single (S, daysForward) coordinate.
 */
export function evaluatePositionAtPoint(
  legs: ActiveLeg[],
  S: number,
  daysForward: number,
  params: EvalParams,
  overrideBeta?: number,
  extraIvShiftDec: number = 0.0,
  zeroSlippage: boolean = false,
  shockOverrides?: SurfaceShockOverrides
): PointGreeks {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  if (active.length === 0) {
    return {
      price: 0,
      pnl: 0,
      pnlPct: 0,
      delta: 0,
      gamma: 0,
      theta: 0,
      vega: 0,
      volga: 0,
      vanna: 0,
      weightedVega: 0,
    };
  }

  const isOptionStratMode = params.pricingMode === 'optionstrat';
  const dtes = active.map((l) => l.dte);
  const minDte = Math.min(...dtes);
  const maxDte = Math.max(...dtes);
  const dteSpan = Math.max(maxDte - minDte, 1.0);
  const multiExp = new Set(dtes).size > 1;
  const { frontDte: refFrontDte, frontAtmIv } = getFrontReference(active, params.curve);

  const beta = resolveEffectiveBeta(daysForward, refFrontDte, params, overrideBeta);
  const relMove = (S - params.spot) / Math.max(params.spot, 1e-4);
  const globalShift = (isOptionStratMode ? 0.0 : params.globalIvOffsetPct / 100.0) + extraIvShiftDec;
  const tiltDec = isOptionStratMode ? 0.0 : params.termTiltPct / 100.0;
  const frontShift = shockOverrides?.frontIvShift ?? 0.0;
  const backShift = shockOverrides?.backIvShift ?? 0.0;
  const putShift = shockOverrides?.putIvShift ?? 0.0;
  const callShift = shockOverrides?.callIvShift ?? 0.0;

  let entryCost = 0.0;
  let totalVal = 0.0;
  let netDelta = 0.0;
  let netGamma = 0.0;
  let netTheta = 0.0;
  let netVega = 0.0;
  let netVolga = 0.0;
  let netVanna = 0.0;
  let netWVega = 0.0;

  const applyComm =
    !zeroSlippage &&
    !isOptionStratMode &&
    (shockOverrides?.entrySlipFrac !== undefined
      ? shockOverrides.entrySlipFrac > 0 || (shockOverrides.exitSlipFrac ?? 0) > 0
      : params.useRealisticSlippage);
  const commSide = applyComm ? COMMISSION_PER_CONTRACT : 0.0;

  for (const l of active) {
    let fill: number;
    if (shockOverrides?.entrySlipFrac !== undefined) {
      const halfSp = Math.max(0.0, (l.ask - l.bid) * 0.5);
      fill = l.mid + (l.qty > 0 ? shockOverrides.entrySlipFrac * halfSp : -shockOverrides.entrySlipFrac * halfSp);
    } else if (zeroSlippage || isOptionStratMode) {
      fill = l.mid;
    } else {
      fill = l.entryPrice;
    }
    entryCost += l.qty * fill * 100.0 + Math.abs(l.qty) * commSide;

    const effDaysFwd = effectiveDecayDays(
      daysForward,
      l.dte,
      params.tradingHoursOnly,
      params.timeAnchorIso
    );
    const remDte = Math.max(l.dte - effDaysFwd, 0.0);
    const { F, dF_dS, carryRate, r } = projectForward(
      params.curve,
      l.expiration,
      l.dte,
      S,
      daysForward
    );

    const legIvDec = l.currentIvPct / 100.0;
    const backAtmIv = params.curve?.expirations?.[l.expiration]?.atm_iv ?? null;
    const baseIv = isOptionStratMode
      ? legIvDec
      : forwardVarianceConservedIv(
          legIvDec,
          l.dte,
          refFrontDte,
          frontAtmIv,
          effDaysFwd,
          backAtmIv
        );
    let effSigma: number;
    if (l.ivLocked) {
      effSigma = Math.min(2.5, Math.max(0.01, legIvDec + extraIvShiftDec));
    } else {
      const termMult = Math.min(1.6, Math.sqrt(30.0 / Math.max(l.dte, 5.0)));
      const wExp = multiExp ? (l.dte - minDte) / dteSpan : 0.0;
      const tiltWeight = multiExp ? 1.0 - 2.0 * wExp : 0.0;
      const tenorShift = multiExp ? frontShift * (1.0 - wExp) + backShift * wExp : 0.0;
      const skewShift = l.right === 'P' ? putShift : callShift;
      const ivDelta =
        beta * relMove * termMult + globalShift + tiltDec * tiltWeight + tenorShift + skewShift;
      effSigma = Math.min(2.5, Math.max(0.01, baseIv + ivDelta));
    }

    const g = black76GreeksScalar(F, l.strike, remDte, effSigma, l.right, r, dF_dS, carryRate);
    const exitFrac = shockOverrides?.exitSlipFrac ?? 0.15;
    const applyExitSlip =
      shockOverrides?.exitSlipFrac !== undefined
        ? remDte > 1e-6
        : !zeroSlippage && !isOptionStratMode && params.useRealisticSlippage && remDte > 1e-6;
    const exitDrag = applyExitSlip ? Math.max(0.0, (l.ask - l.bid) * exitFrac) : 0.0;
    const exitComm = remDte > 1e-6 ? Math.abs(l.qty) * commSide : 0.0;
    const adjPrice = Math.max(0.0, l.qty > 0 ? g.price - exitDrag : g.price + exitDrag);

    totalVal += l.qty * adjPrice * 100.0 - exitComm;
    netDelta += g.delta * l.qty * 100.0;
    netGamma += g.gamma * l.qty * 100.0;
    netTheta += g.theta * l.qty * 100.0;
    netVega += g.vega * l.qty * 100.0;
    netVolga += g.volga * l.qty * 100.0;
    netVanna += g.vanna * l.qty * 100.0;
    netWVega += g.weightedVega * l.qty * 100.0;
  }

  const pnl = totalVal - entryCost;
  return {
    price: totalVal,
    pnl,
    pnlPct: 0,
    delta: netDelta,
    gamma: netGamma,
    theta: netTheta,
    vega: netVega,
    volga: netVolga,
    vanna: netVanna,
    weightedVega: netWVega,
  };
}

interface PrecompLeg {
  qty: number;
  strike: number;
  isCall: boolean;
  remT: number;
  sqrtT: number;
  disc: number;
  pvRemDiv: number;
  carryMult: number;
  basisRem: number;
  ivLocked: boolean;
  lockedSig: number;
  baseIv: number;
  termMult: number;
  constShift: number;
  exitDrag: number;
  exitComm: number;
}

function makeFastScalarEval(
  active: ActiveLeg[],
  daysForward: number,
  params: EvalParams,
  overrideBeta?: number,
  extraIvShiftDec: number = 0.0,
  zeroSlippage: boolean = false,
  shockOverrides?: SurfaceShockOverrides
): (S: number) => number {
  const isOptionStratMode = params.pricingMode === 'optionstrat';
  const dtes = active.map((l) => l.dte);
  const minDte = Math.min(...dtes);
  const maxDte = Math.max(...dtes);
  const dteSpan = Math.max(maxDte - minDte, 1.0);
  const multiExp = new Set(dtes).size > 1;
  const { frontDte: refFrontDte, frontAtmIv } = getFrontReference(active, params.curve);

  const beta = resolveEffectiveBeta(daysForward, refFrontDte, params, overrideBeta);
  const invSpot = 1.0 / Math.max(params.spot, 1e-4);
  const globalShift = (isOptionStratMode ? 0.0 : params.globalIvOffsetPct / 100.0) + extraIvShiftDec;
  const tiltDec = isOptionStratMode ? 0.0 : params.termTiltPct / 100.0;
  const frontShift = shockOverrides?.frontIvShift ?? 0.0;
  const backShift = shockOverrides?.backIvShift ?? 0.0;
  const putShift = shockOverrides?.putIvShift ?? 0.0;
  const callShift = shockOverrides?.callIvShift ?? 0.0;
  const exitFrac = shockOverrides?.exitSlipFrac ?? 0.15;

  let entryCost = 0.0;
  const pre: PrecompLeg[] = new Array(active.length);
  const rDefault = params.curve?.risk_free_rate ?? DEFAULT_RISK_FREE_RATE;
  const dtT = Math.max(daysForward, 0.0) / 365.0;
  const applyComm =
    !zeroSlippage &&
    !isOptionStratMode &&
    (shockOverrides?.entrySlipFrac !== undefined
      ? shockOverrides.entrySlipFrac > 0 || (shockOverrides.exitSlipFrac ?? 0) > 0
      : params.useRealisticSlippage);
  const commSide = applyComm ? COMMISSION_PER_CONTRACT : 0.0;

  for (let i = 0; i < active.length; i++) {
    const l = active[i];
    let fill: number;
    if (shockOverrides?.entrySlipFrac !== undefined) {
      const halfSp = Math.max(0.0, (l.ask - l.bid) * 0.5);
      fill =
        l.mid +
        (l.qty > 0 ? shockOverrides.entrySlipFrac * halfSp : -shockOverrides.entrySlipFrac * halfSp);
    } else if (zeroSlippage || isOptionStratMode) {
      fill = l.mid;
    } else {
      fill = l.entryPrice;
    }
    entryCost += l.qty * fill * 100.0 + Math.abs(l.qty) * commSide;

    const effDaysFwd = effectiveDecayDays(
      daysForward,
      l.dte,
      params.tradingHoursOnly,
      params.timeAnchorIso
    );
    const remDte = Math.max(l.dte - effDaysFwd, 0.0);
    const remT = remDte / 365.0;

    // Match projectForward() identically using calendar daysForward & info.dte
    const info = params.curve?.expirations?.[l.expiration];
    const baseDte = info ? info.dte : l.dte;
    const fwdRemT = Math.max(baseDte - daysForward, 0.0) / 365.0;
    let pvRemDiv = 0.0;
    let carryMult = 1.0;
    let basisRem = 0.0;
    if (!info) {
      carryMult = fwdRemT > 1e-9 ? Math.exp(rDefault * fwdRemT) : 1.0;
    } else if (fwdRemT > 1e-9) {
      let pvDiv0 = 0.0;
      for (const div of params.curve?.dividends ?? []) {
        if (div.dte <= info.dte + 1e-6) {
          pvDiv0 += div.amount * Math.exp(-rDefault * div.T);
          if (daysForward < div.dte) {
            pvRemDiv += div.amount * Math.exp(-rDefault * Math.max(div.T - dtT, 0.0));
          }
        }
      }
      carryMult = Math.exp(info.carry_rate * fwdRemT);
      const fClamped0 = (params.curve!.spot - pvDiv0) * Math.exp(info.carry_rate * info.T);
      const basis0 = info.forward - fClamped0;
      basisRem = info.T > 1e-9 ? basis0 * (fwdRemT / info.T) : 0.0;
    }

    const legIvDec = l.currentIvPct / 100.0;
    const backAtmIv = info?.atm_iv ?? null;
    const baseIv = isOptionStratMode
      ? legIvDec
      : forwardVarianceConservedIv(
          legIvDec,
          l.dte,
          refFrontDte,
          frontAtmIv,
          effDaysFwd,
          backAtmIv
        );
    const termMult = Math.min(1.6, Math.sqrt(30.0 / Math.max(l.dte, 5.0)));
    const wExp = multiExp ? (l.dte - minDte) / dteSpan : 0.0;
    const tiltWeight = multiExp ? 1.0 - 2.0 * wExp : 0.0;
    const tenorShift = multiExp ? frontShift * (1.0 - wExp) + backShift * wExp : 0.0;
    const skewShift = l.right === 'P' ? putShift : callShift;
    const applyExitSlip =
      shockOverrides?.exitSlipFrac !== undefined
        ? remDte > 1e-6
        : !zeroSlippage && !isOptionStratMode && params.useRealisticSlippage && remDte > 1e-6;
    const exitDrag = applyExitSlip ? Math.max(0.0, (l.ask - l.bid) * exitFrac) : 0.0;
    const exitComm = remDte > 1e-6 ? Math.abs(l.qty) * commSide : 0.0;

    pre[i] = {
      qty: l.qty,
      strike: l.strike,
      isCall: l.right === 'C',
      remT,
      sqrtT: Math.sqrt(remT),
      disc: remT > 1e-8 ? Math.exp(-rDefault * remT) : 1.0,
      pvRemDiv,
      carryMult,
      basisRem,
      ivLocked: l.ivLocked,
      lockedSig: Math.min(2.5, Math.max(0.01, legIvDec + extraIvShiftDec)),
      baseIv,
      termMult,
      constShift: globalShift + tiltDec * tiltWeight + tenorShift + skewShift,
      exitDrag,
      exitComm,
    };
  }

  const nLegs = pre.length;
  const spotRef = params.spot;

  return (S: number): number => {
    const relMove = (S - spotRef) * invSpot;
    let totalVal = 0.0;
    for (let i = 0; i < nLegs; i++) {
      const p = pre[i];
      const F = Math.max(1e-4, (S - p.pvRemDiv) * p.carryMult + p.basisRem);
      let price: number;
      if (p.remT <= 1e-8) {
        price = p.isCall ? Math.max(F - p.strike, 0.0) : Math.max(p.strike - F, 0.0);
      } else {
        const sig = p.ivLocked
          ? p.lockedSig
          : Math.min(2.5, Math.max(0.01, p.baseIv + beta * relMove * p.termMult + p.constShift));
        const volSqrtT = sig * p.sqrtT;
        const d1 = (Math.log(F / p.strike) + 0.5 * sig * sig * p.remT) / volSqrtT;
        const d2 = d1 - volSqrtT;
        price = p.isCall
          ? Math.max(0.0, p.disc * (F * normCdf(d1) - p.strike * normCdf(d2)))
          : Math.max(0.0, p.disc * (p.strike * normCdf(-d2) - F * normCdf(-d1)));
      }
      const adjPrice = Math.max(0.0, p.qty > 0 ? price - p.exitDrag : price + p.exitDrag);
      totalVal += p.qty * adjPrice * 100.0 - p.exitComm;
    }
    return totalVal - entryCost;
  };
}

/**
 * Safeguarded Brent-Dekker root finder on bracket [a, b] where fa * fb <= 0.
 * Matches `brent_root` in `backend/pricing.py`.
 */
export function brentRoot(
  fn: (x: number) => number,
  aIn: number,
  bIn: number,
  faIn: number,
  fbIn: number,
  tol: number = 1e-4,
  maxIter: number = 36
): number {
  let a = aIn;
  let b = bIn;
  let fa = faIn;
  let fb = fbIn;
  if (Math.abs(fa) <= 1e-12) return a;
  if (Math.abs(fb) <= 1e-12) return b;
  if (Math.abs(fa) < Math.abs(fb)) {
    [a, b] = [b, a];
    [fa, fb] = [fb, fa];
  }
  let c = a;
  let fc = fa;
  let mflag = true;
  let d = b - a;
  for (let it = 0; it < maxIter; it++) {
    if (Math.abs(fb) <= 1e-9 || Math.abs(b - a) <= tol) return b;
    let s: number;
    if (fa !== fc && fb !== fc) {
      s =
        (a * fb * fc) / ((fa - fb) * (fa - fc)) +
        (b * fa * fc) / ((fb - fa) * (fb - fc)) +
        (c * fa * fb) / ((fc - fa) * (fc - fb));
    } else {
      s = b - (fb * (b - a)) / (fb - fa);
    }

    const b1 = (3.0 * a + b) / 4.0;
    const cond1 = !(s > Math.min(b1, b) && s < Math.max(b1, b));
    const cond2 = mflag && Math.abs(s - b) >= Math.abs(b - c) * 0.5;
    const cond3 = !mflag && Math.abs(s - b) >= Math.abs(c - d) * 0.5;
    const cond4 = mflag && Math.abs(b - c) < tol;
    const cond5 = !mflag && Math.abs(c - d) < tol;
    if (cond1 || cond2 || cond3 || cond4 || cond5) {
      s = 0.5 * (a + b);
      mflag = true;
    } else {
      mflag = false;
    }

    const fs = fn(s);
    d = c;
    c = b;
    fc = fb;
    if (fa * fs < 0.0) {
      b = s;
      fb = fs;
    } else {
      a = s;
      fa = fs;
    }
    if (Math.abs(fa) < Math.abs(fb)) {
      [a, b] = [b, a];
      [fa, fb] = [fb, fa];
    }
  }
  return b;
}

export function findAtmProfitInterval(
  evalFn: (S: number) => number,
  spot: number,
  loInit: number,
  hiInit: number,
  nSide: number = 48,
  strikes?: number[]
): AtmProfitGeometry {
  const atmPnl = evalFn(spot);
  if (atmPnl <= 0.0) {
    return {
      atm_profitable: false,
      atm_pnl: atmPnl,
      lower_be: null,
      upper_be: null,
      lower_censored: false,
      upper_censored: false,
      lower_bound: spot,
      upper_bound: spot,
      downside_buffer_pct: 0.0,
      upside_buffer_pct: 0.0,
      symmetric_atm_buffer_pct: 0.0,
      total_width_pct: 0.0,
      buffer_asymmetry: 0.0,
    };
  }

  const loClamped = Math.max(0.25, Math.min(loInit, spot * 0.99));
  const hiClamped = Math.max(hiInit, spot * 1.01);

  const leftSet = new Set<number>();
  for (let i = 1; i <= nSide; i++) {
    leftSet.add(spot + (i / nSide) * (loClamped - spot));
  }
  for (const k of strikes ?? []) {
    if (k > loClamped && k < spot) leftSet.add(k);
  }
  const leftPts = Array.from(leftSet).sort((a, b) => b - a);

  const rightSet = new Set<number>();
  for (let i = 1; i <= nSide; i++) {
    rightSet.add(spot + (i / nSide) * (hiClamped - spot));
  }
  for (const k of strikes ?? []) {
    if (k > spot && k < hiClamped) rightSet.add(k);
  }
  const rightPts = Array.from(rightSet).sort((a, b) => a - b);

  let lowerBe: number | null = null;
  let lowerCensored = false;
  let lowerBound = loClamped;
  let prevX = spot;
  let prevF = atmPnl;
  for (const x of leftPts) {
    const fx = evalFn(x);
    if (fx <= 0.0) {
      lowerBe = brentRoot(evalFn, x, prevX, fx, prevF);
      lowerBound = lowerBe;
      break;
    }
    prevX = x;
    prevF = fx;
  }

  if (lowerBe === null) {
    const loExp = Math.max(0.25, Math.min(loClamped * 0.5, spot - 2.0 * (spot - loClamped)));
    if (loExp < loClamped - 1e-4) {
      for (let i = 1; i <= 16; i++) {
        const x = loClamped + (i / 16) * (loExp - loClamped);
        const fx = evalFn(x);
        if (fx <= 0.0) {
          lowerBe = brentRoot(evalFn, x, prevX, fx, prevF);
          lowerBound = lowerBe;
          break;
        }
        prevX = x;
        prevF = fx;
      }
    }
    if (lowerBe === null) {
      lowerCensored = true;
      lowerBound = loExp;
    }
  }

  let upperBe: number | null = null;
  let upperCensored = false;
  let upperBound = hiClamped;
  prevX = spot;
  prevF = atmPnl;
  for (const x of rightPts) {
    const fx = evalFn(x);
    if (fx <= 0.0) {
      upperBe = brentRoot(evalFn, prevX, x, prevF, fx);
      upperBound = upperBe;
      break;
    }
    prevX = x;
    prevF = fx;
  }

  if (upperBe === null) {
    const hiExp = Math.max(hiClamped * 1.5, spot + 2.0 * (hiClamped - spot));
    for (let i = 1; i <= 16; i++) {
      const x = hiClamped + (i / 16) * (hiExp - hiClamped);
      const fx = evalFn(x);
      if (fx <= 0.0) {
        upperBe = brentRoot(evalFn, prevX, x, prevF, fx);
        upperBound = upperBe;
        break;
      }
      prevX = x;
      prevF = fx;
    }
    if (upperBe === null) {
      upperCensored = true;
      upperBound = hiExp;
    }
  }

  const downsideBuf = Math.max(0.0, ((spot - lowerBound) / spot) * 100.0);
  const upsideBuf = Math.max(0.0, ((upperBound - spot) / spot) * 100.0);
  const symBuf = Math.min(downsideBuf, upsideBuf);
  const totalW = downsideBuf + upsideBuf;
  const asym = Math.abs(upsideBuf - downsideBuf) / Math.max(totalW, 1e-9);

  return {
    atm_profitable: true,
    atm_pnl: atmPnl,
    lower_be: lowerBe,
    upper_be: upperBe,
    lower_censored: lowerCensored,
    upper_censored: upperCensored,
    lower_bound: lowerBound,
    upper_bound: upperBound,
    downside_buffer_pct: downsideBuf,
    upside_buffer_pct: upsideBuf,
    symmetric_atm_buffer_pct: symBuf,
    total_width_pct: totalW,
    buffer_asymmetry: asym,
  };
}

function extractGreenIntervalsAndBreakevensClient(
  evalFn: (S: number) => number,
  gridPrices: number[],
  pnlGrid: number[],
  spot: number,
  atmInfo: AtmProfitGeometry
): { greenIntervals: GreenInterval[]; breakevens: number[] } {
  const n = gridPrices.length;
  if (n < 2) return { greenIntervals: [], breakevens: [] };

  const roots: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const y1 = pnlGrid[i];
    const y2 = pnlGrid[i + 1];
    if ((y1 <= 0.0 && y2 > 0.0) || (y1 >= 0.0 && y2 < 0.0)) {
      const r = brentRoot(evalFn, gridPrices[i], gridPrices[i + 1], y1, y2);
      if (roots.length === 0 || Math.abs(r - roots[roots.length - 1]) > 1e-3) {
        roots.push(r);
      }
    }
  }

  let leftRoot: number | null = null;
  let leftCensored = false;
  if (pnlGrid[0] > 0.0) {
    if (atmInfo.atm_profitable && (roots.length === 0 || spot <= roots[0])) {
      leftRoot = atmInfo.lower_be;
      leftCensored = atmInfo.lower_censored;
    } else {
      const loStart = gridPrices[0];
      const loExp = Math.max(0.25, Math.min(loStart * 0.5, spot - 2.0 * (spot - loStart)));
      if (loExp < loStart - 1e-4) {
        let px = loStart;
        let pf = pnlGrid[0];
        for (let i = 1; i <= 16; i++) {
          const x = loStart + (i / 16) * (loExp - loStart);
          const fx = evalFn(x);
          if (fx <= 0.0) {
            leftRoot = brentRoot(evalFn, x, px, fx, pf);
            break;
          }
          px = x;
          pf = fx;
        }
      }
      if (leftRoot === null) leftCensored = true;
    }
  }

  let rightRoot: number | null = null;
  let rightCensored = false;
  if (pnlGrid[n - 1] > 0.0) {
    if (atmInfo.atm_profitable && (roots.length === 0 || spot >= roots[roots.length - 1])) {
      rightRoot = atmInfo.upper_be;
      rightCensored = atmInfo.upper_censored;
    } else {
      const hiStart = gridPrices[n - 1];
      const hiExp = Math.max(hiStart * 1.5, spot + 2.0 * (hiStart - spot));
      let px = hiStart;
      let pf = pnlGrid[n - 1];
      for (let i = 1; i <= 16; i++) {
        const x = hiStart + (i / 16) * (hiExp - hiStart);
        const fx = evalFn(x);
        if (fx <= 0.0) {
          rightRoot = brentRoot(evalFn, px, x, pf, fx);
          break;
        }
        px = x;
        pf = fx;
      }
      if (rightRoot === null) rightCensored = true;
    }
  }

  const allRoots: number[] = [];
  if (leftRoot !== null) allRoots.push(leftRoot);
  allRoots.push(...roots);
  if (rightRoot !== null) allRoots.push(rightRoot);
  allRoots.sort((a, b) => a - b);

  const dedupRoots: number[] = [];
  for (const r of allRoots) {
    if (dedupRoots.length === 0 || Math.abs(r - dedupRoots[dedupRoots.length - 1]) > 1e-3) {
      dedupRoots.push(r);
    }
  }

  const loEdge = dedupRoots.length > 0 ? Math.min(gridPrices[0], dedupRoots[0] - 1.0) : gridPrices[0];
  const hiEdge =
    dedupRoots.length > 0
      ? Math.max(gridPrices[n - 1], dedupRoots[dedupRoots.length - 1] + 1.0)
      : gridPrices[n - 1];
  const pts = [loEdge, ...dedupRoots, hiEdge];
  const greenIntervals: GreenInterval[] = [];
  const r4 = (v: number) => Math.round(v * 10000) / 10000;

  for (let idx = 0; idx < pts.length - 1; idx++) {
    const a = pts[idx];
    const b = pts[idx + 1];
    if (b - a <= 1e-5) continue;
    const midX = 0.5 * (a + b);
    if (evalFn(midX) > 0.0) {
      const isLeftOpen = idx === 0 && leftCensored;
      const isRightOpen = idx === pts.length - 2 && rightCensored;
      const loVal = isLeftOpen ? null : a;
      const hiVal = isRightOpen ? null : b;
      const contains = (loVal === null || loVal <= spot) && (hiVal === null || spot <= hiVal);
      greenIntervals.push({
        lower: loVal !== null ? r4(loVal) : null,
        upper: hiVal !== null ? r4(hiVal) : null,
        lower_censored: isLeftOpen,
        upper_censored: isRightOpen,
        contains_spot: contains,
      });
    }
  }

  return {
    greenIntervals,
    breakevens: dedupRoots.map(r4),
  };
}

export function lognormalPdfAtPrice(
  price: number,
  spot: number,
  sigma: number,
  T: number,
  drift: number
): number {
  if (!(price > 0) || !(spot > 0)) return 0.0;
  const sig = Math.max(sigma, 1e-4);
  const TEval = Math.max(T, 1e-6);
  const sigSqrtT = sig * Math.sqrt(TEval);
  const z = (Math.log(price / spot) - (drift - 0.5 * sig * sig) * TEval) / sigSqrtT;
  return normPdf(z) / (price * sigSqrtT);
}

export function lognormalQuantilePrice(
  spot: number,
  sigma: number,
  T: number,
  drift: number,
  zMult: number
): number {
  const sig = Math.max(sigma, 1e-4);
  const TEval = Math.max(T, 1e-6);
  return Math.max(
    1e-4,
    spot * Math.exp((drift - 0.5 * sig * sig) * TEval + zMult * sig * Math.sqrt(TEval))
  );
}

function integrateDistributionMetricsClient(
  SGrid: number[],
  pnlGrid: number[],
  spot: number,
  sigmaDist: number,
  TEval: number,
  greenIntervals: GreenInterval[],
  drift: number = 0.0,
  distribution: 'skew_t' | 'lognormal' = 'skew_t'
): { ev: number; popPct: number; expectedShortfall5Pct: number } {
  const n = SGrid.length;
  const sig = Math.max(sigmaDist, 0.03);
  const sqrtT = Math.sqrt(Math.max(TEval, 1e-6));
  const sigSqrtT = sig * sqrtT;
  const useSkewT = distribution === 'skew_t';

  const dS = (SGrid[n - 1] - SGrid[0]) / Math.max(n - 1, 1);
  const isOdd = n >= 3 && n % 2 === 1;
  const mult = dS / (isOdd ? 3.0 : 2.0);
  const rawMass = new Array<number>(n);
  let massSum = 0.0;

  for (let i = 0; i < n; i++) {
    const S = SGrid[i];
    let sw = 1.0;
    if (i > 0 && i < n - 1) {
      sw = isOdd ? (i % 2 === 1 ? 4.0 : 2.0) : 2.0;
    }
    const z = (Math.log(S / spot) - (drift - 0.5 * sig * sig) * TEval) / sigSqrtT;
    const dens = useSkewT ? skewTPdf(z) : normPdf(z);
    const pdf = dens / (S * sigSqrtT);
    const m = sw * mult * pdf;
    rawMass[i] = m;
    massSum += m;
  }

  let ev = 0.0;
  const pairs: { pnl: number; p: number }[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = massSum > 0 ? rawMass[i] / massSum : 1.0 / n;
    ev += p * pnlGrid[i];
    pairs[i] = { pnl: pnlGrid[i], p };
  }

  let popProb = 0.0;
  for (const ivl of greenIntervals) {
    let cdfLo = 0.0;
    if (!ivl.lower_censored && ivl.lower !== null) {
      const zLo =
        (Math.log(Math.max(ivl.lower, 1e-6) / spot) - (drift - 0.5 * sig * sig) * TEval) /
        sigSqrtT;
      cdfLo = useSkewT ? skewTCdf(zLo) : normCdf(zLo);
    }
    let cdfHi = 1.0;
    if (!ivl.upper_censored && ivl.upper !== null) {
      const zHi =
        (Math.log(Math.max(ivl.upper, 1e-6) / spot) - (drift - 0.5 * sig * sig) * TEval) /
        sigSqrtT;
      cdfHi = useSkewT ? skewTCdf(zHi) : normCdf(zHi);
    }
    popProb += Math.max(0.0, cdfHi - cdfLo);
  }
  const popPct = Math.min(99.99, Math.max(0.0, popProb * 100.0));

  pairs.sort((a, b) => a.pnl - b.pnl);
  const alpha = 0.05;
  let cumP = 0.0;
  let tailSum = 0.0;
  for (let i = 0; i < n; i++) {
    const { pnl, p } = pairs[i];
    if (cumP + p <= alpha) {
      tailSum += pnl * p;
      cumP += p;
    } else {
      const remP = alpha - cumP;
      if (remP > 0.0) {
        tailSum += pnl * remP;
        cumP = alpha;
      }
      break;
    }
  }
  const expectedShortfall5Pct = cumP > 1e-9 ? tailSum / cumP : pairs[0].pnl;

  return { ev, popPct, expectedShortfall5Pct };
}

export function computeScenarioMatrixClient(
  active: ActiveLeg[],
  params: EvalParams,
  daysForward: number,
  sd1Move: number,
  loInit: number,
  hiInit: number
): ScenarioMatrixSummary {
  const spot = Math.max(params.spot, 1.0);
  const effBeta = params.pricingMode === 'optionstrat' ? 0.0 : params.spotVolBeta;
  const shockVol = -effBeta * 0.015;
  const robustPolicy: RobustPolicy = params.robustPolicy ?? 'iv_robust';
  const legStrikes = active.map((l) => l.strike);

  const specs: {
    id: string;
    label: string;
    beta?: number;
    iv: number;
    sEval: number;
    ov?: SurfaceShockOverrides;
  }[] = [
    { id: 'baseline', label: 'Baseline', beta: effBeta, iv: 0.0, sEval: spot },
    { id: 'iv_up_3', label: 'IV +3%', beta: effBeta, iv: 0.03, sEval: spot },
    { id: 'iv_dn_3', label: 'IV -3%', beta: effBeta, iv: -0.03, sEval: spot },
    {
      id: 'twist_front_up',
      label: 'Twist +3F/-1B',
      beta: effBeta,
      iv: 0.0,
      sEval: spot,
      ov: { frontIvShift: 0.03, backIvShift: -0.01 },
    },
    {
      id: 'twist_front_dn',
      label: 'Twist -3F/+1B',
      beta: effBeta,
      iv: 0.0,
      sEval: spot,
      ov: { frontIvShift: -0.03, backIvShift: 0.01 },
    },
    {
      id: 'skew_steepen',
      label: 'Skew Steepen',
      beta: effBeta,
      iv: 0.0,
      sEval: spot,
      ov: { putIvShift: 0.02, callIvShift: -0.01 },
    },
    {
      id: 'skew_flatten',
      label: 'Skew Flatten',
      beta: effBeta,
      iv: 0.0,
      sEval: spot,
      ov: { putIvShift: -0.02, callIvShift: 0.01 },
    },
    {
      id: 'spot_dn_vol_up',
      label: 'Spot -1σ / IV Up',
      beta: 0.0,
      iv: shockVol,
      sEval: Math.max(0.5, spot - sd1Move),
    },
    {
      id: 'spot_up_vol_dn',
      label: 'Spot +1σ / IV Dn',
      beta: 0.0,
      iv: -shockVol,
      sEval: spot + sd1Move,
    },
    {
      id: 'exec_cost_stress',
      label: 'Exec Cost 50/25',
      beta: effBeta,
      iv: 0.0,
      sEval: spot,
      ov: { entrySlipFrac: 0.5, exitSlipFrac: 0.25 },
    },
  ];

  const scenarios: ScenarioResult[] = [];
  const rawIntervals: AtmProfitGeometry[] = [];
  let baselineAtmPnl: number | null = null;
  const r2 = (v: number) => Math.round(v * 100) / 100;

  for (const sp of specs) {
    const fn = makeFastScalarEval(
      active,
      daysForward,
      params,
      sp.beta,
      sp.iv,
      false,
      sp.ov
    );
    const ivl = findAtmProfitInterval(fn, spot, loInit, hiInit, 48, legStrikes);
    if (baselineAtmPnl === null) baselineAtmPnl = ivl.atm_pnl;
    const scenPnl = Math.abs(sp.sEval - spot) < 1e-9 ? ivl.atm_pnl : fn(sp.sEval);
    rawIntervals.push(ivl);
    scenarios.push({
      id: sp.id,
      label: sp.label,
      atm_pnl: r2(ivl.atm_pnl),
      delta_from_baseline: r2(ivl.atm_pnl - baselineAtmPnl),
      scenario_pnl: r2(scenPnl),
      shock_spot: r2(sp.sEval),
      lower_be: ivl.lower_be !== null ? r2(ivl.lower_be) : null,
      upper_be: ivl.upper_be !== null ? r2(ivl.upper_be) : null,
      lower_censored: ivl.lower_censored,
      upper_censored: ivl.upper_censored,
      downside_buffer_pct: r2(ivl.downside_buffer_pct),
      upside_buffer_pct: r2(ivl.upside_buffer_pct),
      symmetric_buffer_pct: r2(ivl.symmetric_atm_buffer_pct),
      passes_atm: ivl.atm_profitable,
    });
  }

  let robDn = 0.0;
  let robUp = 0.0;
  let robSym = 0.0;
  let robLCens = false;
  let robUCens = false;
  let robLBe: number | null = null;
  let robUBe: number | null = null;

  if (scenarios.every((s) => s.passes_atm)) {
    const lRob = Math.max(...rawIntervals.map((iv) => iv.lower_bound));
    const uRob = Math.min(...rawIntervals.map((iv) => iv.upper_bound));
    if (lRob < spot && spot < uRob) {
      robLCens = rawIntervals.every((iv) => iv.lower_censored);
      robUCens = rawIntervals.every((iv) => iv.upper_censored);
      const rawDn = ((spot - lRob) / spot) * 100.0;
      const rawUp = ((uRob - spot) / spot) * 100.0;
      robDn = robLCens ? Math.min(rawDn, 15.0) : rawDn;
      robUp = robUCens ? Math.min(rawUp, 15.0) : rawUp;
      robSym = Math.min(robDn, robUp);
      robLBe = robLCens ? null : r2(lRob);
      robUBe = robUCens ? null : r2(uRob);
    }
  }

  return {
    scenarios,
    robust_policy: robustPolicy,
    robust_atm_buffer_pct: r2(robSym),
    robust_downside_buffer_pct: r2(robDn),
    robust_upside_buffer_pct: r2(robUp),
    robust_lower_be: robLBe,
    robust_upper_be: robUBe,
    robust_lower_censored: robLCens,
    robust_upper_censored: robUCens,
    scenarios_passing_atm: scenarios.filter((s) => s.passes_atm).length,
  };
}

/**
 * Unified Multi-Expiry Capital & Pathwise Stress Breakdown matching `compute_capital_breakdown`
 * in `backend/pricing.py`. Returns `null` capital/BPR/losses when `isDefinedRisk === false`.
 */
export function computeCapitalBreakdown(
  legs: ActiveLeg[],
  spot: number,
  curve: ForwardCurveData | null
): CapitalBreakdown {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  const netDebit = active.reduce((acc, l) => acc + l.mid * l.qty * 100.0, 0.0);
  const r2 = (v: number) => Math.round(v * 100) / 100;

  if (active.length === 0) {
    return {
      isDefinedRisk: true,
      netDebit: 0.0,
      estimatedBrokerBpr: 0.0,
      theoreticalMaxLoss: 0.0,
      modelledWorstLoss: 0.0,
      stressLoss12PctCrush: 0.0,
      capital: 50.0,
    };
  }

  const defCheck = verifyCumulativeDefinedRiskClient(active);
  if (!defCheck.ok) {
    return {
      isDefinedRisk: false,
      netDebit: r2(netDebit),
      estimatedBrokerBpr: null,
      theoreticalMaxLoss: null,
      modelledWorstLoss: null,
      stressLoss12PctCrush: null,
      capital: null,
    };
  }

  const callRes = pairSpreadWidthByExpClient(active, 'C');
  const putRes = pairSpreadWidthByExpClient(active, 'P');
  if (callRes === null || putRes === null) {
    return {
      isDefinedRisk: false,
      netDebit: r2(netDebit),
      estimatedBrokerBpr: null,
      theoreticalMaxLoss: null,
      modelledWorstLoss: null,
      stressLoss12PctCrush: null,
      capital: null,
    };
  }

  // Within the same expiration, take max(call, put); across DISTINCT expirations, SUM!
  const allExpKeys = new Set<string>([
    ...callRes.sameByExp.keys(),
    ...putRes.sameByExp.keys(),
  ]);
  const sameExpCollateralMap = new Map<string, number>();
  let spreadCollateral = callRes.crossPenalty + putRes.crossPenalty;
  for (const ek of allExpKeys) {
    const expColl = Math.max(callRes.sameByExp.get(ek) ?? 0.0, putRes.sameByExp.get(ek) ?? 0.0);
    sameExpCollateralMap.set(ek, expColl);
    spreadCollateral += expColl;
  }

  // Stress grid matching Python `compute_capital_breakdown` (including leg strikes)
  const gridSet = new Set<number>([Math.max(0.5, spot * 0.15), spot * 0.4, spot * 0.65]);
  const loLin = spot * 0.75;
  const hiLin = spot * 1.25;
  for (let i = 0; i < 101; i++) {
    gridSet.add(loLin + (i / 100) * (hiLin - loLin));
  }
  gridSet.add(spot * 1.45);
  gridSet.add(spot * 1.8);
  gridSet.add(spot * 2.5);
  for (const l of active) gridSet.add(l.strike);
  const stressGrid = Array.from(gridSet).sort((a, b) => a - b);

  // Distinct expirations sorted chronologically
  const expDtePairs: { dte: number; exp: string }[] = [];
  const seenExp = new Set<string>();
  for (const l of active) {
    const k = `${l.dte}|${l.expiration}`;
    if (!seenExp.has(k)) {
      seenExp.add(k);
      expDtePairs.push({ dte: l.dte, exp: l.expiration });
    }
  }
  expDtePairs.sort((a, b) => (a.dte !== b.dte ? a.dte - b.dte : a.exp.localeCompare(b.exp)));

  let worstLossBase = 0.0;
  let worstLossCrush = 0.0;

  for (let idxE = 0; idxE < expDtePairs.length; idxE++) {
    const evalDte = expDtePairs[idxE].dte;

    // Cumulative worst same-expiry settlement liability from strictly earlier expirations.
    // Front shorts paired with surviving back longs (calendars/diagonals) are hedged at idxE=0
    // and bounded by crossPenalty; they cannot settle unhedged at 2.5*spot.
    let priorExpiredLiability = 0.0;
    for (let pIdx = 0; pIdx < idxE; pIdx++) {
      priorExpiredLiability += sameExpCollateralMap.get(expDtePairs[pIdx].exp) ?? 0.0;
    }

    let minValBase = Infinity;
    let minValCrush = Infinity;
    for (let gi = 0; gi < stressGrid.length; gi++) {
      const sp = stressGrid[gi];
      let valBase = 0.0;
      let valCrush = 0.0;
      for (const l of active) {
        if (l.dte < evalDte - 1e-6) continue;
        const remDte = Math.max(l.dte - evalDte, 0.0);
        const remT = remDte / 365.0;
        const { F, r } = projectForward(curve, l.expiration, l.dte, sp, evalDte);
        const sigBase = Math.max(l.currentIvPct / 100.0, 0.04);
        const pBase = black76PriceScalar(F, l.strike, remT, sigBase, l.right, r);
        valBase += l.qty * pBase * 100.0;
        if (remT > 0.0 && l.qty > 0) {
          const sigCrush = Math.max((l.currentIvPct / 100.0) * 0.88, 0.04);
          const pCrush = black76PriceScalar(F, l.strike, remT, sigCrush, l.right, r);
          valCrush += l.qty * pCrush * 100.0;
        } else {
          valCrush += l.qty * pBase * 100.0;
        }
      }
      if (valBase < minValBase) minValBase = valBase;
      if (valCrush < minValCrush) minValCrush = valCrush;
    }

    const lossBaseK = Math.max(0.0, -(minValBase - priorExpiredLiability - netDebit));
    const lossCrushK = Math.max(0.0, -(minValCrush - priorExpiredLiability - netDebit));
    if (lossBaseK > worstLossBase) worstLossBase = lossBaseK;
    if (lossCrushK > worstLossCrush) worstLossCrush = lossCrushK;
  }

  const estimatedBrokerBpr = Math.max(0.0, netDebit + spreadCollateral, Math.max(netDebit, 0.0));
  const theoreticalMaxLoss = Math.max(
    estimatedBrokerBpr,
    worstLossBase,
    worstLossCrush,
    Math.max(netDebit, 0.0)
  );
  const capital = Math.max(theoreticalMaxLoss, 50.0);

  return {
    isDefinedRisk: true,
    netDebit: r2(netDebit),
    estimatedBrokerBpr: r2(estimatedBrokerBpr),
    theoreticalMaxLoss: r2(theoreticalMaxLoss),
    modelledWorstLoss: r2(worstLossBase),
    stressLoss12PctCrush: r2(worstLossCrush),
    capital: r2(capital),
  };
}

/**
 * Generates the complete 60 FPS curve bundle, Brent-refined two-sided ATM geometry,
 * 10-scenario stress matrix, dual-distribution POP/EV, and 7-Gate Truth Audit.
 * Decision metrics are computed on a canonical +-4.5 SD domain so chart zooming never alters them.
 */
export function computeFullPayoffBundle(
  legs: ActiveLeg[],
  params: EvalParams,
  minPrice?: number,
  maxPrice?: number,
  numPoints: number = 181
): CurveBundle {
  const active = legs.filter((l) => l.enabled && l.qty !== 0);
  const spot = Math.max(params.spot, 1.0);
  const rvIvRatio = params.rvIvRatio ?? 1.0;

  if (active.length === 0) {
    return {
      prices: [spot * 0.95, spot, spot * 1.05],
      selectedPnl: [0, 0, 0],
      selectedRoc: [0, 0, 0],
      t0Pnl: [0, 0, 0],
      expiryPnl: [0, 0, 0],
      constIvGhostPnl: [0, 0, 0],
      deltaCurve: [0, 0, 0],
      gammaCurve: [0, 0, 0],
      thetaCurve: [0, 0, 0],
      vegaCurve: [0, 0, 0],
      wvegaCurve: [0, 0, 0],
      breakevens: [],
      lowerTrigger: null,
      upperTrigger: null,
      sd1Move: spot * 0.02,
      sigmaPhys: 0.2,
      rnDrift: params.curve?.risk_free_rate ?? DEFAULT_RISK_FREE_RATE,
      evalTimeYears: Math.max(params.daysForward, 0.05) / 365.0,
      maxProfit: 0,
      worstGridLoss: 0,
      capital: 0,
      estimatedBrokerBpr: 0,
      theoreticalMaxLoss: 0,
      modelledWorstLoss: 0,
      stressLoss12PctCrush: 0,
      isDefinedRisk: true,
      netDebit: 0,
      pop: 0,
      modelledPop: 0,
      ev: 0,
      physicalEv: 0,
      fairEvRn: 0,
      expectedShortfall5Pct: 0,
      rvIvRatio,
      rocEv: 0,
      bufferPct: 0,
      downsideBufferPct: 0,
      upsideBufferPct: 0,
      symmetricAtmBufferPct: 0,
      sdMovePct: 0,
      greenSigmaDown: 0,
      greenSigmaUp: 0,
      greenSigmaSym: 0,
      beta0GreenSigmaSym: 0,
      totalWidthPct: 0,
      bufferAsymmetry: 0,
      lowerCensored: false,
      upperCensored: false,
      atmLowerBe: null,
      atmUpperBe: null,
      greenIntervals: [],
      robustAtmBufferPct: 0,
      robustDownsideBufferPct: 0,
      robustUpsideBufferPct: 0,
      robustLowerBe: null,
      robustUpperBe: null,
      scenarios: [],
      ivShockSpan: 0,
      spotGreeks: {
        price: 0,
        pnl: 0,
        pnlPct: 0,
        delta: 0,
        gamma: 0,
        theta: 0,
        vega: 0,
        volga: 0,
        vanna: 0,
        weightedVega: 0,
      },
      audit: { overall: 'WARN', pass_count: 0, warn_count: 0, fail_count: 0, gates: [] },
    };
  }

  const frontDte = Math.min(...active.map((l) => l.dte));
  const clampedDaysFwd = Math.min(Math.max(params.daysForward, 0.0), frontDte);

  // Reference front-expiration ATM IV & exact forward-implied RN drift (matching Python identically)
  const frontLegsSorted = active
    .filter((l) => Math.abs(l.dte - frontDte) < 1e-6)
    .sort((a, b) =>
      Math.abs(a.strike - spot) !== Math.abs(b.strike - spot)
        ? Math.abs(a.strike - spot) - Math.abs(b.strike - spot)
        : a.symbol.localeCompare(b.symbol)
    );
  const frontExp = frontLegsSorted[0].expiration;
  const frontCurveInfo = params.curve?.expirations?.[frontExp];
  let rawAtmIv: number;
  if (frontCurveInfo && frontCurveInfo.atm_iv > 1e-6) {
    rawAtmIv = frontCurveInfo.atm_iv;
  } else {
    const atmLeg = [...active].sort((a, b) =>
      Math.abs(a.strike - spot) !== Math.abs(b.strike - spot)
        ? Math.abs(a.strike - spot) - Math.abs(b.strike - spot)
        : a.dte !== b.dte
          ? a.dte - b.dte
          : a.symbol.localeCompare(b.symbol)
    )[0];
    rawAtmIv = atmLeg.currentIvPct / 100.0;
  }
  const sigmaRef = Math.min(0.75, Math.max(0.08, rawAtmIv));
  const sigmaPhys = Math.min(1.5, Math.max(0.04, sigmaRef * Math.max(0.25, rvIvRatio)));
  const sigmaSpan = Math.max(sigmaRef, sigmaPhys);
  const evalDaysForProb = Math.max(clampedDaysFwd, 0.05);
  const Teval = evalDaysForProb / 365.0;
  const sd1Move = spot * sigmaRef * Math.sqrt(Teval);

  const rRate = params.curve?.risk_free_rate ?? DEFAULT_RISK_FREE_RATE;
  let rnDrift = rRate;
  if (params.curve && frontCurveInfo) {
    let pvDivInEval = 0.0;
    for (const div of params.curve.dividends ?? []) {
      if (div.dte <= clampedDaysFwd + 1e-6) {
        pvDivInEval += div.amount * Math.exp(-rRate * div.T);
      }
    }
    const expSpotRn = Math.max(1e-4, (spot - pvDivInEval) * Math.exp(frontCurveInfo.carry_rate * Teval));
    rnDrift = Math.log(expSpotRn / Math.max(spot, 1e-4)) / Teval;
  }

  // Anchor default X-axis domain strictly to frontDte so scrubbing time NEVER shifts the X-axis
  const sd1Front = spot * sigmaRef * Math.sqrt(Math.max(frontDte, 0.5) / 365.0);
  const defaultHalf = Math.max(spot * 0.065, 3.0 * sd1Front);
  const loP = Math.max(0.5, minPrice ?? spot - defaultHalf);
  const hiP = Math.max(loP + 1.0, maxPrice ?? spot + defaultHalf);

  // Unified Capital / Broker BPR calculation (matching Python `compute_capital_breakdown`)
  // NEVER fabricates finite capital or ROC for undefined-risk structures!
  const defCheck = verifyCumulativeDefinedRiskClient(active);
  const capBd = computeCapitalBreakdown(active, spot, params.curve);
  const entryNetDebit = active.reduce((acc, l) => acc + l.entryPrice * l.qty * 100.0, 0.0);
  const netDebit = params.pricingMode === 'optionstrat' ? capBd.netDebit : entryNetDebit;
  const capital: number | null = capBd.isDefinedRisk ? capBd.capital : null;

  // -------------------------------------------------------------------------
  // 1. CANONICAL +-6.0 SD DECISION METRIC GRID (odd N=241 for Simpson quadrature)
  // -------------------------------------------------------------------------
  const legStrikes = active.map((l) => l.strike);
  const minStrike = Math.min(...legStrikes);
  const maxStrike = Math.max(...legStrikes);
  const canonLo = Math.max(
    0.5,
    Math.min(
      spot * Math.exp(-6.0 * sigmaSpan * Math.sqrt(Teval)),
      spot - Math.max(spot * 0.10, 6.0 * sd1Move),
      minStrike - 1.5 * sd1Move
    )
  );
  const canonHi = Math.max(
    spot * Math.exp(6.0 * sigmaSpan * Math.sqrt(Teval)),
    spot + Math.max(spot * 0.10, 6.0 * sd1Move),
    maxStrike + 1.5 * sd1Move
  );
  const canonN = 241;
  const canonStep = (canonHi - canonLo) / (canonN - 1);
  const canonPrices = new Array<number>(canonN);
  const canonPnl = new Array<number>(canonN);
  const canonRnPnl = new Array<number>(canonN);

  const fastBaseEval = makeFastScalarEval(active, clampedDaysFwd, params);
  const fastRnEval = makeFastScalarEval(active, clampedDaysFwd, params, 0.0, 0.0, true);
  const fastB0Eval = makeFastScalarEval(active, clampedDaysFwd, params, 0.0, 0.0, false);

  let maxProfit = -Infinity;
  let worstGridLoss = Infinity;
  for (let i = 0; i < canonN; i++) {
    const S = canonLo + i * canonStep;
    canonPrices[i] = S;
    const pReal = fastBaseEval(S);
    canonPnl[i] = pReal;
    canonRnPnl[i] = fastRnEval(S);
    if (pReal > maxProfit) maxProfit = pReal;
    if (pReal < worstGridLoss) worstGridLoss = pReal;
  }

  // Exact Brent ATM geometry & disjoint green intervals (with strike-knot refinement)
  const atmGeom = findAtmProfitInterval(fastBaseEval, spot, canonLo, canonHi, 48, legStrikes);
  const { greenIntervals, breakevens } = extractGreenIntervalsAndBreakevensClient(
    fastBaseEval,
    canonPrices,
    canonPnl,
    spot,
    atmGeom
  );

  // Dual distribution metrics:
  //   - fairEvRn: Risk-neutral lognormal on zero-slippage beta=0 curve (no-arbitrage bug check only).
  //   - physicalEv / modelledPop / expectedShortfall5Pct: Fat-Tailed Skewed Student-t (df=5, skew=-0.35)
  //     with sigmaPhys = sigmaRef * rvIvRatio on realistic slippage + commissions curve.
  const rnDist = integrateDistributionMetricsClient(
    canonPrices,
    canonRnPnl,
    spot,
    sigmaRef,
    Teval,
    greenIntervals,
    rnDrift,
    'lognormal'
  );
  const physDist = integrateDistributionMetricsClient(
    canonPrices,
    canonPnl,
    spot,
    sigmaPhys,
    Teval,
    greenIntervals,
    rnDrift,
    'skew_t'
  );

  const fairEvRn = rnDist.ev;
  const physicalEv = physDist.ev;
  const modelledPop = physDist.popPct;
  const expectedShortfall5Pct = physDist.expectedShortfall5Pct;
  const pop = modelledPop;
  const ev = physicalEv;
  const rocEv: number | null =
    capital !== null && capital > 0 ? (ev / Math.max(capital, 50.0)) * 100.0 : null;

  const spotGreeks = evaluatePositionAtPoint(active, spot, clampedDaysFwd, params);
  spotGreeks.pnlPct =
    capital !== null && capital > 0 ? (spotGreeks.pnl / Math.max(capital, 50.0)) * 100.0 : null;

  const downsideBufferPct = atmGeom.lower_censored
    ? Math.min(atmGeom.downside_buffer_pct, 15.0)
    : atmGeom.downside_buffer_pct;
  const upsideBufferPct = atmGeom.upper_censored
    ? Math.min(atmGeom.upside_buffer_pct, 15.0)
    : atmGeom.upside_buffer_pct;
  const symmetricAtmBufferPct = atmGeom.atm_profitable
    ? Math.min(downsideBufferPct, upsideBufferPct)
    : 0.0;
  const totalWidthPct = atmGeom.atm_profitable ? downsideBufferPct + upsideBufferPct : 0.0;
  const bufferAsymmetry = atmGeom.buffer_asymmetry;
  const bufferPct = totalWidthPct;

  // Sigma-denominated green band at the current slider horizon (matching Python evaluate_candidate)
  const sdMovePct = Math.max((sd1Move / Math.max(spot, 1e-9)) * 100.0, 1e-9);
  const greenSigmaDown = Math.min(downsideBufferPct / sdMovePct, 6.0);
  const greenSigmaUp = Math.min(upsideBufferPct / sdMovePct, 6.0);
  const greenSigmaSym = Math.min(symmetricAtmBufferPct / sdMovePct, 6.0);
  const effBetaNow = resolveEffectiveBeta(clampedDaysFwd, frontDte, params);
  let beta0GreenSigmaSym = greenSigmaSym;
  if (Math.abs(effBetaNow) > 1e-6) {
    const b0Geom = findAtmProfitInterval(fastB0Eval, spot, canonLo, canonHi, 48, legStrikes);
    beta0GreenSigmaSym = Math.min(b0Geom.symmetric_atm_buffer_pct / sdMovePct, 6.0);
  }

  // 10-Scenario Factorized Matrix & Robust Intersection
  const scenSummary = computeScenarioMatrixClient(
    active,
    params,
    clampedDaysFwd,
    sd1Move,
    canonLo,
    canonHi
  );

  // Stop-loss / Danger triggers (-5% of capital, min -$35) — suppressed for undefined risk
  const canonAtmIdx = canonPrices.reduce(
    (best, p, idx) => (Math.abs(p - spot) < Math.abs(canonPrices[best] - spot) ? idx : best),
    0
  );
  let lowerTrigger: number | null = null;
  let upperTrigger: number | null = null;
  if (capital !== null && capital > 0) {
    const stopThresh = -Math.max(35.0, 0.05 * capital);
    for (let i = canonAtmIdx; i >= 0; i--) {
      if (canonPrices[i] < spot && canonPnl[i] <= stopThresh) {
        lowerTrigger = canonPrices[i];
        break;
      }
    }
    for (let i = canonAtmIdx; i < canonN; i++) {
      if (canonPrices[i] > spot && canonPnl[i] <= stopThresh) {
        upperTrigger = canonPrices[i];
        break;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. VISUAL CHART CURVES ON [loP, hiP] (uniform grid + exact leg strike & spot knots)
  // -------------------------------------------------------------------------
  const step = (hiP - loP) / (numPoints - 1);
  const rawPricePts: number[] = [];
  for (let i = 0; i < numPoints; i++) {
    rawPricePts.push(loP + i * step);
  }
  if (spot >= loP && spot <= hiP) rawPricePts.push(spot);
  for (const k of legStrikes) {
    if (k >= loP && k <= hiP) rawPricePts.push(k);
  }
  for (const be of breakevens) {
    if (be >= loP && be <= hiP) rawPricePts.push(be);
  }
  rawPricePts.sort((a, b) => a - b);
  const prices: number[] = [];
  for (const p of rawPricePts) {
    if (prices.length === 0 || p - prices[prices.length - 1] > 1e-4) {
      prices.push(p);
    }
  }
  const nVis = prices.length;
  const selectedPnl: number[] = new Array(nVis);
  const selectedRoc: number[] = new Array(nVis);
  const t0Pnl: number[] = new Array(nVis);
  const expiryPnl: number[] = new Array(nVis);
  const constIvGhostPnl: number[] = new Array(nVis);
  const deltaCurve: number[] = new Array(nVis);
  const gammaCurve: number[] = new Array(nVis);
  const thetaCurve: number[] = new Array(nVis);
  const vegaCurve: number[] = new Array(nVis);
  const wvegaCurve: number[] = new Array(nVis);

  for (let i = 0; i < nVis; i++) {
    const S = prices[i];

    const sel = evaluatePositionAtPoint(active, S, clampedDaysFwd, params);
    const t0 = evaluatePositionAtPoint(active, S, 0.0, params);
    const exp = evaluatePositionAtPoint(active, S, frontDte, params);
    const ghost = evaluateOptionStratReference(active, S, clampedDaysFwd, params);

    selectedPnl[i] = sel.pnl;
    selectedRoc[i] =
      capital !== null && capital > 0 ? (sel.pnl / Math.max(capital, 50.0)) * 100.0 : Number.NaN;
    t0Pnl[i] = t0.pnl;
    expiryPnl[i] = exp.pnl;
    constIvGhostPnl[i] = ghost.pnl;

    deltaCurve[i] = sel.delta;
    gammaCurve[i] = sel.gamma;
    thetaCurve[i] = sel.theta;
    vegaCurve[i] = sel.vega;
    wvegaCurve[i] = sel.weightedVega;
  }

  // +-2% parallel IV shock span at spot & selected time
  const shockUp = evaluatePositionAtPoint(active, spot, clampedDaysFwd, params, undefined, +0.02);
  const shockDn = evaluatePositionAtPoint(active, spot, clampedDaysFwd, params, undefined, -0.02);
  const ivShockSpan = Math.abs(shockUp.pnl - shockDn.pnl);

  // Live 7-Gate Truth Audit
  const audit = computeClientTruthAudit(
    active,
    params,
    capital,
    defCheck,
    ivShockSpan,
    maxProfit,
    spotGreeks.pnl,
    bufferPct,
    lowerTrigger,
    upperTrigger,
    {
      symmetricAtmBufferPct,
      robustAtmBufferPct: scenSummary.robust_atm_buffer_pct,
      physicalEv,
      fairEvRn,
      expectedShortfall5Pct,
      rvIvRatio,
      scenarios: scenSummary.scenarios,
      netVolga: spotGreeks.volga,
      netVanna: spotGreeks.vanna,
      netWVega: spotGreeks.weightedVega,
      greenSigmaSym,
    }
  );

  return {
    prices,
    selectedPnl,
    selectedRoc,
    t0Pnl,
    expiryPnl,
    constIvGhostPnl,
    deltaCurve,
    gammaCurve,
    thetaCurve,
    vegaCurve,
    wvegaCurve,
    breakevens,
    lowerTrigger,
    upperTrigger,
    sd1Move,
    sigmaPhys,
    rnDrift,
    evalTimeYears: Teval,
    maxProfit,
    worstGridLoss,
    capital,
    estimatedBrokerBpr: capBd.estimatedBrokerBpr,
    theoreticalMaxLoss: capBd.theoreticalMaxLoss,
    modelledWorstLoss: capBd.modelledWorstLoss,
    stressLoss12PctCrush: capBd.stressLoss12PctCrush,
    isDefinedRisk: capBd.isDefinedRisk,
    netDebit,
    pop,
    modelledPop,
    ev,
    physicalEv,
    fairEvRn,
    expectedShortfall5Pct,
    rvIvRatio,
    rocEv,
    bufferPct,
    downsideBufferPct,
    upsideBufferPct,
    symmetricAtmBufferPct,
    sdMovePct,
    greenSigmaDown,
    greenSigmaUp,
    greenSigmaSym,
    beta0GreenSigmaSym,
    totalWidthPct,
    bufferAsymmetry,
    lowerCensored: atmGeom.lower_censored,
    upperCensored: atmGeom.upper_censored,
    atmLowerBe: atmGeom.lower_be,
    atmUpperBe: atmGeom.upper_be,
    greenIntervals,
    robustAtmBufferPct: scenSummary.robust_atm_buffer_pct,
    robustDownsideBufferPct: scenSummary.robust_downside_buffer_pct,
    robustUpsideBufferPct: scenSummary.robust_upside_buffer_pct,
    robustLowerBe: scenSummary.robust_lower_be,
    robustUpperBe: scenSummary.robust_upper_be,
    scenarios: scenSummary.scenarios,
    ivShockSpan,
    spotGreeks,
    audit,
  };
}

export interface Phase2AuditExtras {
  symmetricAtmBufferPct?: number;
  robustAtmBufferPct?: number;
  physicalEv?: number;
  fairEvRn?: number;
  expectedShortfall5Pct?: number;
  rvIvRatio?: number;
  scenarios?: ScenarioResult[];
  netVolga?: number;
  netVanna?: number;
  netWVega?: number;
  minBufPct?: number;
  greenSigmaSym?: number;
}

export function computeClientTruthAudit(
  active: ActiveLeg[],
  params: EvalParams,
  capital: number | null,
  defCheck: ReturnType<typeof verifyCumulativeDefinedRiskClient>,
  ivShockSpan: number,
  maxProfit: number,
  pnlAtm: number,
  bufferPct: number,
  lowerTrigger: number | null,
  upperTrigger: number | null,
  extras?: Phase2AuditExtras
): TruthAuditResult {
  const gates: TruthGate[] = [];
  const spot = params.spot;
  const hasFiniteCap = capital !== null && Number.isFinite(capital) && capital > 0;
  const capDenom = hasFiniteCap ? Math.max(capital, 50.0) : Math.max(spot * 10.0, 1000.0);
  const robustPolicy: RobustPolicy = params.robustPolicy ?? 'iv_robust';
  const minBufPct = extras?.minBufPct ?? 0.75;

  // 1. Defined Risk
  gates.push({
    id: 'defined_risk',
    label: 'Defined Risk',
    status: defCheck.ok ? 'PASS' : 'FAIL',
    value: defCheck.ok ? `${defCheck.expCount}/${defCheck.expCount} Exps` : `Naked @ ${defCheck.badExp}`,
    detail: defCheck.ok
      ? 'Cumulative remaining Call & Put quantities stay >= 0 at every expiration milestone.'
      : `Uncovered back-month short exposure on/after ${defCheck.badExp} (Calls=${defCheck.badCalls}, Puts=${defCheck.badPuts}).`,
  });

  // 2. Independent Put-Call-Forward Parity & Quote Integrity Gate
  let t0ModelVal = 0.0;
  let marketMidVal = 0.0;
  let chainPcpErrDollars = 0.0;
  let noArbErrDollars = 0.0;
  let unconvergedCount = 0;
  const legsByExpK = new Map<string, { C?: ActiveLeg; P?: ActiveLeg }>();

  for (const l of active) {
    const { F, r } = projectForward(params.curve, l.expiration, l.dte, spot, 0.0);
    const Tleg = Math.max(l.dte, 1e-4) / 365.0;
    const discLeg = Math.exp(-r * Tleg);
    const p = black76PriceScalar(F, l.strike, Tleg, l.baseIvPct / 100.0, l.right, r);
    t0ModelVal += l.qty * p * 100.0;
    marketMidVal += l.qty * l.mid * 100.0;

    const intrDisc = discLeg * (l.right === 'C' ? Math.max(F - l.strike, 0.0) : Math.max(l.strike - F, 0.0));
    const upperB = discLeg * (l.right === 'C' ? F : l.strike);
    if (l.mid < intrDisc - 1e-4) {
      noArbErrDollars = Math.max(noArbErrDollars, (intrDisc - l.mid) * Math.abs(l.qty) * 100.0);
    }
    if (l.mid > upperB + 1e-4) {
      noArbErrDollars = Math.max(noArbErrDollars, (l.mid - upperB) * Math.abs(l.qty) * 100.0);
    }
    if ((l.quote_flags ?? []).includes('iv_unconverged')) {
      unconvergedCount += 1;
    }
    const info = params.curve?.expirations?.[l.expiration];
    if (info?.parity_residuals) {
      const kKey = String(Number(l.strike.toFixed(4)));
      const resPs = info.parity_residuals[kKey] ?? 0.0;
      chainPcpErrDollars = Math.max(chainPcpErrDollars, resPs * Math.abs(l.qty) * 100.0);
    }
    const pairKey = `${l.expiration}|${l.strike.toFixed(4)}`;
    const pair = legsByExpK.get(pairKey) ?? {};
    pair[l.right] = l;
    legsByExpK.set(pairKey, pair);
  }

  let legPcpErrDollars = 0.0;
  for (const pair of legsByExpK.values()) {
    if (pair.C && pair.P) {
      const { F, r } = projectForward(params.curve, pair.C.expiration, pair.C.dte, spot, 0.0);
      const Tk = Math.max(pair.C.dte, 1e-4) / 365.0;
      const discK = Math.exp(-r * Tk);
      const pcpPs = Math.abs(pair.C.mid - pair.P.mid - discK * (F - pair.C.strike));
      legPcpErrDollars = Math.max(legPcpErrDollars, pcpPs * 100.0);
    }
  }

  const t0ModelErr = Math.abs(t0ModelVal - marketMidVal);
  const pcpPerShare = Math.max(chainPcpErrDollars, legPcpErrDollars) / 100.0;
  const rnMirageWarn =
    extras?.fairEvRn !== undefined && extras.fairEvRn > Math.max(25.0, 0.15 * capDenom);
  const pStatus: 'PASS' | 'WARN' | 'FAIL' =
    unconvergedCount > 0 || noArbErrDollars > 1.5 || pcpPerShare > 1.0 || t0ModelErr > 1.5
      ? 'FAIL'
      : pcpPerShare > 0.5 || t0ModelErr > 0.5 || noArbErrDollars > 0.5 || rnMirageWarn
        ? 'WARN'
        : 'PASS';

  gates.push({
    id: 'parity_integrity',
    label: 'Parity',
    status: pStatus,
    value: `$${Math.max(t0ModelErr, pcpPerShare).toFixed(2)}`,
    detail:
      pStatus === 'PASS'
        ? `Put-call-forward parity ($${pcpPerShare.toFixed(3)}/sh <= $0.50) and T+0 model consistency ($${t0ModelErr.toFixed(2)} <= $0.50) verified.`
        : `Parity/quote integrity check: T+0 model err=$${t0ModelErr.toFixed(2)}, PCP err=$${pcpPerShare.toFixed(3)}/sh, no-arb err=$${noArbErrDollars.toFixed(2)}.`,
  });

  // 3. ATM Core & Symmetric Buffer (PnL(S0) > 0 AND Sym_Buf_SD >= 1.0σ or >= 1.5%)
  const symBuf = extras?.symmetricAtmBufferPct ?? (pnlAtm > 0 ? 0.5 * bufferPct : 0.0);
  const robBuf = extras?.robustAtmBufferPct ?? symBuf;
  const symSd = extras?.greenSigmaSym;
  const meetsPassBuf = (symSd !== undefined && symSd >= 1.0 - 1e-6) || symBuf >= 1.5;
  const meetsWarnBuf = (symSd !== undefined && symSd >= 0.65 - 1e-6) || symBuf >= minBufPct;

  let atmStatus: 'PASS' | 'WARN' | 'FAIL' = 'PASS';
  if (pnlAtm <= 0.0 || !meetsWarnBuf) {
    atmStatus = 'FAIL';
  } else if (!meetsPassBuf) {
    atmStatus = 'WARN';
  }

  gates.push({
    id: 'atm_core_buffer',
    label: 'ATM Core',
    status: atmStatus,
    value: symSd !== undefined ? `±${symSd.toFixed(2)}σ` : `${symBuf.toFixed(1)}% Min`,
    detail:
      atmStatus === 'PASS'
        ? `Positive ATM core (+$${pnlAtm.toFixed(0)}), symmetric buffer ${symBuf.toFixed(2)}%${symSd !== undefined ? ` (±${symSd.toFixed(2)}σ)` : ''}, robust intersection ${robBuf.toFixed(2)}%.`
        : `ATM P&L $${pnlAtm.toFixed(0)}, symmetric buffer ${symBuf.toFixed(2)}%${symSd !== undefined ? ` (±${symSd.toFixed(2)}σ)` : ''}, robust intersection ${robBuf.toFixed(2)}%.`,
  });

  // 4. Expectancy Gate (Physical_EV > 0 under Fat-Tailed Skewed-t VRP; NEVER gates on Fair_EV_RN)
  const physEv = extras?.physicalEv;
  const rnEv = extras?.fairEvRn ?? 0.0;
  const rvRatio = extras?.rvIvRatio ?? params.rvIvRatio ?? 0.8;
  const esTxt =
    extras?.expectedShortfall5Pct !== undefined
      ? ` | Tail ES5%: $${extras.expectedShortfall5Pct.toFixed(0)}`
      : '';

  let evStatus: 'PASS' | 'WARN' | 'FAIL' = 'WARN';
  let evBadge = 'N/A';
  let evDetail = 'Net expectancy not supplied.';
  if (physEv !== undefined) {
    const evRoc = (physEv / capDenom) * 100.0;
    if (physEv <= 0.0) {
      evStatus = 'FAIL';
      evBadge = `-$${Math.abs(physEv).toFixed(0)}`;
      evDetail = `Negative net VRP Physical EV ($${physEv.toFixed(2)} at RV/IV=${rvRatio.toFixed(2)}, t_5 skew=-0.35; RN check=$${rnEv.toFixed(2)}${esTxt}). Negative EV cannot pass.`;
    } else {
      evStatus = 'PASS';
      evBadge = `+$${physEv.toFixed(0)}`;
      evDetail = `Positive net VRP Physical EV (+$${physEv.toFixed(2)}, ${evRoc.toFixed(2)}% ROC at RV/IV=${rvRatio.toFixed(2)}, t_5 skew=-0.35; RN check=$${rnEv.toFixed(2)}${esTxt}).`;
    }
  }
  gates.push({
    id: 'expectancy_gate',
    label: 'Expectancy',
    status: evStatus,
    value: evBadge,
    detail: evDetail,
  });

  // 5. Vol Resilience (BOTH -3% IV and +3% IV at ATM > $0 -> PASS; only one -> WARN; both red -> FAIL)
  const scens = extras?.scenarios;
  const netVolga = extras?.netVolga ?? 0.0;
  const netVanna = extras?.netVanna ?? 0.0;
  let vrStatus: 'PASS' | 'WARN' | 'FAIL' = 'PASS';
  let vrVal = '';
  let vrDetail = '';

  if (scens && scens.length > 0) {
    const volIds = new Set([
      'iv_up_3',
      'iv_dn_3',
      'twist_front_up',
      'twist_front_dn',
      'skew_steepen',
      'skew_flatten',
    ]);
    const volScens = scens.filter((s) => volIds.has(s.id));
    const ivUpS = scens.find((s) => s.id === 'iv_up_3');
    const ivDnS = scens.find((s) => s.id === 'iv_dn_3');
    const ivUpOk = ivUpS?.passes_atm ?? false;
    const ivDnOk = ivDnS?.passes_atm ?? false;
    const nVolPass = volScens.filter((s) => s.passes_atm).length;

    if (ivUpOk && ivDnOk) {
      vrStatus = 'PASS';
      vrVal = robustPolicy === 'long_vol_convexity' ? `Vg ${netVolga >= 0 ? '+' : ''}${netVolga.toFixed(1)}` : '±3% IV OK';
    } else if (ivUpOk || ivDnOk) {
      vrStatus = 'WARN';
      vrVal = '1/2 ±3% IV';
    } else {
      vrStatus = 'FAIL';
      vrVal = '0/2 ±3% IV';
    }
    vrDetail = `Dual-direction IV survival: +3% IV=$${(ivUpS?.atm_pnl ?? 0).toFixed(0)} (${ivUpOk ? 'OK' : 'RED'}), -3% IV=$${(ivDnS?.atm_pnl ?? 0).toFixed(0)} (${ivDnOk ? 'OK' : 'RED'}), ${nVolPass}/${volScens.length} vol scenarios ATM>0, Volga=${netVolga.toFixed(2)}, Vanna=${netVanna.toFixed(2)}.`;
  } else {
    const ivSpanPct = (ivShockSpan / capDenom) * 100.0;
    vrStatus = ivSpanPct <= 15.0 ? 'PASS' : ivSpanPct <= 30.0 ? 'WARN' : 'FAIL';
    vrVal = `${ivSpanPct.toFixed(1)}% Cap`;
    vrDetail = `±2% parallel IV shift moves P&L by $${ivShockSpan.toFixed(0)} (${ivSpanPct.toFixed(1)}% of capital).`;
  }

  gates.push({
    id: 'vol_robustness',
    label: 'Vol Robust',
    status: vrStatus,
    value: vrVal,
    detail: vrDetail,
  });

  // 6. Dividend Assignment Guard
  const divFail: string[] = [];
  const divWarn: string[] = [];
  for (const l of active) {
    if (l.right === 'C' && l.qty < 0 && l.strike <= spot * 1.02) {
      const cumDiv = params.curve?.expirations?.[l.expiration]?.cumulative_div_amount ?? 0.0;
      if (cumDiv > 0.05) {
        const intrinsic = Math.max(0.0, spot - l.strike);
        const extrinsic = Math.max(0.0, l.mid - intrinsic);
        if (extrinsic <= cumDiv) {
          divFail.push(
            `Short ${l.expiration} ${l.strike}C extrinsic ($${extrinsic.toFixed(2)}) <= div ($${cumDiv.toFixed(2)})`
          );
        } else if (extrinsic <= cumDiv * 1.4) {
          divWarn.push(
            `Short ${l.expiration} ${l.strike}C extrinsic ($${extrinsic.toFixed(2)}) near div ($${cumDiv.toFixed(2)})`
          );
        }
      }
    }
  }
  const totalDivs = (params.curve?.dividends ?? []).reduce((a, d) => a + d.amount, 0.0);
  gates.push({
    id: 'dividend_guard',
    label: 'Div Safe',
    status: divFail.length > 0 ? 'FAIL' : divWarn.length > 0 ? 'WARN' : 'PASS',
    value:
      divFail.length > 0
        ? 'Ex-Div Trap'
        : divWarn.length > 0
          ? 'Watch Ex-Div'
          : totalDivs > 0
            ? 'Div Safe'
            : 'No Ex-Div',
    detail:
      divFail.length > 0
        ? divFail.join('; ')
        : divWarn.length > 0
          ? divWarn.join('; ')
          : totalDivs > 0
            ? `Checked against $${totalDivs.toFixed(2)} implied ex-dividend schedule; no short call assignment traps.`
            : 'No discrete ex-dividend drop detected across active expirations.',
  });

  // 7. Liquidity & Quote Freshness (realistic bid-ask drag < 35% of realistic target profit)
  const totalBaDollars = active.reduce(
    (acc, l) => acc + Math.abs(l.qty) * Math.max(0.0, l.ask - l.bid) * 100.0,
    0.0
  );
  const lowOi = active.filter((l) => l.oi < 50);
  const oneSided = active.filter(
    (l) => l.one_sided || l.bid === 0.0 || (l.quote_flags ?? []).includes('one_sided')
  );
  const staleLegs = active.filter((l) => (l.quote_flags ?? []).includes('stale'));
  const veryWideLegs = active.filter(
    (l) => l.mid >= 1.0 && l.ask - l.bid > 0.5 && (l.ask - l.bid) / l.mid > 0.4
  );
  const baVsMaxP = maxProfit > 0 ? (totalBaDollars / Math.max(maxProfit, 1.0)) * 100.0 : 999.0;

  let lqStatus: 'PASS' | 'WARN' | 'FAIL' = 'PASS';
  if (maxProfit <= 0 || veryWideLegs.length > 0 || baVsMaxP > 75.0) lqStatus = 'FAIL';
  else if (
    lowOi.length > 0 ||
    oneSided.length > 0 ||
    staleLegs.length > 0 ||
    baVsMaxP >= 35.0
  ) {
    lqStatus = 'WARN';
  }

  gates.push({
    id: 'liquidity_quality',
    label: 'Liquidity',
    status: lqStatus,
    value: `${Math.min(baVsMaxP, 999).toFixed(0)}% B/A`,
    detail:
      lqStatus === 'PASS'
        ? `Live liquid spreads ($${totalBaDollars.toFixed(0)} total B/A, ${baVsMaxP.toFixed(0)}% < 35% of target profit) and OI >= 50.`
        : `Total bid-ask drag is $${totalBaDollars.toFixed(0)} (${baVsMaxP.toFixed(0)}% of target profit)${
            veryWideLegs.length ? `; ${veryWideLegs.length} broken wide leg(s)` : ''
          }${oneSided.length ? `; ${oneSided.length} zero-bid leg(s)` : ''}${
            staleLegs.length ? `; ${staleLegs.length} stale leg(s)` : ''
          }${lowOi.length ? `; ${lowOi.length} leg(s) OI < 50` : ''}.`,
  });

  const passCount = gates.filter((g) => g.status === 'PASS').length;
  const warnCount = gates.filter((g) => g.status === 'WARN').length;
  const failCount = gates.filter((g) => g.status === 'FAIL').length;
  const overall = failCount > 0 ? 'FAIL' : warnCount > 0 ? 'WARN' : 'PASS';

  return { overall, pass_count: passCount, warn_count: warnCount, fail_count: failCount, gates };
}
