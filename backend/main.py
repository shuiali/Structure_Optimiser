"""
Option Architect v2.0 — FastAPI Backend, REST + WebSocket MTM & Static Workstation Server.
"""

from __future__ import annotations

import asyncio
from datetime import date
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .optimizers import group_by_exp, run_discovery_scan
from .paper_db import PaperTradeDB
from .pricing import (
    ForwardCurve,
    OptionContract,
    QuoteHygieneConfig,
    classify_data_source,
    default_spot_vol_beta,
    market_anchor,
)
from .synthetic_feed import generate_synthetic_chain
from .tastytrade_feed import (
    HAS_TASTYTRADE,
    fetch_live_or_synthetic_marks,
    load_chain_with_fallback,
    resolve_tt_credentials,
)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
if load_dotenv is not None and ENV_PATH.exists():
    load_dotenv(ENV_PATH)

FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _resolve_cors_origins() -> List[str]:
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        if origins:
            return origins
    return list(DEFAULT_CORS_ORIGINS)


app = FastAPI(title="Option Architect v2.0", version="2.0.0")


def _sanitize_json_val(val):
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, BaseException):
        return str(val)
    if isinstance(val, dict):
        return {k: _sanitize_json_val(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_val(v) for v in val]
    return val


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": _sanitize_json_val(exc.errors())})


app.add_middleware(
    CORSMiddleware,
    allow_origins=_resolve_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PAPER_DB = PaperTradeDB()
STATE_LOCK = asyncio.Lock()

STATE: Dict[str, object] = {
    "symbol": "SPY",
    "spot": 704.0,
    "source": "synthetic",
    "curve": None,
    "chain": [],
    "candidates": {},
    "by_symbol": {},
}


# =============================================================================
# REQUEST SCHEMAS
# =============================================================================

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9.\-^]{1,16}$")


def _validate_symbol_str(v: str) -> str:
    sym = (v or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(f"Invalid ticker symbol: {v!r}")
    return sym


def _validate_iso_date(v: str) -> str:
    s = (v or "").strip()
    try:
        date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO expiration date (expected YYYY-MM-DD): {v!r}") from exc
    return s


def _validate_right(v: str) -> str:
    s = (v or "").strip().upper()
    if s not in ("C", "P"):
        raise ValueError(f"Invalid option right: {v!r} (expected 'C' or 'P')")
    return s


class _StrictModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class ScanRequest(_StrictModel):
    symbol: str = Field(default="SPY", min_length=1, max_length=16)
    source: Literal["synthetic", "tastytrade"] = "synthetic"
    term_regime: Literal["normal", "backwardation", "flat"] = "normal"
    synthetic_spot: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    dividend_amount: Optional[float] = Field(default=None, ge=0.0, le=1_000.0)
    client_secret: str = Field(default="", max_length=512)
    refresh_token: str = Field(default="", max_length=2048)
    min_dte: float = Field(default=0.0, ge=0.0, le=1_825.0)
    max_dte: float = Field(default=45.0, ge=0.0, le=1_825.0)
    max_capital: float = Field(default=0.0, ge=0.0, le=100_000_000.0)
    hold_days: float = Field(default=3.0, ge=0.0, le=1_825.0)
    spot_vol_beta: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    mode: Literal[
        "all",
        "custom_3leg",
        "triple_exp",
        "flyagonal",
        "zero_vega_convexity",
        "milp",
    ] = "all"
    rank_mode: Literal[
        "balanced",
        "robust_buffer",
        "expectancy",
        "iv_robust",
        "long_vol_convexity",
        "score",
    ] = "balanced"
    max_leg_qty: int = Field(default=3, ge=1, le=20)
    min_sym_buffer_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    enable_beam_search: bool = True
    balance_wvega: bool = True
    allow_fallback: bool = True
    live_only: bool = False
    reject_zero_bid: bool = False
    reject_stale: bool = False
    max_quote_age_sec: float = Field(default=300.0, gt=0.0, le=86_400.0)
    rv_iv_ratio: float = Field(default=1.0, gt=0.0, le=5.0)
    robust_policy: Literal["iv_robust", "long_vol_convexity"] = "iv_robust"
    qualified_only: bool = False

    @field_validator("symbol")
    @classmethod
    def _v_symbol(cls, v: str) -> str:
        return _validate_symbol_str(v)

    @model_validator(mode="after")
    def _v_dte_bounds(self) -> "ScanRequest":
        if self.min_dte > self.max_dte:
            raise ValueError(f"min_dte ({self.min_dte}) cannot exceed max_dte ({self.max_dte}).")
        return self


class PaperLegInput(_StrictModel):
    option_symbol: Optional[str] = Field(default=None, max_length=64)
    symbol: Optional[str] = Field(default=None, max_length=64)
    expiration: str
    strike: float = Field(gt=0.0, le=1_000_000.0)
    right: Literal["C", "P"]
    qty: int = Field(ge=-1_000, le=1_000)
    entry_price: float = Field(ge=0.0, le=1_000_000.0)
    current_price: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)
    entry_iv: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    current_iv: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    iv: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    bid: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)
    ask: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)
    delta: float = Field(default=0.0, ge=-1.5, le=1.5)
    gamma: float = Field(default=0.0, ge=-10.0, le=10.0)
    theta: float = Field(default=0.0, ge=-10_000.0, le=10_000.0)
    vega: float = Field(default=0.0, ge=-10_000.0, le=10_000.0)
    dte: Optional[float] = Field(default=None, ge=0.0, le=3_650.0)

    @field_validator("expiration")
    @classmethod
    def _v_exp(cls, v: str) -> str:
        return _validate_iso_date(v)

    @field_validator("right", mode="before")
    @classmethod
    def _v_right(cls, v: str) -> str:
        return _validate_right(v)

    @field_validator("qty")
    @classmethod
    def _v_qty(cls, v: int) -> int:
        if v == 0:
            raise ValueError("Leg quantity must be non-zero.")
        return v

    @model_validator(mode="after")
    def _v_quotes(self) -> "PaperLegInput":
        if self.bid is not None and self.ask is not None:
            if self.bid > self.ask:
                raise ValueError(f"Crossed quote: bid ({self.bid}) > ask ({self.ask}).")
            if self.ask <= 0.0:
                raise ValueError("Quote ask must be positive.")
        return self


class CreatePaperPositionRequest(_StrictModel):
    name: str = Field(min_length=1, max_length=200)
    symbol: str = Field(min_length=1, max_length=16)
    family: str = Field(default="custom", max_length=64)
    entry_spot: float = Field(gt=0.0, le=1_000_000.0)
    current_spot: Optional[float] = Field(default=None, gt=0.0, le=1_000_000.0)
    entry_debit: Optional[float] = None
    capital_bpr: Optional[float] = Field(default=None, gt=0.0, le=100_000_000.0)
    allow_undefined_risk: bool = False
    lower_trigger: Optional[float] = Field(default=None, gt=0.0, le=1_000_000.0)
    upper_trigger: Optional[float] = Field(default=None, gt=0.0, le=1_000_000.0)
    notes: str = Field(default="", max_length=10_000)
    tags: str = Field(default="", max_length=500)
    audit: dict = Field(default_factory=dict)
    legs: List[PaperLegInput] = Field(min_length=1, max_length=30)

    @field_validator("symbol")
    @classmethod
    def _v_symbol(cls, v: str) -> str:
        return _validate_symbol_str(v)


class MarkToMarketRequest(_StrictModel):
    prefer_live: bool = True
    live_only: bool = False
    synthetic_spot: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    synthetic_spots: Optional[Dict[str, float]] = None
    client_secret: str = Field(default="", max_length=512)
    refresh_token: str = Field(default="", max_length=2048)

    @field_validator("synthetic_spots")
    @classmethod
    def _v_synth_spots(cls, v: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if v is None:
            return None
        if len(v) > 200:
            raise ValueError("synthetic_spots exceeds maximum size of 200 symbols.")
        cleaned: Dict[str, float] = {}
        for k, val in v.items():
            sym = _validate_symbol_str(k)
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0 or fv > 1_000_000.0:
                raise ValueError(f"Invalid synthetic spot for {sym}: {val!r}")
            cleaned[sym] = fv
        return cleaned


class ClosePositionRequest(_StrictModel):
    custom_fills: Optional[Dict[int, float]] = None
    notes: Optional[str] = Field(default=None, max_length=10_000)

    @field_validator("custom_fills")
    @classmethod
    def _v_fills(cls, v: Optional[Dict[int, float]]) -> Optional[Dict[int, float]]:
        if v is None:
            return None
        for k, val in v.items():
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1_000_000.0:
                raise ValueError(f"Invalid custom fill for leg {k}: {val!r}")
        return v


class CloseOrRollLegRequest(_StrictModel):
    close_price: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)
    new_leg: Optional[PaperLegInput] = None
    allow_undefined_risk: bool = False


class JournalUpdateRequest(_StrictModel):
    notes: str = Field(default="", max_length=10_000)
    tags: str = Field(default="", max_length=500)


class RefreshLegInput(_StrictModel):
    option_symbol: str = Field(min_length=1, max_length=64)
    expiration: str
    strike: float = Field(gt=0.0, le=1_000_000.0)
    right: Literal["C", "P"]
    current_iv: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    entry_iv: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    bid: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)
    ask: Optional[float] = Field(default=None, ge=0.0, le=1_000_000.0)

    @field_validator("expiration")
    @classmethod
    def _v_exp(cls, v: str) -> str:
        return _validate_iso_date(v)

    @field_validator("right", mode="before")
    @classmethod
    def _v_right(cls, v: str) -> str:
        return _validate_right(v)

    @model_validator(mode="after")
    def _v_quotes(self) -> "RefreshLegInput":
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise ValueError(f"Crossed quote: bid ({self.bid}) > ask ({self.ask}).")
        return self


class RefreshActiveLegsRequest(_StrictModel):
    symbol: str = Field(min_length=1, max_length=16)
    spot: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    prefer_live: bool = True
    live_only: bool = False
    client_secret: str = Field(default="", max_length=512)
    refresh_token: str = Field(default="", max_length=2048)
    legs: List[RefreshLegInput] = Field(min_length=1, max_length=30)

    @field_validator("symbol")
    @classmethod
    def _v_symbol(cls, v: str) -> str:
        return _validate_symbol_str(v)


# =============================================================================
# HEALTH & SURFACE SCANNER ENDPOINTS
# =============================================================================

@app.get("/api/health")
async def api_health() -> dict:
    if load_dotenv is not None and ENV_PATH.exists():
        load_dotenv(ENV_PATH)
    cs, rt = resolve_tt_credentials()
    return {
        "status": "ok",
        "version": "2.0.0",
        "has_tastytrade_sdk": HAS_TASTYTRADE,
        "has_env_credentials": bool(cs and rt),
    }


@app.post("/api/scan")
async def api_scan(req: ScanRequest) -> dict:
    if load_dotenv is not None and ENV_PATH.exists():
        load_dotenv(ENV_PATH)

    sym = (req.symbol or "SPY").strip().upper()
    min_dte = max(0.0, float(req.min_dte))
    max_dte = max(min_dte + 1.0, float(req.max_dte))

    hygiene_cfg = QuoteHygieneConfig(
        reject_zero_bid=req.reject_zero_bid,
        max_quote_age_sec=req.max_quote_age_sec,
        reject_stale=req.reject_stale,
        min_ask=0.02 if req.source == "tastytrade" else 0.0,
    )

    try:
        if req.source == "synthetic" and not req.live_only:
            spot, curve, contracts, effective_source, fallback_warn = await asyncio.to_thread(
                lambda: (
                    *generate_synthetic_chain(
                        symbol=sym,
                        spot=req.synthetic_spot,
                        min_dte=min_dte,
                        max_dte=max_dte,
                        term_regime=req.term_regime,
                        dividend_amount=req.dividend_amount,
                        hygiene_config=hygiene_cfg,
                    ),
                    "synthetic",
                    None,
                )
            )
        else:
            spot, curve, contracts, effective_source, fallback_warn = await load_chain_with_fallback(
                symbol=sym,
                source=req.source,
                min_dte=min_dte,
                max_dte=max_dte,
                synthetic_spot=req.synthetic_spot,
                term_regime=req.term_regime,
                dividend_amount=req.dividend_amount,
                client_secret=req.client_secret,
                refresh_token=req.refresh_token,
                allow_fallback=False if req.live_only else req.allow_fallback,
                live_only=req.live_only,
                hygiene_config=hygiene_cfg,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    by_exp = group_by_exp(contracts)
    beta = req.spot_vol_beta if req.spot_vol_beta is not None else default_spot_vol_beta(sym)

    # Offload CPU-bound Stage-1/Stage-2 discovery & MILP solves so event loop stays responsive
    ranked, coverage_stats = await asyncio.to_thread(
        run_discovery_scan,
        by_exp=by_exp,
        spot=spot,
        curve=curve,
        hold_days=req.hold_days,
        beta=beta,
        max_cap=req.max_capital,
        mode=req.mode,
        balance_wvega=req.balance_wvega,
        rv_iv_ratio=req.rv_iv_ratio,
        robust_policy=req.robust_policy,
        rank_mode=req.rank_mode,
        max_leg_qty=req.max_leg_qty,
        min_sym_buffer_pct=req.min_sym_buffer_pct,
        enable_beam_search=req.enable_beam_search,
        max_results=36,
        qualified_only=req.qualified_only,
    )

    sym_snapshot = {
        "symbol": sym,
        "spot": spot,
        "source": effective_source,
        "curve": curve,
        "chain": tuple(contracts),
        "candidates": {r["id"]: r for r in ranked},
        "time_anchor": market_anchor().isoformat(),
    }
    async with STATE_LOCK:
        STATE["symbol"] = sym
        STATE["spot"] = spot
        STATE["source"] = effective_source
        STATE["curve"] = curve
        STATE["chain"] = contracts
        STATE["candidates"] = sym_snapshot["candidates"]
        by_sym_map = dict(STATE.get("by_symbol") or {})
        by_sym_map[sym] = sym_snapshot
        STATE["by_symbol"] = by_sym_map

    term_summary = []
    for exp, opts in by_exp.items():
        info = curve.by_exp[exp]
        term_summary.append(
            {
                "exp": exp,
                "dte": round(info.dte, 2),
                "atm_iv": round(info.atm_iv * 100.0, 1),
                "forward": round(info.forward, 2),
                "div_amount": round(info.implied_div_amount, 2),
                "cum_div": round(info.cumulative_div_amount, 2),
            }
        )

    clean_ranked = [{k: v for k, v in r.items() if k != "_raw_legs"} for r in ranked]
    data_source = classify_data_source([c.data_source for c in contracts])
    return {
        "symbol": sym,
        "spot": round(spot, 2),
        "source_used": effective_source,
        "data_source": data_source,
        "quote_hygiene": curve.quote_hygiene,
        "fallback_warning": fallback_warn,
        "spot_vol_beta": beta,
        "spot_vol_beta_default": default_spot_vol_beta(sym),
        "rv_iv_ratio": req.rv_iv_ratio,
        "robust_policy": req.robust_policy,
        "rank_mode": req.rank_mode,
        "time_anchor": market_anchor().isoformat(),
        "contracts_loaded": len(contracts),
        "expirations_loaded": coverage_stats["expirations_loaded"],
        "candidates_evaluated": coverage_stats["candidates_evaluated"],
        "milp_status": coverage_stats["milp_status"],
        "rejected_by_reason": coverage_stats["rejected_by_reason"],
        "search_coverage": coverage_stats,
        "expirations": term_summary,
        "forward_curve": curve.to_dict(),
        "chain": [c.to_dict() for c in contracts],
        "candidates": clean_ranked,
    }


@app.post("/api/marks/refresh")
async def api_refresh_active_legs(req: RefreshActiveLegsRequest) -> dict:
    sym = req.symbol.upper()
    async with STATE_LOCK:
        sym_ctx = (STATE.get("by_symbol") or {}).get(sym)

    if req.spot > 0:
        fallback_spot = float(req.spot)
    elif sym_ctx is not None and float(sym_ctx.get("spot", 0.0)) > 0:
        fallback_spot = float(sym_ctx["spot"])
    elif req.prefer_live or req.live_only:
        fallback_spot = 0.0
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Explicit spot or prior scan context for {sym} is required to refresh marks (refusing cross-symbol fallback).",
        )

    leg_specs = [l.model_dump() for l in req.legs]
    try:
        spot, marks, src = await fetch_live_or_synthetic_marks(
            symbol=sym,
            option_specs=leg_specs,
            fallback_spot=fallback_spot,
            prefer_live=req.prefer_live,
            client_secret=req.client_secret,
            refresh_token=req.refresh_token,
            live_only=req.live_only,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Rebuild / refresh a matching forward curve for this symbol & spot so client valuation stays coherent
    if sym_ctx is not None and sym_ctx.get("curve") is not None and abs(float(sym_ctx["spot"]) - spot) < 1e-6:
        refreshed_curve = sym_ctx["curve"]
    else:
        dtes = [float(m.get("dte", 7.0)) for m in marks.values()]
        min_d = max(0.0, min(dtes) - 1.0) if dtes else 0.0
        max_d = max(14.0, max(dtes) + 2.0) if dtes else 45.0
        _, refreshed_curve, _ = await asyncio.to_thread(
            generate_synthetic_chain,
            symbol=sym,
            spot=spot,
            min_dte=min_d,
            max_dte=max_d,
        )

    return {
        "symbol": sym,
        "spot": round(spot, 2),
        "source_used": src,
        "data_source": src,
        "time_anchor": market_anchor().isoformat(),
        "forward_curve": refreshed_curve.to_dict(),
        "leg_provenance": {k: v.get("data_source", src) for k, v in marks.items()},
        "marks": marks,
    }


# =============================================================================
# PAPER TRADING & LIFECYCLE ENDPOINTS
# =============================================================================

@app.get("/api/paper/positions")
async def api_list_paper_positions(status: Optional[str] = None) -> dict:
    return PAPER_DB.list_positions(status=status)


@app.post("/api/paper/positions")
async def api_create_paper_position(req: CreatePaperPositionRequest) -> dict:
    try:
        return PAPER_DB.create_position(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/paper/positions/{pos_id}")
async def api_get_paper_position(pos_id: int) -> dict:
    try:
        return PAPER_DB.get_position(pos_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/paper/positions/{pos_id}/mtm")
async def api_mtm_paper_position(pos_id: int, req: MarkToMarketRequest) -> dict:
    try:
        pos = PAPER_DB.get_position(pos_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    open_legs = [l for l in pos["legs"] if l["status"] == "OPEN"]
    fallback_spot = req.synthetic_spot if req.synthetic_spot > 0 else float(pos["current_spot"])
    try:
        spot, marks, src = await fetch_live_or_synthetic_marks(
            symbol=pos["symbol"],
            option_specs=open_legs,
            fallback_spot=fallback_spot,
            prefer_live=req.prefer_live,
            client_secret=req.client_secret,
            refresh_token=req.refresh_token,
            live_only=req.live_only,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    updated = PAPER_DB.mark_to_market(pos_id, spot, marks, record_snapshot=True)
    updated["mtm_source"] = src
    updated["data_source"] = src
    updated["leg_provenance"] = {k: v.get("data_source", src) for k, v in marks.items()}
    return updated


@app.post("/api/paper/mtm-all")
async def api_mtm_all_positions(req: MarkToMarketRequest) -> dict:
    listing = PAPER_DB.list_positions(status="OPEN")
    by_sym: Dict[str, List[dict]] = {}
    for p in listing["positions"]:
        by_sym.setdefault(p["symbol"].upper(), []).append(p)

    # Never apply a single scalar synthetic_spot across a multi-symbol portfolio!
    multi_symbol = len(by_sym) > 1
    synth_spots = req.synthetic_spots or {}

    for sym, pos_list in by_sym.items():
        specs: List[dict] = []
        for p in pos_list:
            specs.extend([l for l in p["legs"] if l["status"] == "OPEN"])
        if sym in synth_spots:
            fallback_spot = float(synth_spots[sym])
        elif not multi_symbol and req.synthetic_spot > 0:
            fallback_spot = float(req.synthetic_spot)
        else:
            fallback_spot = float(pos_list[0]["current_spot"])
        try:
            spot, marks, _ = await fetch_live_or_synthetic_marks(
                symbol=sym,
                option_specs=specs,
                fallback_spot=fallback_spot,
                prefer_live=req.prefer_live,
                client_secret=req.client_secret,
                refresh_token=req.refresh_token,
                live_only=req.live_only,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        for p in pos_list:
            PAPER_DB.mark_to_market(p["id"], spot, marks, record_snapshot=True)

    return PAPER_DB.list_positions()


@app.post("/api/paper/positions/{pos_id}/close")
async def api_close_paper_position(pos_id: int, req: ClosePositionRequest) -> dict:
    try:
        return PAPER_DB.close_position(pos_id, custom_fills=req.custom_fills, notes=req.notes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/paper/positions/{pos_id}/legs/{leg_id}/close-or-roll")
async def api_close_or_roll_leg(pos_id: int, leg_id: int, req: CloseOrRollLegRequest) -> dict:
    try:
        return PAPER_DB.close_or_roll_leg(
            pos_id,
            leg_id,
            close_price=req.close_price,
            new_leg=req.new_leg.model_dump() if req.new_leg is not None else None,
            allow_undefined_risk=req.allow_undefined_risk,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/paper/positions/{pos_id}/journal")
async def api_update_journal(pos_id: int, req: JournalUpdateRequest) -> dict:
    try:
        return PAPER_DB.update_journal(pos_id, req.notes, req.tags)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/paper/positions/{pos_id}")
async def api_delete_paper_position(pos_id: int) -> dict:
    deleted = PAPER_DB.delete_position(pos_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Position not found")
    return {"deleted": True, "id": pos_id}


@app.get("/api/paper/export.csv", response_class=PlainTextResponse)
async def api_export_paper_csv() -> PlainTextResponse:
    csv_text = PAPER_DB.export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=option_architect_paper_ledger.csv"},
    )


@app.websocket("/ws/mtm")
async def ws_mtm_stream(ws: WebSocket) -> None:
    """Optional live WebSocket mark-to-market pulse for active Paper Portfolio sessions."""
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            interval = max(3.0, min(300.0, float(msg.get("interval_sec", 10.0))))
            prefer_live = bool(msg.get("prefer_live", False))
            live_only = bool(msg.get("live_only", False))
            client_secret = str(msg.get("client_secret", ""))
            refresh_token = str(msg.get("refresh_token", ""))
            listing = PAPER_DB.list_positions(status="OPEN")
            errors: List[str] = []
            for p in listing["positions"]:
                open_legs = [l for l in p["legs"] if l["status"] == "OPEN"]
                try:
                    spot, marks, _ = await fetch_live_or_synthetic_marks(
                        symbol=p["symbol"],
                        option_specs=open_legs,
                        fallback_spot=float(p["current_spot"]),
                        prefer_live=prefer_live,
                        client_secret=client_secret,
                        refresh_token=refresh_token,
                        live_only=live_only,
                    )
                    PAPER_DB.mark_to_market(p["id"], spot, marks, record_snapshot=False)
                except Exception as exc:
                    errors.append(f"{p['symbol']} (#{p['id']}): {exc}")
            payload = PAPER_DB.list_positions()
            if errors:
                payload["errors"] = errors
            await ws.send_json(payload)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json({"error": str(exc)})
        except Exception:
            pass
        return


# =============================================================================
# BUILT FRONTEND STATIC SERVING
# =============================================================================

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


def _has_path_traversal(raw_path: str) -> bool:
    """Detects single- or multi-encoded traversal segments, backslashes, or NUL bytes."""
    cur = raw_path
    for _ in range(3):
        if "\x00" in cur or "\\" in cur:
            return True
        parts = [p for p in cur.split("/") if p]
        if any(p in ("..", ".") for p in parts):
            return True
        decoded = unquote(cur)
        if decoded == cur:
            break
        cur = decoded
    return False


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail="API route not found")
    if _has_path_traversal(full_path):
        raise HTTPException(status_code=404, detail="Not found")

    dist_root = FRONTEND_DIST.resolve()
    if full_path:
        clean_rel = full_path.lstrip("/")
        try:
            candidate_file = (dist_root / clean_rel).resolve()
        except (OSError, ValueError):
            raise HTTPException(status_code=404, detail="Not found")
        if not candidate_file.is_relative_to(dist_root):
            raise HTTPException(status_code=404, detail="Not found")
        if candidate_file != dist_root and candidate_file.is_file():
            return FileResponse(str(candidate_file))

    index_html = (dist_root / "index.html").resolve()
    if index_html.is_relative_to(dist_root) and index_html.is_file():
        return FileResponse(str(index_html))
    return PlainTextResponse(
        "Option Architect v2.0 API is running. Build the frontend (`cd frontend && npm run build`) or run `python start.py`.",
        status_code=200,
    )
