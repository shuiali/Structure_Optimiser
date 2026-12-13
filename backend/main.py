"""
Option Architect v2.0 — FastAPI Backend, REST + WebSocket MTM & Static Workstation Server.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .optimizers import (
    group_by_exp,
    rank_candidates,
    search_custom_3leg,
    search_flyagonal_flydagonal,
    search_milp_structures,
    search_triple_expiration,
)
from .paper_db import PaperTradeDB
from .pricing import (
    ForwardCurve,
    OptionContract,
    QuoteHygieneConfig,
    classify_data_source,
    default_spot_vol_beta,
    market_anchor,
)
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=_resolve_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PAPER_DB = PaperTradeDB()

STATE: Dict[str, object] = {
    "symbol": "SPY",
    "spot": 704.0,
    "source": "synthetic",
    "curve": None,
    "chain": [],
    "candidates": {},
}


# =============================================================================
# REQUEST SCHEMAS
# =============================================================================

class ScanRequest(BaseModel):
    symbol: str = "SPY"
    source: str = "synthetic"  # "synthetic" | "tastytrade"
    term_regime: str = "normal"  # "normal" | "backwardation" | "flat"
    synthetic_spot: float = 0.0
    dividend_amount: Optional[float] = None
    client_secret: str = ""
    refresh_token: str = ""
    min_dte: float = 0.0
    max_dte: float = 45.0
    max_capital: float = 0.0
    hold_days: float = 3.0
    spot_vol_beta: Optional[float] = None  # None = asset-class default (-1.0 index / -0.35 stock)
    mode: str = "all"  # "all" | "custom_3leg" | "triple_exp" | "flyagonal" | "milp"
    balance_wvega: bool = True
    allow_fallback: bool = True
    live_only: bool = False
    reject_zero_bid: bool = False
    reject_stale: bool = False
    max_quote_age_sec: float = 300.0
    rv_iv_ratio: float = 1.0
    robust_policy: str = "iv_robust"


class CreatePaperPositionRequest(BaseModel):
    name: str
    symbol: str
    family: str = "custom"
    entry_spot: float
    current_spot: Optional[float] = None
    entry_debit: Optional[float] = None
    capital_bpr: float
    lower_trigger: Optional[float] = None
    upper_trigger: Optional[float] = None
    notes: str = ""
    tags: str = ""
    audit: dict = Field(default_factory=dict)
    legs: List[dict]


class MarkToMarketRequest(BaseModel):
    prefer_live: bool = True
    live_only: bool = False
    synthetic_spot: float = 0.0
    client_secret: str = ""
    refresh_token: str = ""


class ClosePositionRequest(BaseModel):
    custom_fills: Optional[Dict[int, float]] = None
    notes: Optional[str] = None


class CloseOrRollLegRequest(BaseModel):
    close_price: Optional[float] = None
    new_leg: Optional[dict] = None


class JournalUpdateRequest(BaseModel):
    notes: str = ""
    tags: str = ""


class RefreshActiveLegsRequest(BaseModel):
    symbol: str
    spot: float = 0.0
    prefer_live: bool = True
    live_only: bool = False
    client_secret: str = ""
    refresh_token: str = ""
    legs: List[dict]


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
    all_results: List[dict] = []
    beta = req.spot_vol_beta if req.spot_vol_beta is not None else default_spot_vol_beta(sym)

    if req.mode in ("all", "custom_3leg"):
        all_results.extend(
            search_custom_3leg(
                by_exp,
                spot,
                curve,
                req.hold_days,
                beta,
                req.max_capital,
                balance_wvega=req.balance_wvega,
                rv_iv_ratio=req.rv_iv_ratio,
                robust_policy=req.robust_policy,
            )
        )
    if req.mode in ("all", "triple_exp"):
        all_results.extend(
            search_triple_expiration(
                by_exp,
                spot,
                curve,
                req.hold_days,
                beta,
                req.max_capital,
                rv_iv_ratio=req.rv_iv_ratio,
                robust_policy=req.robust_policy,
            )
        )
    if req.mode in ("all", "flyagonal"):
        all_results.extend(
            search_flyagonal_flydagonal(
                by_exp,
                spot,
                curve,
                req.hold_days,
                beta,
                req.max_capital,
                rv_iv_ratio=req.rv_iv_ratio,
                robust_policy=req.robust_policy,
            )
        )
    if req.mode in ("all", "milp"):
        all_results.extend(
            search_milp_structures(
                by_exp,
                spot,
                curve,
                req.hold_days,
                beta,
                req.max_capital,
                rv_iv_ratio=req.rv_iv_ratio,
                robust_policy=req.robust_policy,
            )
        )

    dedup: Dict[str, dict] = {}
    for r in all_results:
        if r["id"] not in dedup or r["score"] > dedup[r["id"]]["score"]:
            dedup[r["id"]] = r

    ranked = rank_candidates(list(dedup.values()))[:32]

    STATE["symbol"] = sym
    STATE["spot"] = spot
    STATE["source"] = effective_source
    STATE["curve"] = curve
    STATE["chain"] = contracts
    STATE["candidates"] = {r["id"]: r for r in ranked}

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
        "time_anchor": market_anchor().isoformat(),
        "contracts_loaded": len(contracts),
        "expirations": term_summary,
        "forward_curve": curve.to_dict(),
        "chain": [c.to_dict() for c in contracts],
        "candidates": clean_ranked,
    }


@app.post("/api/marks/refresh")
async def api_refresh_active_legs(req: RefreshActiveLegsRequest) -> dict:
    fallback_spot = req.spot if req.spot > 0 else float(STATE.get("spot") or 704.0)
    try:
        spot, marks, src = await fetch_live_or_synthetic_marks(
            symbol=req.symbol,
            option_specs=req.legs,
            fallback_spot=fallback_spot,
            prefer_live=req.prefer_live,
            client_secret=req.client_secret,
            refresh_token=req.refresh_token,
            live_only=req.live_only,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "symbol": req.symbol.upper(),
        "spot": round(spot, 2),
        "source_used": src,
        "data_source": src,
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
        by_sym.setdefault(p["symbol"], []).append(p)

    for sym, pos_list in by_sym.items():
        specs: List[dict] = []
        for p in pos_list:
            specs.extend([l for l in p["legs"] if l["status"] == "OPEN"])
        fallback_spot = (
            req.synthetic_spot
            if req.synthetic_spot > 0
            else float(pos_list[0]["current_spot"])
        )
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
            pos_id, leg_id, close_price=req.close_price, new_leg=req.new_leg
        )
    except (KeyError, ValueError) as exc:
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
            interval = max(3.0, float(msg.get("interval_sec", 10.0)))
            prefer_live = bool(msg.get("prefer_live", False))
            listing = PAPER_DB.list_positions(status="OPEN")
            for p in listing["positions"]:
                open_legs = [l for l in p["legs"] if l["status"] == "OPEN"]
                spot, marks, _ = await fetch_live_or_synthetic_marks(
                    symbol=p["symbol"],
                    option_specs=open_legs,
                    fallback_spot=float(p["current_spot"]),
                    prefer_live=prefer_live,
                )
                PAPER_DB.mark_to_market(p["id"], spot, marks, record_snapshot=False)
            await ws.send_json(PAPER_DB.list_positions())
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        return
    except Exception:
        return


# =============================================================================
# BUILT FRONTEND STATIC SERVING
# =============================================================================

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    candidate_file = FRONTEND_DIST / full_path
    if full_path and candidate_file.is_file():
        return FileResponse(str(candidate_file))
    index_html = FRONTEND_DIST / "index.html"
    if index_html.is_file():
        return FileResponse(str(index_html))
    return PlainTextResponse(
        "Option Architect v2.0 API is running. Build the frontend (`cd frontend && npm run build`) or run `python start.py`.",
        status_code=200,
    )
