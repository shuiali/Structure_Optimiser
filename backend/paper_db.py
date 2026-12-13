"""
SQLite Paper Trading & Position Lifecycle Ledger (`paper_db.py`).

Tables:
  - paper_positions: open/closed multi-leg positions, BPR, realized & unrealized P&L, triggers, notes, tags, audit_json
  - paper_legs: per-leg fills, live marks, IVs, status (OPEN | CLOSED), closed_price
  - paper_snapshots: mark-to-market equity curve & portfolio Greek history
"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .pricing import (
    RISK_FREE_RATE,
    OptionContract,
    black76_greeks_scalar,
    compute_capital_breakdown,
    compute_dte,
    verify_cumulative_defined_risk,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "paper_trades.sqlite3"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _legs_to_contracts(legs_rows: List[dict], symbol: str) -> List[tuple]:
    """Converts paper_legs rows/dicts into (OptionContract, qty) tuples for canonical risk checks."""
    out = []
    for l in legs_rows:
        qty = int(l["qty"])
        if qty == 0:
            continue
        price = float(l.get("current_price") if l.get("current_price") is not None else l.get("entry_price", 0.0))
        iv = float(l.get("current_iv") or l.get("entry_iv") or l.get("iv") or 0.20)
        if iv > 2.5:
            iv /= 100.0
        exp = str(l["expiration"])
        try:
            dte = compute_dte(exp)
        except ValueError:
            dte = max(float(l.get("dte", 7.0)), 0.0)
        oc = OptionContract(
            symbol=str(l.get("option_symbol") or l.get("symbol") or f"{symbol}_{exp}_{l['strike']}{l['right']}"),
            expiration=exp,
            dte=dte,
            strike=float(l["strike"]),
            right=str(l["right"]).upper(),
            bid=max(0.0, price),
            ask=max(0.0, price),
            mid=max(0.0, price),
            iv=max(0.01, iv),
            delta=float(l.get("delta", 0.0)),
            gamma=float(l.get("gamma", 0.0)),
            theta=float(l.get("theta", 0.0)),
            vega=float(l.get("vega", 0.0)),
        )
        out.append((oc, qty))
    return out


def _reprice_leg_greeks(spot: float, strike: float, exp: str, right: str, iv: float) -> tuple:
    """Computes fresh DTE and Black-76 spot-referenced Greeks for a rolled/new paper leg."""
    dte = compute_dte(exp)
    T = max(dte, 0.0) / 365.0
    F = max(0.01, spot * math.exp(RISK_FREE_RATE * T))
    _, delta, gamma, theta, vega = black76_greeks_scalar(
        F, strike, dte, max(0.01, iv), right.upper(), RISK_FREE_RATE, dF_dS=math.exp(RISK_FREE_RATE * T)
    )
    return dte, round(delta, 4), round(gamma, 5), round(theta, 4), round(vega, 4)


class PaperTradeDB:
    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS paper_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    family TEXT NOT NULL DEFAULT 'custom',
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    entry_spot REAL NOT NULL,
                    current_spot REAL NOT NULL,
                    entry_debit REAL NOT NULL,
                    capital_bpr REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
                    lower_trigger REAL,
                    upper_trigger REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '',
                    audit_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS paper_legs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    position_id INTEGER NOT NULL,
                    option_symbol TEXT NOT NULL,
                    expiration TEXT NOT NULL,
                    strike REAL NOT NULL,
                    right TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    current_price REAL NOT NULL,
                    entry_iv REAL NOT NULL,
                    current_iv REAL NOT NULL,
                    delta REAL NOT NULL DEFAULT 0.0,
                    gamma REAL NOT NULL DEFAULT 0.0,
                    theta REAL NOT NULL DEFAULT 0.0,
                    vega REAL NOT NULL DEFAULT 0.0,
                    dte REAL NOT NULL DEFAULT 7.0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    closed_price REAL,
                    FOREIGN KEY (position_id) REFERENCES paper_positions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS paper_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    position_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    spot REAL NOT NULL,
                    mark_pnl REAL NOT NULL,
                    net_delta REAL NOT NULL DEFAULT 0.0,
                    net_gamma REAL NOT NULL DEFAULT 0.0,
                    net_theta REAL NOT NULL DEFAULT 0.0,
                    net_vega REAL NOT NULL DEFAULT 0.0,
                    net_wvega REAL NOT NULL DEFAULT 0.0,
                    FOREIGN KEY (position_id) REFERENCES paper_positions(id) ON DELETE CASCADE
                );
                """
            )

    def create_position(self, payload: dict) -> dict:
        now = _utc_now_iso()
        legs_in: List[dict] = payload.get("legs", [])
        if not legs_in:
            raise ValueError("Cannot open a paper position with zero legs.")

        entry_spot = float(payload["entry_spot"])
        raw_cur_spot = payload.get("current_spot")
        current_spot = float(raw_cur_spot) if raw_cur_spot is not None else entry_spot

        sym = str(payload.get("symbol", "SPY")).upper()
        allow_undef = bool(payload.get("allow_undefined_risk", False))
        contracts = _legs_to_contracts(legs_in, sym)
        is_defined, _ = verify_cumulative_defined_risk(contracts)
        cap_bd = compute_capital_breakdown(contracts, current_spot)
        if not is_defined and not allow_undef:
            if payload.get("capital_bpr") is None:
                raise ValueError(
                    "Undefined-risk position cannot be saved without explicit allow_undefined_risk and finite capital_bpr."
                )

        entry_debit = sum(float(l["entry_price"]) * int(l["qty"]) * 100.0 for l in legs_in)
        if "entry_debit" in payload and payload["entry_debit"] is not None:
            entry_debit = float(payload["entry_debit"])

        unrealized = sum(
            (
                float(l["current_price"] if l.get("current_price") is not None else l["entry_price"])
                - float(l["entry_price"])
            )
            * int(l["qty"])
            * 100.0
            for l in legs_in
        )
        raw_bpr = payload.get("capital_bpr")
        if raw_bpr is not None:
            capital_bpr = max(float(raw_bpr), 50.0)
        elif cap_bd.capital is not None:
            capital_bpr = max(float(cap_bd.capital), 50.0)
        else:
            raise ValueError("Cannot determine finite capital_bpr for undefined-risk position.")

        audit_obj = (
            dict(payload["audit"])
            if isinstance(payload.get("audit"), dict)
            else {}
        )
        if not is_defined:
            audit_obj["undefined_risk_acknowledged"] = True
        audit_str = json.dumps(audit_obj) if audit_obj else str(payload.get("audit_json", "{}"))

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_positions (
                    name, symbol, family, status, opened_at, closed_at,
                    entry_spot, current_spot, entry_debit, capital_bpr,
                    realized_pnl, unrealized_pnl, lower_trigger, upper_trigger,
                    notes, tags, audit_json
                ) VALUES (?, ?, ?, 'OPEN', ?, NULL, ?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.get("name", "Custom Structure"),
                    sym,
                    payload.get("family", "custom"),
                    now,
                    entry_spot,
                    current_spot,
                    round(entry_debit, 2),
                    round(capital_bpr, 2),
                    round(unrealized, 2),
                    payload.get("lower_trigger"),
                    payload.get("upper_trigger"),
                    payload.get("notes", ""),
                    payload.get("tags", ""),
                    audit_str,
                ),
            )
            pos_id = int(cur.lastrowid)

            net_d = net_g = net_t = net_v = net_wv = 0.0
            for l in legs_in:
                qty = int(l["qty"])
                ep = float(l["entry_price"])
                cp = float(l["current_price"] if l.get("current_price") is not None else ep)
                raw_eiv = l.get("entry_iv") if l.get("entry_iv") is not None else l.get("iv")
                e_iv = float(raw_eiv if raw_eiv is not None else 0.18)
                if e_iv > 2.5:
                    e_iv = e_iv / 100.0
                raw_civ = l.get("current_iv") if l.get("current_iv") is not None else e_iv
                c_iv = float(raw_civ)
                if c_iv > 2.5:
                    c_iv = c_iv / 100.0
                delta = float(l.get("delta", 0.0))
                gamma = float(l.get("gamma", 0.0))
                theta = float(l.get("theta", 0.0))
                vega = float(l.get("vega", 0.0))
                if l.get("dte") is not None:
                    dte = float(l["dte"])
                else:
                    try:
                        dte = compute_dte(l["expiration"])
                    except ValueError:
                        dte = 7.0

                net_d += delta * qty * 100.0
                net_g += gamma * qty * 100.0
                net_t += theta * qty * 100.0
                net_v += vega * qty * 100.0
                net_wv += vega * math.sqrt(30.0 / max(dte, 1.0)) * qty * 100.0

                conn.execute(
                    """
                    INSERT INTO paper_legs (
                        position_id, option_symbol, expiration, strike, right, qty,
                        entry_price, current_price, entry_iv, current_iv,
                        delta, gamma, theta, vega, dte, status, closed_price
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL)
                    """,
                    (
                        pos_id,
                        l.get("option_symbol") or l.get("symbol") or f"{payload.get('symbol','SPY')}_{l['expiration']}_{l['strike']}{l['right']}",
                        l["expiration"],
                        float(l["strike"]),
                        str(l["right"]).upper(),
                        qty,
                        round(ep, 4),
                        round(cp, 4),
                        round(e_iv, 5),
                        round(c_iv, 5),
                        delta,
                        gamma,
                        theta,
                        vega,
                        dte,
                    ),
                )

            conn.execute(
                """
                INSERT INTO paper_snapshots (
                    position_id, timestamp, spot, mark_pnl,
                    net_delta, net_gamma, net_theta, net_vega, net_wvega
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos_id,
                    now,
                    entry_spot,
                    round(unrealized, 2),
                    round(net_d, 2),
                    round(net_g, 3),
                    round(net_t, 2),
                    round(net_v, 2),
                    round(net_wv, 2),
                ),
            )

        return self.get_position(pos_id)

    def _hydrate_position(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
        pos = dict(row)
        pos_id = pos["id"]
        legs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_legs WHERE position_id = ? ORDER BY expiration ASC, strike ASC",
                (pos_id,),
            ).fetchall()
        ]
        snaps = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_snapshots WHERE position_id = ? ORDER BY id ASC",
                (pos_id,),
            ).fetchall()
        ]
        try:
            pos["audit"] = json.loads(pos.get("audit_json") or "{}")
        except Exception:
            pos["audit"] = {}

        net_d = net_g = net_t = net_v = net_wv = 0.0
        for l in legs:
            if l["status"] == "OPEN":
                q = int(l["qty"])
                dte = max(float(l.get("dte", 7.0)), 0.25)
                net_d += float(l.get("delta", 0.0)) * q * 100.0
                net_g += float(l.get("gamma", 0.0)) * q * 100.0
                net_t += float(l.get("theta", 0.0)) * q * 100.0
                net_v += float(l.get("vega", 0.0)) * q * 100.0
                net_wv += float(l.get("vega", 0.0)) * math.sqrt(30.0 / max(dte, 1.0)) * q * 100.0

        pos["legs"] = legs
        pos["snapshots"] = snaps
        pos["total_pnl"] = round(float(pos["realized_pnl"]) + float(pos["unrealized_pnl"]), 2)
        pos["net_delta"] = round(net_d, 2)
        pos["net_gamma"] = round(net_g, 3)
        pos["net_theta"] = round(net_t, 2)
        pos["net_vega"] = round(net_v, 2)
        pos["net_wvega"] = round(net_wv, 2)
        return pos

    def get_position(self, position_id: int) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_positions WHERE id = ?", (position_id,)
            ).fetchone()
            if not row:
                raise KeyError(f"Paper position {position_id} not found.")
            return self._hydrate_position(conn, row)

    def list_positions(self, status: Optional[str] = None) -> dict:
        with self._connect() as conn:
            if status in ("OPEN", "CLOSED"):
                rows = conn.execute(
                    "SELECT * FROM paper_positions WHERE status = ? ORDER BY id DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM paper_positions ORDER BY CASE WHEN status='OPEN' THEN 0 ELSE 1 END, id DESC"
                ).fetchall()
            positions = [self._hydrate_position(conn, r) for r in rows]

        open_pos = [p for p in positions if p["status"] == "OPEN"]
        closed_pos = [p for p in positions if p["status"] == "CLOSED"]
        wins = [p for p in closed_pos if float(p["realized_pnl"]) > 0]

        summary = {
            "open_count": len(open_pos),
            "closed_count": len(closed_pos),
            "total_capital_deployed": round(sum(float(p["capital_bpr"]) for p in open_pos), 2),
            "total_unrealized_pnl": round(sum(float(p["unrealized_pnl"]) for p in open_pos), 2),
            "total_realized_pnl": round(sum(float(p["realized_pnl"]) for p in positions), 2),
            "win_rate_pct": round((len(wins) / len(closed_pos) * 100.0), 1) if closed_pos else 0.0,
            "portfolio_net_delta": round(sum(p["net_delta"] for p in open_pos), 2),
            "portfolio_net_gamma": round(sum(p["net_gamma"] for p in open_pos), 3),
            "portfolio_net_theta": round(sum(p["net_theta"] for p in open_pos), 2),
            "portfolio_net_vega": round(sum(p["net_vega"] for p in open_pos), 2),
            "portfolio_net_wvega": round(sum(p["net_wvega"] for p in open_pos), 2),
        }
        return {"summary": summary, "positions": positions}

    def mark_to_market(
        self,
        position_id: int,
        current_spot: float,
        marks_by_symbol: Dict[str, dict],
        record_snapshot: bool = True,
    ) -> dict:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            pos_row = conn.execute(
                "SELECT * FROM paper_positions WHERE id = ?", (position_id,)
            ).fetchone()
            if not pos_row:
                raise KeyError(f"Paper position {position_id} not found.")
            if pos_row["status"] != "OPEN":
                return self._hydrate_position(conn, pos_row)

            legs = conn.execute(
                "SELECT * FROM paper_legs WHERE position_id = ?", (position_id,)
            ).fetchall()

            unrealized = 0.0
            net_d = net_g = net_t = net_v = net_wv = 0.0

            for l in legs:
                if l["status"] != "OPEN":
                    continue
                osym = l["option_symbol"]
                m = marks_by_symbol.get(osym)
                cp = float(m["mid"]) if (m and "mid" in m) else float(l["current_price"])
                civ = float(m["iv"]) if (m and "iv" in m) else float(l["current_iv"])
                if civ > 2.5:
                    civ = civ / 100.0
                delta = float(m.get("delta", l["delta"])) if m else float(l["delta"])
                gamma = float(m.get("gamma", l["gamma"])) if m else float(l["gamma"])
                theta = float(m.get("theta", l["theta"])) if m else float(l["theta"])
                vega = float(m.get("vega", l["vega"])) if m else float(l["vega"])
                dte = float(m.get("dte", l["dte"])) if m else float(l["dte"])

                conn.execute(
                    """
                    UPDATE paper_legs
                    SET current_price = ?, current_iv = ?, delta = ?, gamma = ?, theta = ?, vega = ?, dte = ?
                    WHERE id = ?
                    """,
                    (round(cp, 4), round(civ, 5), delta, gamma, theta, vega, dte, l["id"]),
                )

                q = int(l["qty"])
                unrealized += (cp - float(l["entry_price"])) * q * 100.0
                net_d += delta * q * 100.0
                net_g += gamma * q * 100.0
                net_t += theta * q * 100.0
                net_v += vega * q * 100.0
                net_wv += vega * math.sqrt(30.0 / max(dte, 1.0)) * q * 100.0

            total_mark_pnl = float(pos_row["realized_pnl"]) + unrealized
            conn.execute(
                """
                UPDATE paper_positions
                SET current_spot = ?, unrealized_pnl = ?
                WHERE id = ?
                """,
                (round(current_spot, 2), round(unrealized, 2), position_id),
            )

            if record_snapshot and pos_row["status"] == "OPEN":
                conn.execute(
                    """
                    INSERT INTO paper_snapshots (
                        position_id, timestamp, spot, mark_pnl,
                        net_delta, net_gamma, net_theta, net_vega, net_wvega
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        position_id,
                        now,
                        round(current_spot, 2),
                        round(total_mark_pnl, 2),
                        round(net_d, 2),
                        round(net_g, 3),
                        round(net_t, 2),
                        round(net_v, 2),
                        round(net_wv, 2),
                    ),
                )

        return self.get_position(position_id)

    def close_or_roll_leg(
        self,
        position_id: int,
        leg_id: int,
        close_price: Optional[float] = None,
        new_leg: Optional[dict] = None,
        allow_undefined_risk: bool = False,
    ) -> dict:
        """
        Atomically closes a single open leg (crystallizing its realized P&L onto the position)
        and optionally adds a replacement leg (for rolling front shorts).
          - Recomputes new_leg DTE & Black-76 Greeks server-side from expiration & spot.
          - Validates residual portfolio defined-risk atomically; blocks closes/rolls that leave
            a naked/undefined-risk residual unless `allow_undefined_risk=True` is explicitly passed.
          - Recomputes `capital_bpr` and `entry_debit` for the remaining open legs.
          - If all legs become CLOSED and no new leg is added, marks the position CLOSED.
        """
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            pos = conn.execute(
                "SELECT * FROM paper_positions WHERE id = ?", (position_id,)
            ).fetchone()
            if not pos:
                raise KeyError(f"Paper position {position_id} not found.")
            if pos["status"] != "OPEN":
                raise ValueError(f"Position {position_id} is already CLOSED.")

            leg = conn.execute(
                "SELECT * FROM paper_legs WHERE id = ? AND position_id = ?",
                (leg_id, position_id),
            ).fetchone()
            if not leg:
                raise KeyError(f"Leg {leg_id} not found on position {position_id}.")
            if leg["status"] == "CLOSED":
                raise ValueError(f"Leg {leg_id} is already CLOSED.")

            fill = float(close_price) if close_price is not None else float(leg["current_price"])
            if not math.isfinite(fill) or fill < 0.0:
                raise ValueError(f"Invalid close_price: {close_price!r}")
            leg_realized = (fill - float(leg["entry_price"])) * int(leg["qty"]) * 100.0

            conn.execute(
                """
                UPDATE paper_legs
                SET status = 'CLOSED', closed_price = ?, current_price = ?
                WHERE id = ?
                """,
                (round(fill, 4), round(fill, 4), leg_id),
            )

            if new_leg:
                ep = float(new_leg["entry_price"])
                cp_raw = new_leg.get("current_price")
                cp = float(cp_raw) if cp_raw is not None else ep
                raw_iv = new_leg.get("entry_iv")
                if raw_iv is None:
                    raw_iv = new_leg.get("current_iv")
                if raw_iv is None:
                    raw_iv = new_leg.get("iv")
                if raw_iv is None:
                    raise ValueError("Rolled leg requires an explicit quote/implied volatility.")
                e_iv = float(raw_iv)
                if e_iv > 2.5:
                    e_iv /= 100.0
                if not math.isfinite(e_iv) or e_iv <= 0.0:
                    raise ValueError(f"Invalid implied volatility for rolled leg: {raw_iv!r}")

                new_exp = str(new_leg["expiration"])
                new_strike = float(new_leg["strike"])
                new_right = str(new_leg["right"]).upper()
                new_qty = int(new_leg["qty"])
                if new_qty == 0:
                    raise ValueError("Rolled leg quantity must be non-zero.")

                calc_dte, calc_delta, calc_gamma, calc_theta, calc_vega = _reprice_leg_greeks(
                    float(pos["current_spot"]), new_strike, new_exp, new_right, e_iv
                )
                conn.execute(
                    """
                    INSERT INTO paper_legs (
                        position_id, option_symbol, expiration, strike, right, qty,
                        entry_price, current_price, entry_iv, current_iv,
                        delta, gamma, theta, vega, dte, status, closed_price
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL)
                    """,
                    (
                        position_id,
                        new_leg.get("option_symbol") or new_leg.get("symbol") or f"{pos['symbol']}_{new_exp}_{new_strike:g}{new_right}",
                        new_exp,
                        new_strike,
                        new_right,
                        new_qty,
                        round(ep, 4),
                        round(cp, 4),
                        round(e_iv, 5),
                        round(e_iv, 5),
                        calc_delta,
                        calc_gamma,
                        calc_theta,
                        calc_vega,
                        round(calc_dte, 4),
                    ),
                )

            open_legs = conn.execute(
                "SELECT * FROM paper_legs WHERE position_id = ? AND status = 'OPEN'",
                (position_id,),
            ).fetchall()

            new_bpr = float(pos["capital_bpr"])
            new_entry_debit = float(pos["entry_debit"])
            audit_obj = {}
            try:
                audit_obj = json.loads(pos["audit_json"] or "{}")
            except Exception:
                audit_obj = {}

            if open_legs:
                open_dicts = [dict(ol) for ol in open_legs]
                res_contracts = _legs_to_contracts(open_dicts, str(pos["symbol"]))
                is_def, def_diag = verify_cumulative_defined_risk(res_contracts)
                if not is_def and not allow_undefined_risk:
                    bad = next((d for d in def_diag if not d["ok"]), None)
                    bad_txt = f" at/after {bad['expiration']}" if bad else ""
                    raise ValueError(
                        f"Risk check blocked operation: residual position would have undefined (naked) risk{bad_txt}. "
                        "Pass allow_undefined_risk=true to explicitly confirm."
                    )
                res_bd = compute_capital_breakdown(res_contracts, float(pos["current_spot"]))
                if res_bd.is_defined_risk and res_bd.capital is not None:
                    new_bpr = float(res_bd.capital)
                    audit_obj["undefined_risk_residual"] = False
                else:
                    audit_obj["undefined_risk_residual"] = True
                new_entry_debit = sum(float(ol["entry_price"]) * int(ol["qty"]) * 100.0 for ol in open_legs)
            else:
                new_entry_debit = 0.0

            new_realized = float(pos["realized_pnl"]) + leg_realized
            new_unrealized = sum(
                (float(ol["current_price"]) - float(ol["entry_price"])) * int(ol["qty"]) * 100.0
                for ol in open_legs
            )
            new_status = "OPEN" if len(open_legs) > 0 else "CLOSED"
            closed_at = None if new_status == "OPEN" else now

            conn.execute(
                """
                UPDATE paper_positions
                SET realized_pnl = ?, unrealized_pnl = ?, entry_debit = ?, capital_bpr = ?,
                    audit_json = ?, status = ?, closed_at = COALESCE(closed_at, ?)
                WHERE id = ?
                """,
                (
                    round(new_realized, 2),
                    round(new_unrealized, 2),
                    round(new_entry_debit, 2),
                    round(new_bpr, 2),
                    json.dumps(audit_obj),
                    new_status,
                    closed_at,
                    position_id,
                ),
            )

            net_d = sum(float(ol["delta"]) * int(ol["qty"]) * 100.0 for ol in open_legs)
            net_g = sum(float(ol["gamma"]) * int(ol["qty"]) * 100.0 for ol in open_legs)
            net_t = sum(float(ol["theta"]) * int(ol["qty"]) * 100.0 for ol in open_legs)
            net_v = sum(float(ol["vega"]) * int(ol["qty"]) * 100.0 for ol in open_legs)
            net_wv = sum(
                float(ol["vega"]) * math.sqrt(30.0 / max(float(ol["dte"]), 1.0)) * int(ol["qty"]) * 100.0
                for ol in open_legs
            )

            conn.execute(
                """
                INSERT INTO paper_snapshots (
                    position_id, timestamp, spot, mark_pnl,
                    net_delta, net_gamma, net_theta, net_vega, net_wvega
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    position_id,
                    now,
                    float(pos["current_spot"]),
                    round(new_realized + new_unrealized, 2),
                    round(net_d, 2),
                    round(net_g, 3),
                    round(net_t, 2),
                    round(net_v, 2),
                    round(net_wv, 2),
                ),
            )

        return self.get_position(position_id)

    def close_position(
        self,
        position_id: int,
        custom_fills: Optional[Dict[int, float]] = None,
        notes: Optional[str] = None,
    ) -> dict:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            pos = conn.execute(
                "SELECT * FROM paper_positions WHERE id = ?", (position_id,)
            ).fetchone()
            if not pos:
                raise KeyError(f"Paper position {position_id} not found.")
            if pos["status"] == "CLOSED":
                return self._hydrate_position(conn, pos)

            open_legs = conn.execute(
                "SELECT * FROM paper_legs WHERE position_id = ? AND status = 'OPEN'",
                (position_id,),
            ).fetchall()

            added_realized = 0.0
            for l in open_legs:
                lid = int(l["id"])
                fill = (
                    float(custom_fills[lid])
                    if (custom_fills and lid in custom_fills)
                    else float(l["current_price"])
                )
                added_realized += (fill - float(l["entry_price"])) * int(l["qty"]) * 100.0
                conn.execute(
                    """
                    UPDATE paper_legs
                    SET status = 'CLOSED', closed_price = ?, current_price = ?
                    WHERE id = ?
                    """,
                    (round(fill, 4), round(fill, 4), lid),
                )

            final_realized = float(pos["realized_pnl"]) + added_realized
            updated_notes = notes if notes is not None else pos["notes"]
            conn.execute(
                """
                UPDATE paper_positions
                SET status = 'CLOSED', closed_at = ?, realized_pnl = ?, unrealized_pnl = 0.0, notes = ?
                WHERE id = ?
                """,
                (now, round(final_realized, 2), updated_notes, position_id),
            )

            conn.execute(
                """
                INSERT INTO paper_snapshots (
                    position_id, timestamp, spot, mark_pnl,
                    net_delta, net_gamma, net_theta, net_vega, net_wvega
                ) VALUES (?, ?, ?, ?, 0.0, 0.0, 0.0, 0.0, 0.0)
                """,
                (position_id, now, float(pos["current_spot"]), round(final_realized, 2)),
            )

        return self.get_position(position_id)

    def update_journal(self, position_id: int, notes: str, tags: str) -> dict:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE paper_positions SET notes = ?, tags = ? WHERE id = ?",
                (notes, tags, position_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Paper position {position_id} not found.")
        return self.get_position(position_id)

    def delete_position(self, position_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM paper_positions WHERE id = ?", (position_id,))
            return cur.rowcount > 0

    def export_csv(self) -> str:
        data = self.list_positions()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ID",
                "Status",
                "Symbol",
                "Name",
                "Family",
                "Opened_At",
                "Closed_At",
                "Entry_Spot",
                "Current_Spot",
                "Entry_Debit",
                "Capital_BPR",
                "Realized_PnL",
                "Unrealized_PnL",
                "Total_PnL",
                "Lower_Trigger",
                "Upper_Trigger",
                "Tags",
                "Notes",
                "Legs",
            ]
        )
        for p in data["positions"]:
            legs_str = " | ".join(
                f"{'+' if l['qty']>0 else ''}{l['qty']} {l['expiration']} {l['strike']:g}{l['right']} "
                f"(entry ${l['entry_price']:.2f}, mark ${l['current_price']:.2f}, {l['status']})"
                for l in p["legs"]
            )
            writer.writerow(
                [
                    p["id"],
                    p["status"],
                    p["symbol"],
                    p["name"],
                    p["family"],
                    p["opened_at"],
                    p["closed_at"] or "",
                    p["entry_spot"],
                    p["current_spot"],
                    p["entry_debit"],
                    p["capital_bpr"],
                    p["realized_pnl"],
                    p["unrealized_pnl"],
                    p["total_pnl"],
                    p["lower_trigger"] if p["lower_trigger"] is not None else "",
                    p["upper_trigger"] if p["upper_trigger"] is not None else "",
                    p["tags"],
                    p["notes"],
                    legs_str,
                ]
            )
        return buf.getvalue()
