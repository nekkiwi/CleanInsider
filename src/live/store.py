"""SQLite (WAL) state store for the live daemon.

Tables: filings, events, signals, orders, positions, daily_equity, kill_switch,
heartbeat, lease, kv. All writes are idempotent upserts keyed by accession or
client_order_id. Schema is versioned via ``PRAGMA user_version`` migrations.

Timestamps are stored as ISO-8601 strings WITH offset (UTC); dates as
``YYYY-MM-DD``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# --------------------------------------------------------------------------- #
# Migrations. Append only; never edit a shipped migration.
# --------------------------------------------------------------------------- #
MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE filings (
        accession TEXT PRIMARY KEY,
        ticker TEXT, issuer_cik TEXT, issuer_name TEXT,
        accepted_at TEXT, document_type TEXT,
        status TEXT NOT NULL,             -- parsed | parse_error | ignored
        error TEXT,
        seen_at TEXT NOT NULL
    );
    CREATE TABLE events (
        accession TEXT PRIMARY KEY,
        issuer_cik TEXT NOT NULL, ticker TEXT NOT NULL,
        owner_key TEXT NOT NULL, owner_name TEXT,
        roles TEXT NOT NULL,              -- JSON list
        officer_title TEXT,
        accepted_at TEXT NOT NULL,
        transaction_date TEXT,
        shares REAL, avg_price REAL, value REAL,
        is_10b5_1 INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX ix_events_issuer_time ON events(issuer_cik, accepted_at);
    CREATE TABLE signals (
        accession TEXT PRIMARY KEY,
        ticker TEXT NOT NULL, issuer_cik TEXT,
        decided_at TEXT NOT NULL,
        accepted INTEGER NOT NULL,
        reasons TEXT NOT NULL,            -- JSON list
        session TEXT,                     -- rth | ext | next_open
        not_before TEXT,                  -- earliest submit time
        deadline TEXT,                    -- give up after this
        status TEXT NOT NULL,             -- pending | submitted | skipped | expired
        detail TEXT
    );
    CREATE INDEX ix_signals_status ON signals(status);
    CREATE TABLE orders (
        client_order_id TEXT PRIMARY KEY,
        accession TEXT, broker_order_id TEXT,
        symbol TEXT NOT NULL, side TEXT NOT NULL,
        purpose TEXT NOT NULL,            -- entry | protect | exit | flatten
        qty REAL NOT NULL, limit_price REAL,
        extended_hours INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,             -- pending_submit|new|...|filled|canceled|rejected|unknown
        filled_qty REAL NOT NULL DEFAULT 0, filled_avg_price REAL,
        submitted_at TEXT, filled_at TEXT, updated_at TEXT NOT NULL,
        tp_leg_id TEXT, sl_leg_id TEXT,
        error TEXT
    );
    CREATE INDEX ix_orders_status ON orders(status);
    CREATE TABLE positions (
        entry_client_order_id TEXT PRIMARY KEY,
        accession TEXT, symbol TEXT NOT NULL,
        qty REAL NOT NULL, entry_price REAL NOT NULL, entry_time TEXT NOT NULL,
        planned_exit_date TEXT NOT NULL,
        tp_price REAL, sl_price REAL,
        protect_client_order_id TEXT,
        exit_client_order_id TEXT,
        status TEXT NOT NULL,             -- open | closing | closed
        exit_reason TEXT, exit_price REAL, exit_time TEXT, realized_pnl REAL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX ix_positions_status ON positions(status);
    CREATE TABLE daily_equity (
        day TEXT PRIMARY KEY,
        start_equity REAL NOT NULL, last_equity REAL NOT NULL,
        high_water REAL NOT NULL, updated_at TEXT NOT NULL
    );
    CREATE TABLE kill_switch (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        active INTEGER NOT NULL, reason TEXT, tripped_at TEXT,
        reset_at TEXT, reset_by TEXT
    );
    INSERT INTO kill_switch (id, active) VALUES (1, 0);
    CREATE TABLE heartbeat (
        component TEXT PRIMARY KEY, ts_utc TEXT NOT NULL, detail TEXT
    );
    CREATE TABLE lease (
        name TEXT PRIMARY KEY, holder TEXT NOT NULL, expires_at TEXT NOT NULL
    );
    CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """,
    # v2: order creation time (retry backoff / per-day attempt counting) and
    # kill-switch high-water rebase audit
    """
    ALTER TABLE orders ADD COLUMN created_at TEXT;
    UPDATE orders SET created_at = updated_at WHERE created_at IS NULL;
    ALTER TABLE kill_switch ADD COLUMN hwm_rebased_to REAL;
    """,
    # v3: issuer cooldown anchored on the last QUALIFYING filing (pre-registered,
    # = research dedupe): acceptance time of filings that passed every rule
    # filter, whether or not they were traded
    """
    ALTER TABLE signals ADD COLUMN cooldown_anchor_at TEXT;
    CREATE INDEX ix_signals_anchor ON signals(ticker, cooldown_anchor_at);
    """,
    # v4: T-bill ETF cash sweep orders, kept apart from strategy orders so
    # reconcile / protection / exits / risk counts / prereg stats never see them
    """
    CREATE TABLE sweep_orders (
        client_order_id TEXT PRIMARY KEY,
        day TEXT NOT NULL, direction TEXT NOT NULL, seq INTEGER NOT NULL,
        symbol TEXT NOT NULL, side TEXT NOT NULL,
        qty REAL NOT NULL, limit_price REAL,
        status TEXT NOT NULL,
        filled_qty REAL NOT NULL DEFAULT 0, filled_avg_price REAL,
        broker_order_id TEXT, error TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    );
    CREATE INDEX ix_sweep_day ON sweep_orders(day, direction);
    """,
    # v5: monitoring only (never read by the trading path).
    #  * detection latency per filing: the atom entry's own timestamp, when a
    #    poll first listed it, when its XML was parsed (src/live/latency.py)
    #  * missed-filing audit against the EDGAR daily index (src/live/coverage.py)
    #  * paper fills vs historical SIP quotes / bars (src/live/fill_audit.py)
    """
    ALTER TABLE filings ADD COLUMN feed_updated TEXT;
    ALTER TABLE filings ADD COLUMN feed_seen_at TEXT;
    ALTER TABLE filings ADD COLUMN fetched_at TEXT;
    CREATE INDEX ix_filings_accepted ON filings(accepted_at);
    CREATE TABLE coverage_days (
        day TEXT PRIMARY KEY,
        status TEXT NOT NULL,             -- pending | done | unavailable
        summary TEXT NOT NULL,            -- JSON
        updated_at TEXT NOT NULL
    );
    CREATE TABLE fill_audit (
        key TEXT PRIMARY KEY,             -- entry:<coid> | exit:<entry coid>
        kind TEXT NOT NULL,               -- entry | exit
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        outcome TEXT NOT NULL,            -- filled | unfilled | error
        ref_at TEXT, fill_at TEXT, end_at TEXT,
        fill_price REAL, limit_price REAL,
        sip_bid_ref REAL, sip_ask_ref REAL,
        sip_bid_fill REAL, sip_ask_fill REAL,
        paper_edge_bps REAL,              -- + = paper fill better than SIP touch
        shortfall_ref_bps REAL,           -- fill vs SIP touch at ref time
        touched INTEGER,                  -- SIP traded through the limit in window
        window_low REAL, window_high REAL,
        source TEXT, detail TEXT, error TEXT,
        audited_at TEXT NOT NULL
    );
    """,
]

TERMINAL_ORDER_STATUSES = frozenset(
    {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        raise ValueError("naive datetime")
    return dt.astimezone(timezone.utc).isoformat()


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class EventRow:
    accession: str
    issuer_cik: str
    ticker: str
    owner_key: str
    owner_name: str
    roles: tuple[str, ...]
    officer_title: str
    accepted_at: datetime
    transaction_date: date | None
    shares: float | None
    avg_price: float | None
    value: float | None
    is_10b5_1: bool


@dataclass(frozen=True)
class OrderRow:
    client_order_id: str
    accession: str | None
    broker_order_id: str | None
    symbol: str
    side: str
    purpose: str
    qty: float
    limit_price: float | None
    extended_hours: bool
    status: str
    filled_qty: float
    filled_avg_price: float | None
    submitted_at: datetime | None
    filled_at: datetime | None
    tp_leg_id: str | None
    sl_leg_id: str | None
    error: str | None
    updated_at: datetime | None = None
    created_at: datetime | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_ORDER_STATUSES


@dataclass(frozen=True)
class PositionRow:
    entry_client_order_id: str
    accession: str | None
    symbol: str
    qty: float
    entry_price: float
    entry_time: datetime
    planned_exit_date: date
    tp_price: float | None
    sl_price: float | None
    protect_client_order_id: str | None
    exit_client_order_id: str | None
    status: str
    exit_reason: str | None
    exit_price: float | None
    exit_time: datetime | None
    realized_pnl: float | None


@dataclass(frozen=True)
class SignalRow:
    accession: str
    ticker: str
    issuer_cik: str | None
    decided_at: datetime
    accepted: bool
    reasons: tuple[str, ...]
    session: str | None
    not_before: datetime | None
    deadline: datetime | None
    status: str
    detail: dict[str, Any]
    # acceptance time if this filing anchors the issuer cooldown, else None
    cooldown_anchor_at: datetime | None = None


@dataclass(frozen=True)
class SweepOrderRow:
    client_order_id: str
    day: date
    direction: str  # in | out
    seq: int
    symbol: str
    side: str
    qty: float
    limit_price: float | None
    status: str
    filled_qty: float
    filled_avg_price: float | None
    broker_order_id: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_ORDER_STATUSES


@dataclass(frozen=True)
class FilingTiming:
    """Detection timestamps of one filing (monitoring; src/live/latency.py)."""

    accession: str
    ticker: str | None
    status: str
    accepted_at: datetime
    feed_updated: datetime | None  # the atom entry's own <updated>
    feed_seen_at: datetime | None  # the poll that first listed it
    fetched_at: datetime | None  # index page + XML fetched and parsed
    recorded_at: datetime | None  # row written (seen_at column)


@dataclass(frozen=True)
class KillSwitchState:
    active: bool
    reason: str | None
    tripped_at: datetime | None


class Store:
    """Single-connection SQLite store; safe to share across threads via a lock."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(path), check_same_thread=False, isolation_level=None, timeout=30
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _q(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params))

    def _x(self, sql: str, params: tuple | dict = ()) -> None:
        with self.tx() as c:
            c.execute(sql, params)

    @property
    def schema_version(self) -> int:
        return int(self._q("PRAGMA user_version")[0][0])

    def _migrate(self) -> None:
        current = self.schema_version
        for version, script in enumerate(MIGRATIONS, start=1):
            if version <= current:
                continue
            with self._lock:
                # executescript commits implicitly; run as one script incl. version bump
                self._conn.executescript(
                    f"BEGIN;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;"
                )

    def backup_to(self, dest: Path | str) -> None:
        """Consistent online snapshot (used by state sync)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(str(dest))
            try:
                self._conn.backup(target)
            finally:
                target.close()

    # ------------------------------------------------------------------ #
    # filings / events
    # ------------------------------------------------------------------ #
    def filings_with_status(self, status: str) -> list[str]:
        rows = self._q(
            "SELECT accession FROM filings WHERE status=? ORDER BY seen_at", (status,)
        )
        return [r["accession"] for r in rows]

    def get_event(self, accession: str) -> EventRow | None:
        rows = self._q("SELECT * FROM events WHERE accession=?", (accession,))
        return _event(rows[0]) if rows else None

    def has_filing(self, accession: str) -> bool:
        return bool(self._q("SELECT 1 FROM filings WHERE accession=?", (accession,)))

    def record_filing(
        self,
        accession: str,
        status: str,
        *,
        ticker: str | None = None,
        issuer_cik: str | None = None,
        issuer_name: str | None = None,
        accepted_at: datetime | None = None,
        document_type: str | None = None,
        error: str | None = None,
        seen_at: datetime | None = None,
        feed_updated: datetime | None = None,
        feed_seen_at: datetime | None = None,
        fetched_at: datetime | None = None,
    ) -> None:
        # latency columns keep the FIRST value written (first sighting)
        self._x(
            """INSERT INTO filings (accession, ticker, issuer_cik, issuer_name,
                   accepted_at, document_type, status, error, seen_at,
                   feed_updated, feed_seen_at, fetched_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(accession) DO UPDATE SET
                   status=excluded.status, error=excluded.error,
                   ticker=COALESCE(excluded.ticker, filings.ticker),
                   accepted_at=COALESCE(excluded.accepted_at, filings.accepted_at),
                   feed_updated=COALESCE(filings.feed_updated, excluded.feed_updated),
                   feed_seen_at=COALESCE(filings.feed_seen_at, excluded.feed_seen_at),
                   fetched_at=COALESCE(filings.fetched_at, excluded.fetched_at)""",
            (
                accession,
                ticker,
                issuer_cik,
                issuer_name,
                iso(accepted_at),
                document_type,
                status,
                error,
                iso(seen_at or utcnow()),
                iso(feed_updated),
                iso(feed_seen_at),
                iso(fetched_at),
            ),
        )

    def filing_status(self, accession: str) -> str | None:
        rows = self._q("SELECT status FROM filings WHERE accession=?", (accession,))
        return str(rows[0]["status"]) if rows else None

    def filing_timings(self, start: datetime, end: datetime) -> list[FilingTiming]:
        """Filings ACCEPTED in [start, end) with their detection timestamps."""
        rows = self._q(
            """SELECT accession, ticker, status, accepted_at, feed_updated,
                      feed_seen_at, fetched_at, seen_at
               FROM filings WHERE accepted_at>=? AND accepted_at<?
               ORDER BY accepted_at""",
            (iso(start), iso(end)),
        )
        return [
            FilingTiming(
                accession=r["accession"],
                ticker=r["ticker"],
                status=r["status"],
                accepted_at=parse_iso(r["accepted_at"]),  # type: ignore[arg-type]
                feed_updated=parse_iso(r["feed_updated"]),
                feed_seen_at=parse_iso(r["feed_seen_at"]),
                fetched_at=parse_iso(r["fetched_at"]),
                recorded_at=parse_iso(r["seen_at"]),
            )
            for r in rows
        ]

    def first_filing_seen_at(self) -> datetime | None:
        rows = self._q("SELECT MIN(seen_at) AS t FROM filings")
        return parse_iso(rows[0]["t"]) if rows and rows[0]["t"] else None

    def upsert_event(self, e: EventRow) -> None:
        self._x(
            """INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(accession) DO NOTHING""",
            (
                e.accession,
                e.issuer_cik,
                e.ticker,
                e.owner_key,
                e.owner_name,
                json.dumps(list(e.roles)),
                e.officer_title,
                iso(e.accepted_at),
                e.transaction_date.isoformat() if e.transaction_date else None,
                e.shares,
                e.avg_price,
                e.value,
                int(e.is_10b5_1),
            ),
        )

    def events_for_issuer(
        self, issuer_cik: str, start: datetime, end: datetime
    ) -> list[EventRow]:
        """Events with start <= accepted_at <= end (point-in-time window)."""
        rows = self._q(
            """SELECT * FROM events WHERE issuer_cik=? AND accepted_at>=?
               AND accepted_at<=? ORDER BY accepted_at""",
            (issuer_cik, iso(start), iso(end)),
        )
        return [_event(r) for r in rows]

    def events_between(self, start: datetime, end: datetime) -> list[EventRow]:
        rows = self._q(
            "SELECT * FROM events WHERE accepted_at>=? AND accepted_at<? ORDER BY accepted_at",
            (iso(start), iso(end)),
        )
        return [_event(r) for r in rows]

    # ------------------------------------------------------------------ #
    # signals
    # ------------------------------------------------------------------ #
    def upsert_signal(self, s: SignalRow) -> bool:
        """Insert a signal; returns False if one already exists (idempotent)."""
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO signals (accession, ticker, issuer_cik, decided_at,
                       accepted, reasons, session, not_before, deadline, status,
                       detail, cooldown_anchor_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(accession) DO NOTHING""",
                (
                    s.accession,
                    s.ticker,
                    s.issuer_cik,
                    iso(s.decided_at),
                    int(s.accepted),
                    json.dumps(list(s.reasons)),
                    s.session,
                    iso(s.not_before),
                    iso(s.deadline),
                    s.status,
                    json.dumps(s.detail, default=str),
                    iso(s.cooldown_anchor_at),
                ),
            )
            return cur.rowcount == 1

    def set_signal_status(
        self, accession: str, status: str, reason: str | None = None
    ) -> None:
        with self.tx() as c:
            if reason:
                row = c.execute(
                    "SELECT reasons FROM signals WHERE accession=?", (accession,)
                ).fetchone()
                reasons = json.loads(row["reasons"]) if row else []
                reasons.append(reason)
                c.execute(
                    "UPDATE signals SET status=?, reasons=? WHERE accession=?",
                    (status, json.dumps(reasons), accession),
                )
            else:
                c.execute(
                    "UPDATE signals SET status=? WHERE accession=?", (status, accession)
                )

    def get_signal(self, accession: str) -> SignalRow | None:
        rows = self._q("SELECT * FROM signals WHERE accession=?", (accession,))
        return _signal(rows[0]) if rows else None

    def pending_signals(self) -> list[SignalRow]:
        rows = self._q(
            "SELECT * FROM signals WHERE status='pending' ORDER BY decided_at"
        )
        return [_signal(r) for r in rows]

    def last_entry_signal_time(self, ticker: str) -> datetime | None:
        """Most recent accepted signal that reached the broker (cooldown)."""
        rows = self._q(
            """SELECT MAX(decided_at) AS t FROM signals WHERE ticker=? AND accepted=1
               AND status IN ('pending','submitted')""",
            (ticker,),
        )
        return parse_iso(rows[0]["t"]) if rows else None

    def last_cooldown_anchor(self, ticker: str) -> datetime | None:
        """Acceptance time of the ticker's last qualifying filing (cooldown)."""
        rows = self._q(
            "SELECT MAX(cooldown_anchor_at) AS t FROM signals WHERE ticker=?",
            (ticker,),
        )
        return parse_iso(rows[0]["t"]) if rows else None

    def signals_between(self, start: datetime, end: datetime) -> list[SignalRow]:
        rows = self._q(
            "SELECT * FROM signals WHERE decided_at>=? AND decided_at<? ORDER BY decided_at",
            (iso(start), iso(end)),
        )
        return [_signal(r) for r in rows]

    # ------------------------------------------------------------------ #
    # orders
    # ------------------------------------------------------------------ #
    def insert_order_intent(
        self,
        client_order_id: str,
        *,
        accession: str | None,
        symbol: str,
        side: str,
        purpose: str,
        qty: float,
        limit_price: float | None,
        extended_hours: bool,
        now: datetime,
    ) -> bool:
        """Write-ahead record BEFORE submitting. False if the id already exists."""
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO orders (client_order_id, accession, symbol, side, purpose,
                       qty, limit_price, extended_hours, status, updated_at, created_at)
                   VALUES (?,?,?,?,?,?,?,?, 'pending_submit', ?, ?)
                   ON CONFLICT(client_order_id) DO NOTHING""",
                (
                    client_order_id,
                    accession,
                    symbol,
                    side,
                    purpose,
                    qty,
                    limit_price,
                    int(extended_hours),
                    iso(now),
                    iso(now),
                ),
            )
            return cur.rowcount == 1

    def orders_for(self, accession: str | None, purpose: str) -> list[OrderRow]:
        """Every order row (any status) for one trade + purpose, oldest first."""
        rows = self._q(
            """SELECT * FROM orders WHERE accession IS ? AND purpose=?
               ORDER BY COALESCE(created_at, updated_at)""",
            (accession, purpose),
        )
        return [_order(r) for r in rows]

    def orders_for_symbol(self, symbol: str) -> list[OrderRow]:
        return [
            _order(r) for r in self._q("SELECT * FROM orders WHERE symbol=?", (symbol,))
        ]

    def update_order(self, client_order_id: str, now: datetime, **fields: Any) -> None:
        allowed = {
            "broker_order_id",
            "status",
            "filled_qty",
            "filled_avg_price",
            "submitted_at",
            "filled_at",
            "tp_leg_id",
            "sl_leg_id",
            "error",
            "qty",
            "limit_price",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown order fields {bad}")
        vals = {k: iso(v) if isinstance(v, datetime) else v for k, v in fields.items()}
        sets = ", ".join(f"{k}=:{k}" for k in vals)
        vals.update(coid=client_order_id, now=iso(now))
        self._x(
            f"UPDATE orders SET {sets}{',' if sets else ''} updated_at=:now "
            "WHERE client_order_id=:coid",
            vals,
        )

    def get_order(self, client_order_id: str) -> OrderRow | None:
        rows = self._q(
            "SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)
        )
        return _order(rows[0]) if rows else None

    def open_orders(self, purpose: str | None = None) -> list[OrderRow]:
        placeholders = ",".join("?" * len(TERMINAL_ORDER_STATUSES))
        sql = f"SELECT * FROM orders WHERE status NOT IN ({placeholders})"
        params: list[Any] = sorted(TERMINAL_ORDER_STATUSES)
        if purpose:
            sql += " AND purpose=?"
            params.append(purpose)
        return [_order(r) for r in self._q(sql, tuple(params))]

    def orders_submitted_on(self, day_start: datetime, day_end: datetime) -> int:
        rows = self._q(
            """SELECT COUNT(*) FROM orders WHERE purpose='entry' AND submitted_at>=?
               AND submitted_at<?""",
            (iso(day_start), iso(day_end)),
        )
        return int(rows[0][0])

    # ------------------------------------------------------------------ #
    # positions
    # ------------------------------------------------------------------ #
    def upsert_position(
        self,
        entry_client_order_id: str,
        *,
        accession: str | None,
        symbol: str,
        qty: float,
        entry_price: float,
        entry_time: datetime,
        planned_exit_date: date,
        tp_price: float | None,
        sl_price: float | None,
        now: datetime,
    ) -> None:
        self._x(
            """INSERT INTO positions (entry_client_order_id, accession, symbol, qty,
                   entry_price, entry_time, planned_exit_date, tp_price, sl_price,
                   status, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,'open',?)
               ON CONFLICT(entry_client_order_id) DO UPDATE SET
                   qty=excluded.qty, entry_price=excluded.entry_price,
                   updated_at=excluded.updated_at
               WHERE positions.status IN ('open')""",
            (
                entry_client_order_id,
                accession,
                symbol,
                qty,
                entry_price,
                iso(entry_time),
                planned_exit_date.isoformat(),
                tp_price,
                sl_price,
                iso(now),
            ),
        )

    def update_position(
        self, entry_client_order_id: str, now: datetime, **fields: Any
    ) -> None:
        allowed = {
            "qty",
            "status",
            "protect_client_order_id",
            "exit_client_order_id",
            "exit_reason",
            "exit_price",
            "exit_time",
            "realized_pnl",
            "tp_price",
            "sl_price",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown position fields {bad}")
        vals = {k: iso(v) if isinstance(v, datetime) else v for k, v in fields.items()}
        sets = ", ".join(f"{k}=:{k}" for k in vals)
        vals.update(coid=entry_client_order_id, now=iso(now))
        self._x(
            f"UPDATE positions SET {sets}, updated_at=:now "
            "WHERE entry_client_order_id=:coid",
            vals,
        )

    def get_position(self, entry_client_order_id: str) -> PositionRow | None:
        rows = self._q(
            "SELECT * FROM positions WHERE entry_client_order_id=?",
            (entry_client_order_id,),
        )
        return _position(rows[0]) if rows else None

    def active_positions(self) -> list[PositionRow]:
        rows = self._q(
            "SELECT * FROM positions WHERE status IN ('open','closing') ORDER BY entry_time"
        )
        return [_position(r) for r in rows]

    def positions_closed_between(
        self, start: datetime, end: datetime
    ) -> list[PositionRow]:
        rows = self._q(
            """SELECT * FROM positions WHERE status='closed' AND exit_time>=?
               AND exit_time<? ORDER BY exit_time""",
            (iso(start), iso(end)),
        )
        return [_position(r) for r in rows]

    # ------------------------------------------------------------------ #
    # equity / kill switch / heartbeat / lease / kv
    # ------------------------------------------------------------------ #
    def record_equity(self, day: date, equity: float, now: datetime) -> dict:
        """Upsert today's equity; returns start/last/high_water for the day.

        high_water carries the all-time max across days (for drawdown).
        """
        with self.tx() as c:
            prev = c.execute("SELECT MAX(high_water) FROM daily_equity").fetchone()[0]
            hw = max(float(prev or 0.0), equity)
            c.execute(
                """INSERT INTO daily_equity (day, start_equity, last_equity, high_water,
                       updated_at) VALUES (?,?,?,?,?)
                   ON CONFLICT(day) DO UPDATE SET last_equity=excluded.last_equity,
                       high_water=MAX(daily_equity.high_water, excluded.high_water),
                       updated_at=excluded.updated_at""",
                (day.isoformat(), equity, equity, hw, iso(now)),
            )
            row = c.execute(
                "SELECT * FROM daily_equity WHERE day=?", (day.isoformat(),)
            ).fetchone()
            return dict(row)

    def set_day_start_equity(self, day: date, start_equity: float) -> None:
        self._x(
            "UPDATE daily_equity SET start_equity=? WHERE day=?",
            (start_equity, day.isoformat()),
        )

    def day_start_equity(self, day: date) -> float | None:
        rows = self._q(
            "SELECT start_equity FROM daily_equity WHERE day=?", (day.isoformat(),)
        )
        return float(rows[0]["start_equity"]) if rows else None

    def kill_switch(self) -> KillSwitchState:
        r = self._q("SELECT * FROM kill_switch WHERE id=1")[0]
        return KillSwitchState(
            bool(r["active"]), r["reason"], parse_iso(r["tripped_at"])
        )

    def trip_kill_switch(self, reason: str, now: datetime) -> bool:
        """Activate; returns True if this call changed the state."""
        with self.tx() as c:
            cur = c.execute(
                """UPDATE kill_switch SET active=1, reason=?, tripped_at=?
                   WHERE id=1 AND active=0""",
                (reason, iso(now)),
            )
            return cur.rowcount == 1

    def reset_kill_switch(
        self, by: str, now: datetime, rebase_high_water_to: float | None = None
    ) -> None:
        """Clear the switch. ``rebase_high_water_to`` (current equity) lowers the
        drawdown high-water mark so the switch does not re-trip immediately."""
        with self.tx() as c:
            c.execute(
                """UPDATE kill_switch SET active=0, reset_at=?, reset_by=?,
                   hwm_rebased_to=? WHERE id=1""",
                (iso(now), by, rebase_high_water_to),
            )
            if rebase_high_water_to is not None:
                c.execute(
                    "UPDATE daily_equity SET high_water=MIN(high_water, ?)",
                    (rebase_high_water_to,),
                )

    def high_water(self) -> float | None:
        v = self._q("SELECT MAX(high_water) FROM daily_equity")[0][0]
        return float(v) if v is not None else None

    def heartbeat(self, component: str, now: datetime, detail: str = "") -> None:
        self._x(
            """INSERT INTO heartbeat VALUES (?,?,?) ON CONFLICT(component)
               DO UPDATE SET ts_utc=excluded.ts_utc, detail=excluded.detail""",
            (component, iso(now), detail),
        )

    def last_heartbeat(self, component: str) -> datetime | None:
        rows = self._q("SELECT ts_utc FROM heartbeat WHERE component=?", (component,))
        return parse_iso(rows[0]["ts_utc"]) if rows else None

    def last_heartbeat_detail(self, component: str) -> str | None:
        rows = self._q("SELECT detail FROM heartbeat WHERE component=?", (component,))
        return rows[0]["detail"] if rows else None

    # ------------------------------------------------------------------ #
    # read-only views for the dashboard (src/live/dashboard.py)
    # ------------------------------------------------------------------ #
    def equity_history(self) -> list[dict]:
        """Every daily_equity row, oldest first."""
        rows = self._q(
            "SELECT day, start_equity, last_equity, high_water FROM daily_equity "
            "ORDER BY day"
        )
        return [
            {
                "day": r["day"],
                "start": float(r["start_equity"]),
                "last": float(r["last_equity"]),
                "high_water": float(r["high_water"]),
            }
            for r in rows
        ]

    def filing_status_counts(self, start: datetime, end: datetime) -> dict[str, int]:
        """Filings first seen in [start, end), counted by status."""
        rows = self._q(
            "SELECT status, COUNT(*) AS n FROM filings WHERE seen_at>=? AND seen_at<? "
            "GROUP BY status",
            (iso(start), iso(end)),
        )
        return {str(r["status"]): int(r["n"]) for r in rows}

    def orders_created_between(
        self, start: datetime, end: datetime, purpose: str
    ) -> list[OrderRow]:
        rows = self._q(
            """SELECT * FROM orders WHERE purpose=? AND COALESCE(created_at, updated_at)>=?
               AND COALESCE(created_at, updated_at)<?
               ORDER BY COALESCE(created_at, updated_at)""",
            (purpose, iso(start), iso(end)),
        )
        return [_order(r) for r in rows]

    def acquire_lease(
        self, name: str, holder: str, ttl_s: float, now: datetime
    ) -> Optional[str]:
        """Take or renew the lease. Returns None on success, else current holder."""
        with self.tx() as c:
            row = c.execute("SELECT * FROM lease WHERE name=?", (name,)).fetchone()
            if row and row["holder"] != holder:
                exp = parse_iso(row["expires_at"])
                if exp is not None and exp > now:
                    return str(row["holder"])
            c.execute(
                """INSERT INTO lease VALUES (?,?,?) ON CONFLICT(name) DO UPDATE SET
                   holder=excluded.holder, expires_at=excluded.expires_at""",
                (name, holder, iso(now + timedelta(seconds=ttl_s))),
            )
            return None

    def release_lease(self, name: str, holder: str) -> None:
        self._x("DELETE FROM lease WHERE name=? AND holder=?", (name, holder))

    def lease_holder(self, name: str, now: datetime) -> str | None:
        rows = self._q("SELECT * FROM lease WHERE name=?", (name,))
        if not rows:
            return None
        exp = parse_iso(rows[0]["expires_at"])
        return str(rows[0]["holder"]) if exp and exp > now else None

    # ------------------------------------------------------------------ #
    # cash sweep orders
    # ------------------------------------------------------------------ #
    def insert_sweep_order(
        self,
        client_order_id: str,
        *,
        day: date,
        direction: str,
        seq: int,
        symbol: str,
        side: str,
        qty: float,
        limit_price: float | None,
        now: datetime,
        status: str = "pending_submit",
    ) -> bool:
        """Write-ahead row BEFORE submitting. False if the id already exists."""
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO sweep_orders (client_order_id, day, direction, seq,
                       symbol, side, qty, limit_price, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(client_order_id) DO NOTHING""",
                (
                    client_order_id,
                    day.isoformat(),
                    direction,
                    seq,
                    symbol,
                    side,
                    qty,
                    limit_price,
                    status,
                    iso(now),
                    iso(now),
                ),
            )
            return cur.rowcount == 1

    def update_sweep_order(
        self, client_order_id: str, now: datetime, **fields: Any
    ) -> None:
        allowed = {
            "status",
            "filled_qty",
            "filled_avg_price",
            "broker_order_id",
            "error",
            "qty",
            "limit_price",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown sweep order fields {bad}")
        sets = ", ".join(f"{k}=?" for k in fields)
        self._x(
            f"UPDATE sweep_orders SET {sets}, updated_at=? WHERE client_order_id=?",
            (*fields.values(), iso(now), client_order_id),
        )

    def sweep_orders(
        self, *, day: date | None = None, open_only: bool = False
    ) -> list[SweepOrderRow]:
        sql, params = "SELECT * FROM sweep_orders WHERE 1=1", []
        if day is not None:
            sql += " AND day=?"
            params.append(day.isoformat())
        rows = [_sweep(r) for r in self._q(sql + " ORDER BY created_at", tuple(params))]
        return [r for r in rows if not r.is_terminal] if open_only else rows

    def get_sweep_order(self, client_order_id: str) -> SweepOrderRow | None:
        rows = self._q(
            "SELECT * FROM sweep_orders WHERE client_order_id=?", (client_order_id,)
        )
        return _sweep(rows[0]) if rows else None

    # ------------------------------------------------------------------ #
    # monitoring: missed-filing audit + SIP fill audit
    # ------------------------------------------------------------------ #
    def coverage_day(self, day: date) -> tuple[str, dict] | None:
        rows = self._q(
            "SELECT status, summary FROM coverage_days WHERE day=?", (day.isoformat(),)
        )
        if not rows:
            return None
        return str(rows[0]["status"]), json.loads(rows[0]["summary"])

    def set_coverage_day(
        self, day: date, status: str, summary: dict, now: datetime
    ) -> None:
        self._x(
            """INSERT INTO coverage_days VALUES (?,?,?,?)
               ON CONFLICT(day) DO UPDATE SET status=excluded.status,
                   summary=excluded.summary, updated_at=excluded.updated_at""",
            (day.isoformat(), status, json.dumps(summary, sort_keys=True), iso(now)),
        )

    def coverage_days(self, since: date) -> list[tuple[date, str, dict]]:
        rows = self._q(
            "SELECT day, status, summary FROM coverage_days WHERE day>=? ORDER BY day",
            (since.isoformat(),),
        )
        return [
            (date.fromisoformat(r["day"]), str(r["status"]), json.loads(r["summary"]))
            for r in rows
        ]

    def has_fill_audit(self, key: str) -> bool:
        return bool(self._q("SELECT 1 FROM fill_audit WHERE key=?", (key,)))

    def upsert_fill_audit(self, row: dict) -> None:
        cols = [
            "key", "kind", "symbol", "side", "outcome", "ref_at", "fill_at",
            "end_at", "fill_price", "limit_price", "sip_bid_ref", "sip_ask_ref",
            "sip_bid_fill", "sip_ask_fill", "paper_edge_bps", "shortfall_ref_bps",
            "touched", "window_low", "window_high", "source", "detail", "error",
            "audited_at",
        ]  # fmt: skip
        vals = []
        for c in cols:
            v = row.get(c)
            if isinstance(v, datetime):
                v = iso(v)
            elif isinstance(v, bool):
                v = int(v)
            vals.append(v)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols[1:])
        self._x(
            f"INSERT INTO fill_audit ({', '.join(cols)}) VALUES "
            f"({', '.join('?' * len(cols))}) ON CONFLICT(key) DO UPDATE SET {updates}",
            tuple(vals),
        )

    def fill_audits(self, since: datetime) -> list[dict]:
        rows = self._q(
            """SELECT * FROM fill_audit WHERE COALESCE(fill_at, end_at, ref_at)>=?
               ORDER BY COALESCE(fill_at, end_at, ref_at)""",
            (iso(since),),
        )
        return [dict(r) for r in rows]

    def kv_get(self, key: str) -> str | None:
        rows = self._q("SELECT value FROM kv WHERE key=?", (key,))
        return str(rows[0]["value"]) if rows else None

    def kv_set(self, key: str, value: str) -> None:
        self._x(
            "INSERT INTO kv VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


# --------------------------------------------------------------------------- #
# row mappers
# --------------------------------------------------------------------------- #
def _d(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def _event(r: sqlite3.Row) -> EventRow:
    return EventRow(
        accession=r["accession"],
        issuer_cik=r["issuer_cik"],
        ticker=r["ticker"],
        owner_key=r["owner_key"],
        owner_name=r["owner_name"] or "",
        roles=tuple(json.loads(r["roles"])),
        officer_title=r["officer_title"] or "",
        accepted_at=parse_iso(r["accepted_at"]),  # type: ignore[arg-type]
        transaction_date=_d(r["transaction_date"]),
        shares=r["shares"],
        avg_price=r["avg_price"],
        value=r["value"],
        is_10b5_1=bool(r["is_10b5_1"]),
    )


def _order(r: sqlite3.Row) -> OrderRow:
    return OrderRow(
        client_order_id=r["client_order_id"],
        accession=r["accession"],
        broker_order_id=r["broker_order_id"],
        symbol=r["symbol"],
        side=r["side"],
        purpose=r["purpose"],
        qty=float(r["qty"]),
        limit_price=r["limit_price"],
        extended_hours=bool(r["extended_hours"]),
        status=r["status"],
        filled_qty=float(r["filled_qty"] or 0),
        filled_avg_price=r["filled_avg_price"],
        submitted_at=parse_iso(r["submitted_at"]),
        filled_at=parse_iso(r["filled_at"]),
        tp_leg_id=r["tp_leg_id"],
        sl_leg_id=r["sl_leg_id"],
        error=r["error"],
        updated_at=parse_iso(r["updated_at"]),
        created_at=parse_iso(r["created_at"]) or parse_iso(r["updated_at"]),
    )


def _position(r: sqlite3.Row) -> PositionRow:
    return PositionRow(
        entry_client_order_id=r["entry_client_order_id"],
        accession=r["accession"],
        symbol=r["symbol"],
        qty=float(r["qty"]),
        entry_price=float(r["entry_price"]),
        entry_time=parse_iso(r["entry_time"]),  # type: ignore[arg-type]
        planned_exit_date=_d(r["planned_exit_date"]),  # type: ignore[arg-type]
        tp_price=r["tp_price"],
        sl_price=r["sl_price"],
        protect_client_order_id=r["protect_client_order_id"],
        exit_client_order_id=r["exit_client_order_id"],
        status=r["status"],
        exit_reason=r["exit_reason"],
        exit_price=r["exit_price"],
        exit_time=parse_iso(r["exit_time"]),
        realized_pnl=r["realized_pnl"],
    )


def _signal(r: sqlite3.Row) -> SignalRow:
    return SignalRow(
        accession=r["accession"],
        ticker=r["ticker"],
        issuer_cik=r["issuer_cik"],
        decided_at=parse_iso(r["decided_at"]),  # type: ignore[arg-type]
        accepted=bool(r["accepted"]),
        reasons=tuple(json.loads(r["reasons"])),
        session=r["session"],
        not_before=parse_iso(r["not_before"]),
        deadline=parse_iso(r["deadline"]),
        status=r["status"],
        detail=json.loads(r["detail"]) if r["detail"] else {},
        cooldown_anchor_at=parse_iso(r["cooldown_anchor_at"]),
    )


def _sweep(r: sqlite3.Row) -> SweepOrderRow:
    return SweepOrderRow(
        client_order_id=r["client_order_id"],
        day=_d(r["day"]),  # type: ignore[arg-type]
        direction=r["direction"],
        seq=int(r["seq"]),
        symbol=r["symbol"],
        side=r["side"],
        qty=float(r["qty"]),
        limit_price=r["limit_price"],
        status=r["status"],
        filled_qty=float(r["filled_qty"] or 0.0),
        filled_avg_price=r["filled_avg_price"],
        broker_order_id=r["broker_order_id"],
        error=r["error"],
        created_at=parse_iso(r["created_at"]),  # type: ignore[arg-type]
        updated_at=parse_iso(r["updated_at"]),  # type: ignore[arg-type]
    )
