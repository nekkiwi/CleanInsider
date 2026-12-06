"""Layered Alpaca SIP bar store for the 8-K study (read-only market data).

Reads ``data/research_8k/bars/`` first, then the main checkout's ``data/bars/``
(never written by this module). New symbols are fetched into
``data/research_8k/bars/daily_raw|daily_all/{SYM}.parquet``; minute bars for 8-K
event days go to ``data/research_8k/bars/minute/{YYYY-MM-DD}.parquet`` (same window
and schema as ``src.research.bars``: [day 04:00 ET, next trading day 10:30 ET]).

``LayeredPanel`` is ``DailyPanel`` on the layered store with the PREREG §2
liquidity definition: 20-session median of raw close x raw volume strictly before
the acceptance date (>= 15 valid sessions) - the live ``dollar_volume_price: close``.
"""

from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.bars import DAILY_START, ET, AlpacaBars, minute_window
from src.research.edgar8k import data_dir, load_env, main_data_dir
from src.research.market import DailyPanel

# US listed symbols as Alpaca spells them (class shares "BRK.B"); digits -> OTC/foreign
VALID_SYMBOL = re.compile(r"[A-Z]{1,6}(\.[A-Z]{1,2})?")


def own_bar_dir() -> Path:
    return data_dir() / "bars"


def main_bar_dir() -> Path:
    return main_data_dir() / "bars"


_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)
}


def is_reserved_name(sym: str) -> bool:
    """Windows device names (PRN, CON, ...; also "CON.A") cannot be file names."""
    return sym.split(".")[0].upper() in _WIN_RESERVED


def _fname(sym: str) -> str:
    s = sym.replace("/", "_")
    return f"_{s}.parquet" if is_reserved_name(s) else f"{s}.parquet"


def daily_path_layered(sym: str, adjustment: str) -> Path | None:
    for base in (own_bar_dir(), main_bar_dir()):
        if base == main_bar_dir() and is_reserved_name(sym):
            continue  # the main store has no safe file for device names
        fp = base / f"daily_{adjustment}" / _fname(sym)
        if fp.exists():
            return fp
    return None


def load_daily_layered(sym: str, adjustment: str = "raw") -> pd.DataFrame | None:
    fp = daily_path_layered(sym, adjustment)
    return None if fp is None else pd.read_parquet(fp)


def _empty_set(adjustment: str) -> set[str]:
    out: set[str] = set()
    for base in (own_bar_dir(), main_bar_dir()):
        fp = base / f"_empty_daily_{adjustment}.txt"
        if fp.exists():
            out |= set(fp.read_text().split())
    return out


def alpaca_client(per_minute: int = 90) -> AlpacaBars:
    """AlpacaBars with keys from the main checkout's .env (track cap 100/min)."""
    load_env()
    return AlpacaBars(per_minute=per_minute)


def fetch_daily_layered(
    symbols,
    end: str,
    adjustment: str = "raw",
    batch: int = 40,
    workers: int = 2,
    client: AlpacaBars | None = None,
    refetch_empty: bool = False,
) -> int:
    """Fetch symbols missing from both layers into the own layer; returns #todo."""
    client = client or alpaca_client()
    out_dir = own_bar_dir() / f"daily_{adjustment}"
    out_dir.mkdir(parents=True, exist_ok=True)
    empty_fp = own_bar_dir() / f"_empty_daily_{adjustment}.txt"
    empty = set() if refetch_empty else _empty_set(adjustment)
    todo = [
        s
        for s in sorted(set(symbols))
        if s not in empty
        and VALID_SYMBOL.fullmatch(s)
        and daily_path_layered(s, adjustment) is None
    ]
    chunks = [todo[i : i + batch] for i in range(0, len(todo), batch)]
    lock = threading.Lock()

    def work(chunk):
        chunk = list(chunk)
        while True:
            try:
                df = client.get(chunk, DAILY_START, end, "1Day", adjustment)
                break
            except RuntimeError as e:  # HTTP 400 invalid symbol: drop it, retry
                m = re.search(r"invalid symbol: ([^\"}\s]+)", str(e))
                if not m or m.group(1) not in chunk:
                    raise
                chunk.remove(m.group(1))
                with lock, open(empty_fp, "a") as f:
                    f.write(m.group(1) + "\n")
                if not chunk:
                    return 1
        got = set(df["sym"].unique()) if len(df) else set()
        for sym, g in df.groupby("sym") if len(df) else []:
            g = g.copy()
            g["date"] = g["t"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
            g.drop(columns=["sym"]).sort_values("date").to_parquet(
                out_dir / _fname(sym), index=False
            )
        with lock, open(empty_fp, "a") as f:
            for s in set(chunk) - got:
                f.write(s + "\n")
        return len(chunk)

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(work, c) for c in chunks]):
            done += fu.result()
            print(
                f"daily {adjustment}: {done}/{len(todo)} req={client.n_requests}",
                flush=True,
            )
    return len(todo)


class LayeredPanel(DailyPanel):
    """DailyPanel over the layered store; dollar volume = raw close x volume."""

    def __init__(self, end: str | None = None):
        spy = load_daily_layered("SPY", "raw")
        if spy is None:
            raise RuntimeError("SPY daily bars missing")
        cal = pd.DatetimeIndex(spy["date"].sort_values().unique())
        if end is not None:
            cal = cal[cal <= pd.Timestamp(end)]
        self.cal = cal
        self.pos = {d: i for i, d in enumerate(cal)}
        self._cache: dict[str, dict | None] = {}

    def get(self, sym: str, cache: bool = True) -> dict | None:
        if sym in self._cache:
            return self._cache[sym]
        raw = load_daily_layered(sym, "raw")
        adj = load_daily_layered(sym, "all")
        if raw is None or adj is None or raw.empty:
            self._cache[sym] = None
            return None
        n = len(self.cal)
        r = raw.drop_duplicates("date").set_index("date").reindex(self.cal)
        a = adj.drop_duplicates("date").set_index("date").reindex(self.cal)
        out = {}
        for k in ("o", "c", "v"):
            out["r" + k] = r[k].to_numpy(dtype=float) if k in r else np.full(n, np.nan)
        for k in ("o", "h", "l", "c"):
            out["a" + k] = a[k].to_numpy(dtype=float)
        out["factor"] = out["ac"] / out["rc"]
        out["dollar_vol"] = out["rv"] * out["rc"]
        del out["rv"]
        if cache:
            self._cache[sym] = out
        return out

    def has_bar_before(self, sym: str, day) -> bool:
        """True if the symbol has a raw close on the last session before ``day``."""
        d = self.get(sym)
        j = self.td_before(day)
        return d is not None and j >= 0 and bool(np.isfinite(d["rc"][j]))


# ----------------------------------------------------------------------------- minute
def minute_path_8k(day) -> Path:
    return own_bar_dir() / "minute" / f"{pd.Timestamp(day):%Y-%m-%d}.parquet"


def fetch_minute_8k(
    day_symbols: dict,
    next_td: dict,
    batch: int = 60,
    workers: int = 2,
    client: AlpacaBars | None = None,
) -> None:
    """Minute bars for {acceptance day: symbols} -> data/research_8k/bars/minute.

    Same window/schema as ``src.research.bars.fetch_minute``; resumable through a
    ``.syms`` sidecar listing symbols already requested for the day.
    """
    client = client or alpaca_client()
    (own_bar_dir() / "minute").mkdir(parents=True, exist_ok=True)

    def work(day, syms):
        fp = minute_path_8k(day)
        side = Path(str(fp) + ".syms")
        have = set(side.read_text().split()) if side.exists() else set()
        need = sorted(set(syms) - have)
        if not need:
            return 0
        s, e = minute_window(day, next_td[day])
        frames = [
            client.get(need[i : i + batch], s, e, "1Min", "raw")
            for i in range(0, len(need), batch)
        ]
        new = pd.concat([f for f in frames if len(f)] or [frames[0]], ignore_index=True)
        if fp.exists():
            new = pd.concat([pd.read_parquet(fp), new], ignore_index=True)
        tmp = Path(str(fp) + ".tmp")
        new.to_parquet(tmp, index=False)
        os.replace(tmp, fp)
        side.write_text("\n".join(sorted(have | set(need))))
        return 1

    items = sorted(day_symbols.items())
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, d, s) for d, s in items]
        for i, fu in enumerate(as_completed(futs)):
            fu.result()
            if i % 200 == 0:
                print(f"minute: {i}/{len(items)} req={client.n_requests}", flush=True)


def load_minute_8k(day) -> pd.DataFrame | None:
    """Minute bars of ``day``: own layer plus the main store (own wins on dupes)."""
    frames = [
        pd.read_parquet(fp)
        for fp in (
            minute_path_8k(day),
            main_bar_dir() / "minute" / f"{pd.Timestamp(day):%Y-%m-%d}.parquet",
        )
        if fp.exists()
    ]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["t"] = pd.to_datetime(df["t"], utc=True)
    df = df.drop_duplicates(["sym", "t"], keep="first")
    df["t"] = df["t"].dt.tz_convert(ET)
    return df
