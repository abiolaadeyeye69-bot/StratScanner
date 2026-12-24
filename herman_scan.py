"""
Herman scan: runs herman.py (sweep / C2 / C3 / confirmed C2+CISD setups) over
the stock universe on Monthly, Weekly, Daily, 4H and 60m candles.

    python herman_scan.py                    # all timeframes
    python herman_scan.py --timeframes D,W   # subset

Universe: the tickers already in results/latest.json (no Polygon key needed).
Data: Yahoo Finance via the same downloaders and guards as the Strat Targets
scan (3y of daily bars, 60 days of 60m bars), plus 60 days of 15m bars for the
60m candles' CISD level. Closed bars only.

Output: output/herman/herman_<date>.json, which the workflow copies to
results/latest_herman.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import herman as hm
from herman import Bar
from targets_data import (
    CHUNK_SIZE,
    ET,
    HourBar,
    TargetsDataError,
    drop_open_daily,
    drop_open_hourly,
    fetch_chunked,
    parse_hourly_frame,
    yahoo_daily_downloader,
    yahoo_hourly_downloader,
)
from targets_scan import load_universe
from timeframes import DailyBar

logger = logging.getLogger("herman.scan")

SCHEMA_VERSION = 1
MIN_DAILY_COVERAGE = 0.60
MIN_INTRADAY_COVERAGE = 0.50
M15_PERIOD = "60d"


def yahoo_m15_downloader(symbols: list[str]) -> dict[str, list[HourBar]]:
    import yfinance as yf

    df = yf.download(
        symbols, period=M15_PERIOD, interval="15m",
        auto_adjust=False, progress=False, threads=True, group_by="column",
        prepost=False,
    )
    return parse_hourly_frame(df, symbols)     # same shape as the hourly frame


def _daily_bars(bars: list[DailyBar]) -> list[Bar]:
    return [Bar(hm.et_midnight(b.dt), b.open, b.high, b.low, b.close) for b in bars]


def _intraday_bars(bars: list[HourBar]) -> list[Bar]:
    return [Bar(b.ts, b.open, b.high, b.low, b.close) for b in bars]


def _drop_open_m15(bars: list[HourBar], now: datetime) -> list[HourBar]:
    return [b for b in bars if b.ts + timedelta(minutes=15) <= now]


_PRICE_KEYS = ("o", "h", "l", "c", "swept", "cisd", "stop", "target", "entry")


def compact(row: dict) -> dict:
    """Round prices to 6 significant digits and drop empty lists (smaller file)."""
    for k in _PRICE_KEYS:
        if isinstance(row.get(k), float):
            row[k] = float(f"{row[k]:.6g}")
    for k in ("psp", "smt"):
        if k in row and not row[k]:
            del row[k]
    return row


def build_symbol(daily: Optional[list[Bar]], h60: Optional[list[Bar]],
                 m15: Optional[list[Bar]], tfs: list[str], now: datetime
                 ) -> dict[str, tuple[list[hm.Candle], list[Bar]]]:
    """tf -> (candles, lower-timeframe bars) for one symbol."""
    out: dict[str, tuple[list[hm.Candle], list[Bar]]] = {}
    h60 = h60 or []
    m15 = m15 or []
    wk = hm.weekly_bars(daily) if daily else []
    if daily:
        if "D" in tfs:
            out["D"] = (hm.build_daily_candles(daily, h60), h60)
        if "W" in tfs:
            out["W"] = (hm.build_weekly_candles(daily, daily, now), daily)
        if "M" in tfs:
            out["M"] = (hm.build_monthly_candles(daily, wk, now), wk)
    if "4H" in tfs and h60:
        out["4H"] = (hm.build_intraday_candles(h60, "4H", now), h60)
    if "60" in tfs and m15:
        out["60"] = (hm.build_intraday_candles(m15, "60", now), m15)
    return out


def run_herman(
    timeframes: Optional[list[str]] = None,
    results_dir: Path = Path("results"),
    output_dir: Optional[Path] = None,
    daily_downloader: Optional[Callable] = None,
    hourly_downloader: Optional[Callable] = None,
    m15_downloader: Optional[Callable] = None,
    now: Optional[datetime] = None,
    universe=None,
    strict_c3: bool = True,
    chunk_size: int = CHUNK_SIZE,
    pause: float = 1.0,
    save: bool = True,
) -> dict:
    tfs = [t for t in (timeframes or hm.TFS) if t in hm.TFS]
    if not tfs:
        raise ValueError(f"no valid timeframes in {timeframes!r}; choose from {hm.TFS}")
    now = now or datetime.now(timezone.utc)
    t0 = time.time()
    if universe is None:
        universe = load_universe("stocks", results_dir)
    syms = [e.yahoo for e in universe]
    name_of = {e.yahoo: e.symbol for e in universe}
    logger.info("Herman scan: %d symbols, timeframes %s", len(syms), tfs)

    need_daily = bool({"D", "W", "M"} & set(tfs))
    need_h60 = bool({"D", "4H"} & set(tfs))
    need_m15 = "60" in tfs

    daily: dict[str, list[Bar]] = {}
    h60: dict[str, list[Bar]] = {}
    m15: dict[str, list[Bar]] = {}
    as_of: Optional[date] = None

    if need_daily:
        logger.info("Fetching daily bars...")
        raw = fetch_chunked(syms, daily_downloader or yahoo_daily_downloader,
                            chunk=chunk_size, pause=pause)
        cleaned = {s: drop_open_daily(b, now, False) for s, b in raw.items()}
        cleaned = {s: b for s, b in cleaned.items() if b}
        if len(cleaned) < MIN_DAILY_COVERAGE * len(syms):
            raise TargetsDataError(
                f"Only {len(cleaned)}/{len(syms)} symbols returned daily bars "
                f"(need >= {MIN_DAILY_COVERAGE:.0%}); feed outage, refusing to publish.")
        as_of = max(b[-1].dt for b in cleaned.values())
        if (now.astimezone(ET).date() - as_of).days > 5:
            raise TargetsDataError(f"Newest daily bar is {as_of}; feed is stale, refusing to publish.")
        daily = {s: _daily_bars(b) for s, b in cleaned.items()}
    if need_h60:
        logger.info("Fetching 60m bars...")
        raw = fetch_chunked(syms, hourly_downloader or yahoo_hourly_downloader,
                            chunk=chunk_size, pause=pause)
        cleaned = {s: drop_open_hourly(b, now, False) for s, b in raw.items()}
        cleaned = {s: _intraday_bars(b) for s, b in cleaned.items() if b}
        if len(cleaned) < MIN_INTRADAY_COVERAGE * len(syms):
            raise TargetsDataError(
                f"Only {len(cleaned)}/{len(syms)} symbols returned 60m bars; refusing to publish.")
        h60 = cleaned
    if need_m15:
        logger.info("Fetching 15m bars...")
        raw = fetch_chunked(syms, m15_downloader or yahoo_m15_downloader,
                            chunk=chunk_size, pause=pause)
        cleaned = {s: _drop_open_m15(b, now) for s, b in raw.items()}
        cleaned = {s: _intraday_bars(b) for s, b in cleaned.items() if b}
        if len(cleaned) < MIN_INTRADAY_COVERAGE * len(syms):
            raise TargetsDataError(
                f"Only {len(cleaned)}/{len(syms)} symbols returned 15m bars; refusing to publish.")
        m15 = cleaned

    # ---- candles + index context -----------------------------------------
    built = {s: build_symbol(daily.get(s), h60.get(s), m15.get(s), tfs, now) for s in syms}
    indices: dict[str, dict[str, dict[datetime, hm.Candle]]] = {tf: {} for tf in tfs}
    for ix in hm.INDEX_SYMBOLS:
        for tf, (candles, _lower) in built.get(ix, {}).items():
            indices[tf][ix] = {c.t: c for c in candles if c.done}

    rows: list[dict] = []
    skipped: list[str] = []
    for s in syms:
        try:
            for tf, (candles, lower) in built[s].items():
                for r in hm.scan_symbol(candles, lower, tf, strict_c3,
                                        indices.get(tf), self_sym=name_of[s]):
                    r["sym"] = name_of[s]
                    r["tf"] = tf
                    rows.append(compact(r))
            if not built[s]:
                skipped.append(name_of[s])
        except Exception as ex:                    # one bad symbol never kills the run
            logger.warning("Error scanning %s: %s", s, ex)
            skipped.append(name_of[s])

    rows.sort(key=lambda r: (hm.TFS.index(r["tf"]), r["age"], r["sym"]))
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        key = counts.setdefault(r["tf"], {})
        key[r["pat"]] = key.get(r["pat"], 0) + 1
    result = {
        "schema": SCHEMA_VERSION,
        "scan_date": (as_of or now.astimezone(ET).date()).isoformat(),
        "timestamp": now.isoformat(timespec="seconds"),
        "timeframes": tfs,
        "universe_size": len(universe),
        "counts": counts,
        "skipped": sorted(set(skipped)),
        "params": {
            "strict_c3": strict_c3,
            "max_age": {t: hm.MAX_AGE[t] for t in tfs},
            "lower_tf": {t: hm.LOWER_OF[t] for t in tfs},
            "indices": list(hm.INDEX_SYMBOLS),
            "data": "Yahoo Finance, regular session, closed bars only",
        },
        "rows": rows,
    }
    logger.info("Herman scan done in %.1fs: %s, skipped %d",
                time.time() - t0, counts, len(set(skipped)))
    if save:
        out = Path(output_dir or "output/herman")
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"herman_{result['scan_date']}.json"
        path.write_text(json.dumps(result, separators=(",", ":")))
        logger.info("Saved %s (%.0f KB)", path, path.stat().st_size / 1024)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Herman setups scanner")
    ap.add_argument("--timeframes", default=",".join(hm.TFS),
                    help="comma-separated subset of M,W,D,4H,60")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--output-dir", default="output/herman")
    ap.add_argument("--loose-c3", action="store_true",
                    help="C3 closes beyond the C2 midpoint instead of its far side")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run_herman(
            timeframes=[t.strip() for t in args.timeframes.split(",") if t.strip()],
            results_dir=Path(args.results_dir),
            output_dir=Path(args.output_dir),
            strict_c3=not args.loose_c3,
        )
    except TargetsDataError as e:
        logger.error("%s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
