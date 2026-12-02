"""
Miyagi 1-3-1 scan: runs the miyagi engine on 12H and 6H candles built from Yahoo
60-minute bars WITH extended hours (04:00-20:00 ET), for the stock universe in
results/latest.json.

    python miyagi_scan.py                  # 12H and 6H
    python miyagi_scan.py --tfs 12H

Output: output/miyagi/miyagi_stocks_<date>.json (workflows copy it to
results/latest_miyagi.json). Stocks only: the setup is defined around the 09:30
ET open, so crypto has no meaning here.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from miyagi import ET, SPX_SYMBOLS, bar_end, scan_symbol
from targets_data import (
    CHUNK_SIZE, HOURLY_PERIOD, TargetsDataError, fetch_chunked,
    parse_hourly_frame,
)
from targets_scan import Entry, load_universe

logger = logging.getLogger("miyagi.scan")

SCHEMA_VERSION = 1
ALL_TFS = ["12H", "6H"]
MIN_COVERAGE = 0.50
MAX_STALE_SECONDS = 3 * 86400       # allow a long weekend


def yahoo_hourly_ext_downloader(symbols: list[str]) -> dict:
    import yfinance as yf

    df = yf.download(
        symbols, period=HOURLY_PERIOD, interval="60m",
        auto_adjust=False, progress=False, threads=True, group_by="column",
        prepost=True,
    )
    return parse_hourly_frame(df, symbols)


def run_miyagi(
    tfs: Optional[list[str]] = None,
    results_dir: Path = Path("results"),
    output_dir: Optional[Path] = None,
    downloader: Optional[Callable] = None,
    now: Optional[datetime] = None,
    universe: Optional[list[Entry]] = None,
    chunk_size: int = CHUNK_SIZE,
    pause: float = 1.0,
    save: bool = True,
) -> dict:
    tfs = [t for t in (tfs or ALL_TFS) if t in ALL_TFS]
    if not tfs:
        raise ValueError(f"no valid timeframes; choose from {ALL_TFS}")
    now = now or datetime.now(timezone.utc)
    t0 = time.time()
    if universe is None:
        universe = load_universe("stocks", results_dir)
    yahoo = [e.yahoo for e in universe]
    logger.info("Miyagi scan: %d symbols, timeframes %s", len(universe), tfs)

    raw = fetch_chunked(yahoo, downloader or yahoo_hourly_ext_downloader,
                        chunk=chunk_size, pause=pause)
    hourly = {}
    for s, bars in raw.items():
        closed = [b for b in bars if bar_end(b.ts) <= now]
        if closed:
            hourly[s] = closed
    if len(hourly) < MIN_COVERAGE * len(universe):
        raise TargetsDataError(
            f"Only {len(hourly)}/{len(universe)} symbols returned hourly bars "
            f"(need >= {MIN_COVERAGE:.0%}); refusing to publish.")
    newest = max(b[-1].ts for b in hourly.values())
    if (now - newest).total_seconds() > MAX_STALE_SECONDS:
        raise TargetsDataError(
            f"Newest hourly bar is {newest:%Y-%m-%d %H:%MZ}; the feed is stale, "
            f"refusing to publish.")

    rows: list[dict] = []
    totals = {tf: {"setups": 0, "filled": 0, "wins": 0, "PT2": 0, "PT1": 0,
                   "FLIP": 0, "NOFILL": 0, "FLAT": 0} for tf in tfs}
    skipped: list[str] = []
    for e in universe:
        bars = hourly.get(e.yahoo)
        if not bars:
            skipped.append(e.symbol)
            continue
        try:
            spx = e.symbol.upper() in SPX_SYMBOLS
            r, st = scan_symbol(bars, now, spx=spx, tfs=tuple(tfs))
        except Exception as ex:                 # one bad symbol never kills the run
            logger.warning("Error scanning %s: %s", e.symbol, ex)
            skipped.append(e.symbol)
            continue
        for row in r:
            row["sym"] = e.symbol
            if e.name:
                row["name"] = e.name
            rows.append(row)
        for tf, s in st.items():
            for k, v in s.items():
                totals[tf][k] += v

    counts = {}
    for tf in tfs:
        sub = [r for r in rows if r["tf"] == tf]
        counts[tf] = {
            "armed": sum(1 for r in sub if r["state"] == "ARMED"),
            "wait": sum(1 for r in sub if r["state"] == "WAITING FILL"),
            "in": sum(1 for r in sub if r["state"] == "IN TRADE"),
            "done": sum(1 for r in sub if r["state"] == "DONE"),
        }
    result = {
        "schema": SCHEMA_VERSION,
        "asset_class": "stocks",
        "timestamp": now.isoformat(timespec="seconds"),
        "as_of_et": now.astimezone(ET).strftime("%Y-%m-%d %H:%M"),
        "newest_bar_et": newest.astimezone(ET).strftime("%Y-%m-%d %H:%M"),
        "timeframes": tfs,
        "universe_size": len(universe),
        "scanned": len(hourly),
        "counts": counts,
        "stats": totals,
        "skipped": sorted(set(skipped)),
        "params": {
            "windows": "12H: 04:00-16:00, 16:00-20:00 ET; 6H: 04:00-10:00, 10:00-16:00, 16:00-20:00 ET",
            "data": "Yahoo Finance 60m bars incl. extended hours (~60 days), closed bars only",
            "replay": "60-minute sub-bars (Pine uses 1-15m): intrabar order inside an hour is unknown",
        },
        "rows": rows,
    }
    logger.info("Miyagi scan done in %.1fs: %d rows %s", time.time() - t0, len(rows), counts)

    if save:
        out = Path(output_dir or "output/miyagi")
        out.mkdir(parents=True, exist_ok=True)
        day = now.astimezone(ET).date().isoformat()
        path = out / f"miyagi_stocks_{day}.json"
        path.write_text(json.dumps(result, separators=(",", ":")))
        logger.info("Saved %s (%.0f KB)", path, path.stat().st_size / 1024)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Miyagi 1-3-1 scanner (12H / 6H)")
    ap.add_argument("--tfs", default=",".join(ALL_TFS))
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--output-dir", default="output/miyagi")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run_miyagi(tfs=[t.strip().upper() for t in args.tfs.split(",") if t.strip()],
                   results_dir=Path(args.results_dir), output_dir=Path(args.output_dir))
    except TargetsDataError as e:
        logger.error("%s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
