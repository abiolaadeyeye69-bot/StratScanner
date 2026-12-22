#!/usr/bin/env python3
"""
Intraday Index Simultaneous Break Scanner
==========================================

Monitors SPY, QQQ, DIA, IWM on 30-minute bars and detects STRAT patterns:
  * Inside bars (1s)
  * Failed 2s
  * 1-3s (inside bar → outside bar)
  * 2-2 Reversals
  * 1-Failed 2 (inside bar → failed 2)
  * 3-Failed 2 (outside bar → failed 2)

When 2+ indexes form the same pattern in the same direction on the same
30-minute bar, that's an Intraday Index Simultaneous Break — the highest-
conviction intraday signal in The Strat framework.

Every alert shows ALL four indexes (SPY, QQQ, DIA, IWM) so you always
have the full market picture before entering a trade.

Extra simultaneous-break groups (GROUPS below) are scanned in the same run and
appended to the same Telegram alert:
  * TECH            XLK · SMH · QQQ
  * DOW & SECTORS   DIA · XLV · XLY · XLF
Only simultaneous breaks are reported for these groups (no single-name noise).

Usage:
    python intraday_scanner.py                # scan & alert
    python intraday_scanner.py --dry-run      # print without sending
    python intraday_scanner.py --force        # run outside market hours

Requires:
    TELEGRAM_BOT_TOKEN  env var (or --dry-run)
    TELEGRAM_CHAT_ID    env var (auto-discovered if missing)
    yfinance            pip package

The sent log (results/intraday_sent.json) prevents the same bar's patterns
from being alerted twice.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from strat_engine import BarClassification, Failed2Result, classify_bar, detect_failed_2

logger = logging.getLogger("intraday")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INDEXES = ["SPY", "QQQ", "DIA", "IWM"]

# Extra simultaneous-break groups, sent in the same alert as the index group.
# 'slug' namespaces the dedup keys, because QQQ and DIA sit in two groups and a
# hit sent for one group must not suppress it in the other. 'min' = how many
# members must show the same pattern/direction on the same bar.
GROUPS = [
    {"slug": "tech", "name": "TECH", "symbols": ["XLK", "SMH", "QQQ"], "min": 2},
    {"slug": "dow",  "name": "DOW & SECTORS", "symbols": ["DIA", "XLV", "XLY", "XLF"], "min": 2},
]
ALL_SYMBOLS = list(dict.fromkeys(INDEXES + [s for g in GROUPS for s in g["symbols"]]))
ET = ZoneInfo("America/New_York")
TV = "https://www.tradingview.com/chart/?symbol="
API = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LEN = 3800          # Telegram hard limit is 4096; leave margin

PATTERN_LABELS = {
    "inside_bar":  "Inside Bar (1)",
    "failed_2":    "Failed 2",
    "1_3":         "1-3 (Inside→Outside)",
    "22_rev":      "2-2 Reversal",
    "1_failed_2":  "1-Failed 2",
    "3_failed_2":  "3-Failed 2",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Bar60:
    """One 30-minute OHLC bar with timestamp."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class PatternHit:
    """A detected STRAT pattern on one index."""
    symbol: str
    bar_time: datetime       # bar's timestamp
    pattern: str             # key into PATTERN_LABELS
    direction: str           # "bullish", "bearish", "neutral"
    bar_type: str            # CC display type: "1u", "2u", "F2d", "3u", …
    combo: str               # STRAT combo notation with F2 prefix, e.g. "2u-F2d-1d"
    close: float
    detail: str = ""


@dataclass
class BarInfo:
    """Current bar state for one index — used in the market overview."""
    symbol: str
    bar_time: datetime
    combo: str               # 3-bar STRAT combo with F2 notation, e.g. "2d-F2d-1u"
    cc_display: str          # CC bar type with F2 prefix if applicable
    close: float
    direction: str           # "bullish" or "bearish" (based on CC open vs close)
    patterns: list[str] = field(default_factory=list)  # short pattern tags


# ---------------------------------------------------------------------------
# Data fetching — yfinance 30-minute bars
# ---------------------------------------------------------------------------
def fetch_bars(symbols: list[str], days: int = 5) -> dict[str, list[Bar60]]:
    """Fetch 30-minute bars for *symbols* over the last *days* trading days.

    Returns a dict mapping each symbol to a chronologically sorted list of
    Bar60 objects.
    """
    import yfinance as yf

    logger.info("Fetching %dd of 30-min bars for %s", days, ", ".join(symbols))
    df = yf.download(
        symbols,
        period=f"{days}d",
        interval="30m",
        auto_adjust=False,
        progress=False,
        threads=False,   # threaded downloads race on yfinance's SQLite tz cache ('database is locked')
    )

    if df is None or df.empty:
        logger.error("yfinance returned no intraday data")
        return {}

    multi = len(symbols) > 1
    result: dict[str, list[Bar60]] = {}

    for sym in symbols:
        bars: list[Bar60] = []
        for ts in df.index:
            try:
                if multi:
                    o = float(df.loc[ts, ("Open", sym)])
                    h = float(df.loc[ts, ("High", sym)])
                    lo = float(df.loc[ts, ("Low", sym)])
                    c = float(df.loc[ts, ("Close", sym)])
                    v = float(df.loc[ts, ("Volume", sym)])
                else:
                    o = float(df.loc[ts, "Open"])
                    h = float(df.loc[ts, "High"])
                    lo = float(df.loc[ts, "Low"])
                    c = float(df.loc[ts, "Close"])
                    v = float(df.loc[ts, "Volume"])

                if any(math.isnan(x) for x in (o, h, lo, c)):
                    continue

                # Normalise timestamp to US/Eastern aware datetime
                raw_ts = ts.to_pydatetime()
                if raw_ts.tzinfo is None:
                    raw_ts = raw_ts.replace(tzinfo=timezone.utc)
                et_ts = raw_ts.astimezone(ET)

                bars.append(Bar60(
                    timestamp=et_ts,
                    open=o, high=h, low=lo, close=c,
                    volume=v if not math.isnan(v) else 0.0,
                ))
            except (KeyError, ValueError, TypeError):
                continue

        bars.sort(key=lambda b: b.timestamp)
        result[sym] = bars
        logger.info("  %s: %d bars (latest %s)",
                     sym, len(bars),
                     bars[-1].timestamp.strftime("%Y-%m-%d %H:%M %Z") if bars else "–")
    return result


FETCH_RETRIES = 3
FETCH_RETRY_SLEEP = 2.0


def fetch_bars_with_retry(symbols: list[str], days: int = 5) -> dict[str, list[Bar60]]:
    """fetch_bars, then re-fetch any symbol that came back empty.

    yfinance intermittently fails one ticker with 'database is locked'; in the
    run log this dropped one index in about 1 of 5 runs, silently, so simultaneous
    breaks (which need all four) were computed on three.
    """
    import time
    data = fetch_bars(symbols, days=days) or {}
    for attempt in range(1, FETCH_RETRIES + 1):
        missing = [s for s in symbols if not data.get(s)]
        if not missing:
            break
        logger.warning("No bars for %s, retry %d/%d", ", ".join(missing), attempt, FETCH_RETRIES)
        time.sleep(FETCH_RETRY_SLEEP)
        for sym in missing:
            got = fetch_bars([sym], days=days) or {}
            if got.get(sym):
                data[sym] = got[sym]
    return data


BAR_MINUTES = 30
MIN_BAR_AGE_MIN = 20   # a forming bar is only trusted once it is this far in


def drop_forming_bars(bars: list, now: Optional[datetime] = None) -> list:
    """Drop bars that are too young to classify.

    Yahoo returns the in-progress bar as the last row; its timestamp is the bar
    START. The schedule fires at :25/:55 on purpose, to alert a few minutes before
    the bar closes, so a bar 20+ minutes old is kept (provisional, flagged in the
    alert). A bar younger than that is dropped, so a delayed run falls back to
    the last COMPLETE bar instead of classifying a bar seconds old, which is
    trivially an inside bar (2026-11-13 10:31 ET: four false inside bars).
    """
    now = now or datetime.now(ET)
    cutoff = timedelta(minutes=MIN_BAR_AGE_MIN)
    return [b for b in bars if b.timestamp + cutoff <= now]


# ---------------------------------------------------------------------------
# Pattern detection per symbol
# ---------------------------------------------------------------------------
def _detect_patterns(bars: list[Bar60], symbol: str) -> tuple[list[PatternHit], Optional[BarInfo]]:
    """Detect the six STRAT patterns on the latest COMPLETE 30-min bar.

    Returns (hits, bar_info) where bar_info is the current bar state for
    the market overview.  Requires at least 4 consecutive bars: CC, C1, C2, C3.
    """
    if len(bars) < 4:
        return [], None

    cc, c1, c2, c3 = bars[-1], bars[-2], bars[-3], bars[-4]

    # --- Classify bars ---------------------------------------------------
    cc_cls: BarClassification = classify_bar(
        c1.high, c1.low, cc.high, cc.low, cc.open, cc.close)
    c1_cls: BarClassification = classify_bar(
        c2.high, c2.low, c1.high, c1.low, c1.open, c1.close)
    c2_cls: BarClassification = classify_bar(
        c3.high, c3.low, c2.high, c2.low, c2.open, c2.close)

    cc_type = cc_cls.bar_type       # raw type: "2u", "1d", "3u", etc.
    c1_type = c1_cls.bar_type
    c2_type = c2_cls.bar_type

    # --- Failed 2 detection on each bar relative to its predecessor ------
    f2_cc: Failed2Result = detect_failed_2(
        c1.high, c1.low, cc.open, cc.close, cc.high, cc.low, method="Reclaim")
    f2_c1: Failed2Result = detect_failed_2(
        c2.high, c2.low, c1.open, c1.close, c1.high, c1.low, method="Reclaim")
    f2_c2: Failed2Result = detect_failed_2(
        c3.high, c3.low, c2.open, c2.close, c2.high, c2.low, method="Reclaim")

    # --- Build display types with F2 prefix where applicable -------------
    cc_display = cc_type
    if f2_cc.is_f2u:
        cc_display = "F2u"
    elif f2_cc.is_f2d:
        cc_display = "F2d"

    c1_display = c1_type
    if f2_c1.is_f2u:
        c1_display = "F2u"
    elif f2_c1.is_f2d:
        c1_display = "F2d"

    c2_display = c2_type
    if f2_c2.is_f2u:
        c2_display = "F2u"
    elif f2_c2.is_f2d:
        c2_display = "F2d"

    combo = f"{c2_display}-{c1_display}-{cc_display}"

    # --- Bar overview info -----------------------------------------------
    bar_direction = "bullish" if cc.close >= cc.open else "bearish"

    hits: list[PatternHit] = []
    detected_labels: list[str] = []
    bt = cc.timestamp

    # 1. Inside Bar — CC is a 1 (inside C1's range)
    if cc_cls.is_inside:
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="inside_bar",
            direction="neutral", bar_type=cc_display, combo=combo,
            close=cc.close,
            detail="Coiling — watch for break of range"))
        detected_labels.append("Inside")

    # 2. Failed 2 — CC broke one side of C1 but closed back inside
    #    is_f2u = broke UP and failed → bearish reversal
    #    is_f2d = broke DOWN and failed → bullish reversal
    has_f2 = f2_cc.is_f2u or f2_cc.is_f2d
    if has_f2:
        f2_dir = "bearish" if f2_cc.is_f2u else "bullish"
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="failed_2",
            direction=f2_dir, bar_type=cc_display, combo=combo,
            close=cc.close,
            detail=f"Broke {'high' if f2_cc.is_f2u else 'low'} but reclaimed"))
        detected_labels.append(cc_display)  # "F2u" or "F2d"

    # 3. 1-3 — C1 was inside (1), CC is outside (3)
    if c1_cls.is_inside and cc_cls.is_3:
        d = "bullish" if cc_type == "3u" else "bearish"
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="1_3",
            direction=d, bar_type=cc_display, combo=combo,
            close=cc.close,
            detail="Inside → Outside expansion"))
        detected_labels.append("1-3")

    # 4. 2-2 Reversal — C1 was a 2 in one direction, CC is a 2 the other way
    c1_is_2u = c1_type == "2u"
    c1_is_2d = c1_type == "2d"
    cc_is_2u = cc_type == "2u"
    cc_is_2d = cc_type == "2d"
    if (c1_is_2u and cc_is_2d) or (c1_is_2d and cc_is_2u):
        d = "bullish" if cc_is_2u else "bearish"
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="22_rev",
            direction=d, bar_type=cc_display, combo=combo,
            close=cc.close,
            detail=f"{c1_display}→{cc_display} reversal"))
        detected_labels.append("2-2 Rev")

    # 5. 1-Failed 2 — C1 was inside, CC is a failed 2
    if c1_cls.is_inside and has_f2:
        f2_dir = "bearish" if f2_cc.is_f2u else "bullish"
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="1_failed_2",
            direction=f2_dir, bar_type=cc_display, combo=combo,
            close=cc.close,
            detail="Inside → Failed 2 (high conviction)"))
        detected_labels.append("1-F2")

    # 6. 3-Failed 2 — C1 was outside (3), CC is a failed 2
    if c1_cls.is_3 and has_f2:
        f2_dir = "bearish" if f2_cc.is_f2u else "bullish"
        hits.append(PatternHit(
            symbol=symbol, bar_time=bt, pattern="3_failed_2",
            direction=f2_dir, bar_type=cc_display, combo=combo,
            close=cc.close,
            detail="Outside → Failed 2 (exhaustion reversal)"))
        detected_labels.append("3-F2")

    bar_info = BarInfo(
        symbol=symbol,
        bar_time=cc.timestamp,
        combo=combo,
        cc_display=cc_display,
        close=cc.close,
        direction=bar_direction,
        patterns=detected_labels,
    )

    return hits, bar_info


# ---------------------------------------------------------------------------
# Simultaneous break detection
# ---------------------------------------------------------------------------
def _group_sims(all_hits: dict[str, list[PatternHit]], symbols: list[str],
                min_n: int = 2) -> list[dict]:
    """Find simultaneous breaks inside one group of symbols.

    Hits only count together when they are the same pattern, the same direction
    AND on the same bar. (Grouping used to ignore the bar time, so a symbol whose
    feed lagged one bar could be paired with a fresher bar from another.)
    """
    groups: dict[tuple, list[PatternHit]] = defaultdict(list)
    for sym in symbols:
        for h in all_hits.get(sym, []):
            groups[(h.bar_time, h.pattern, h.direction)].append(h)
    sims = [{"pattern": pat, "direction": d, "count": len(hits),
             "total": len(symbols), "hits": hits}
            for (_bt, pat, d), hits in groups.items() if len(hits) >= min_n]
    sims.sort(key=lambda s: (-s["count"], s["pattern"], s["direction"]))
    return sims


def scan_all(bar_data: dict[str, list[Bar60]]) -> dict:
    """Run pattern detection on every symbol and find simultaneous breaks.

    Returns a result dict with 'simultaneous', 'individual', 'overview' (the
    four-index group, as before), 'groups' (the extra GROUPS) and metadata.
    """
    all_hits: dict[str, list[PatternHit]] = {}
    infos: dict[str, BarInfo] = {}

    for sym in ALL_SYMBOLS:
        bars = bar_data.get(sym, [])
        hits, bar_info = _detect_patterns(bars, sym) if bars else ([], None)
        all_hits[sym] = hits
        if bar_info:
            infos[sym] = bar_info

    # --- The four-index group (unchanged behaviour) ---------------------
    overview = [infos[s] for s in INDEXES if s in infos]
    simultaneous = _group_sims(all_hits, INDEXES, 2)

    # Individual hits = index hits NOT part of a simultaneous group
    sim_keys: set[tuple[str, str]] = set()
    for s in simultaneous:
        for h in s["hits"]:
            sim_keys.add((h.symbol, h.pattern))

    individual = [
        h for sym in INDEXES for h in all_hits[sym]
        if (h.symbol, h.pattern) not in sim_keys
    ]

    # --- Extra groups: simultaneous breaks only -------------------------
    groups = []
    for g in GROUPS:
        groups.append({
            "slug": g["slug"], "name": g["name"], "symbols": g["symbols"],
            "overview": [infos[s] for s in g["symbols"] if s in infos],
            "missing": [s for s in g["symbols"] if not bar_data.get(s)],
            "simultaneous": _group_sims(all_hits, g["symbols"], g["min"]),
        })

    scan_time = datetime.now(ET)

    # Latest bar time across all symbols (for dedup key)
    latest_bar = None
    for bars in bar_data.values():
        if bars and (latest_bar is None or bars[-1].timestamp > latest_bar):
            latest_bar = bars[-1].timestamp

    return {
        "simultaneous": simultaneous,
        "individual": individual,
        "groups": groups,
        "all_hits": all_hits,
        "overview": overview,
        "scan_time": scan_time,
        "latest_bar": latest_bar,
    }


# ---------------------------------------------------------------------------
# Telegram message formatting
# ---------------------------------------------------------------------------
def _dir_emoji(d: str) -> str:
    if d == "bullish":
        return "\U0001f7e2 ▲"
    if d == "bearish":
        return "\U0001f534 ▼"
    return "⚪ ◆"


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4f}"


def format_alert(result: dict) -> list[str]:
    """Build one or more HTML messages for Telegram (split under MAX_LEN).

    Every alert starts with the INDEX STATUS showing all four indexes,
    followed by simultaneous breaks and individual patterns.
    """
    sim = result["simultaneous"]
    ind = result["individual"]
    overview = result.get("overview", [])
    groups = [g for g in result.get("groups", []) if g["simultaneous"]]

    if not sim and not ind and not groups:
        return []

    ts = result["scan_time"].strftime("%Y-%m-%d %H:%M ET")
    bar_ts = ""
    if result.get("latest_bar"):
        bar_ts = result["latest_bar"].strftime(" · bar %H:%M")

    head = (f"<b>\U0001f514 Intraday Index STRAT Scan</b>\n"
            f"<i>{html.escape(ts)}{html.escape(bar_ts)} · 30-min bars</i>")
    if result.get("missing"):
        head += (f"\n⚠️ <i>No data for {html.escape(', '.join(result['missing']))} "
                 f"(feed error). Simultaneous breaks use {len(INDEXES) - len(result['missing'])} of {len(INDEXES)} indexes.</i>")
    lb = result.get("latest_bar")
    if lb is not None and lb + timedelta(minutes=BAR_MINUTES) > result["scan_time"]:
        close_at = (lb + timedelta(minutes=BAR_MINUTES)).strftime("%H:%M")
        head += f"\n⏳ <i>Bar still forming, closes {close_at}. Provisional until then.</i>"
    blocks: list[str] = [head]

    # --- Market overview — ALWAYS show ALL indexes -----------------------
    if overview:
        blocks.append("\n\n<b>\U0001f4ca INDEX STATUS</b>")
        for bi in overview:
            arrow = _dir_emoji(bi.direction)
            link = TV + urllib.parse.quote(bi.symbol)
            pat_tag = ""
            if bi.patterns:
                pat_tag = f"  ← <i>{', '.join(bi.patterns)}</i>"
            blocks.append(
                f'\n  <a href="{link}"><b>{html.escape(bi.symbol)}</b></a>'
                f'  <code>{html.escape(bi.combo)}</code>'
                f'  @ {_fmt(bi.close)}  {arrow}{pat_tag}')

    # --- Simultaneous breaks (the headline) ------------------------------
    if sim:
        blocks.append("\n\n<b>⚡ SIMULTANEOUS BREAKS</b>")
        for s in sim:
            label = PATTERN_LABELS.get(s["pattern"], s["pattern"])
            arrow = _dir_emoji(s["direction"])
            n, total = s["count"], s["total"]
            dir_cap = s["direction"].upper()
            blocks.append(
                f"\n\n{arrow} <b>{html.escape(label)}</b> · {dir_cap} "
                f"({n}/{total} indexes)")
            for h in s["hits"]:
                link = TV + urllib.parse.quote(h.symbol)
                blocks.append(
                    f'  <a href="{link}">{html.escape(h.symbol)}</a> '
                    f'<code>{html.escape(h.combo)}</code> @ {_fmt(h.close)}')

    # --- Individual patterns (not part of a sim break) -------------------
    if ind:
        blocks.append("\n\n<b>\U0001f50d PATTERNS DETECTED</b>")
        for h in ind:
            arrow = _dir_emoji(h.direction)
            label = PATTERN_LABELS.get(h.pattern, h.pattern)
            link = TV + urllib.parse.quote(h.symbol)
            blocks.append(
                f'\n{arrow} <a href="{link}"><b>{html.escape(h.symbol)}</b></a>'
                f' · {html.escape(label)}\n'
                f'  <code>{html.escape(h.combo)}</code> @ {_fmt(h.close)}'
                f'{" — " + html.escape(h.detail) if h.detail else ""}')

    # --- Extra groups (TECH, DOW & SECTORS): breaks only ------------------
    for g in groups:
        blocks.append(f"\n\n<b>⚡ {html.escape(g['name'])} SIMULTANEOUS BREAKS</b>"
                      f"  <i>({html.escape(' · '.join(g['symbols']))})</i>")
        if g.get("missing"):
            blocks.append(f"\n⚠️ <i>No data for {html.escape(', '.join(g['missing']))} "
                          f"(feed error).</i>")
        for bi in g["overview"]:
            link = TV + urllib.parse.quote(bi.symbol)
            pat_tag = f"  ← <i>{', '.join(bi.patterns)}</i>" if bi.patterns else ""
            blocks.append(
                f'\n  <a href="{link}"><b>{html.escape(bi.symbol)}</b></a>'
                f'  <code>{html.escape(bi.combo)}</code>'
                f'  @ {_fmt(bi.close)}  {_dir_emoji(bi.direction)}{pat_tag}')
        for s_ in g["simultaneous"]:
            label = PATTERN_LABELS.get(s_["pattern"], s_["pattern"])
            blocks.append(
                f"\n\n{_dir_emoji(s_['direction'])} <b>{html.escape(label)}</b> · "
                f"{s_['direction'].upper()} ({s_['count']}/{s_['total']})")
            for h in s_["hits"]:
                link = TV + urllib.parse.quote(h.symbol)
                blocks.append(
                    f'\n  <a href="{link}">{html.escape(h.symbol)}</a> '
                    f'<code>{html.escape(h.combo)}</code> @ {_fmt(h.close)}')

    # --- Footer: groups with no new break, so silence is never ambiguous ---
    quiet = [g for g in result.get("groups", []) if not g["simultaneous"]]
    if quiet:
        blocks.append("\n")
        for g in quiet:
            bars = " · ".join(f"{html.escape(bi.symbol)} {html.escape(bi.cc_display)}"
                              for bi in g["overview"])
            warn = (f" ⚠️ no data: {html.escape(', '.join(g['missing']))}"
                    if g.get("missing") else "")
            blocks.append(f"\n<i>{html.escape(g['name'])}: no new simultaneous break</i>"
                          f"  <code>{bars}</code>{warn}")

    # Merge blocks and split into messages under Telegram's limit
    text = "".join(blocks)
    msgs: list[str] = []
    while text:
        if len(text) <= MAX_LEN:
            msgs.append(text)
            break
        cut = text.rfind("\n\n", 0, MAX_LEN)
        if cut < 100:
            cut = MAX_LEN
        msgs.append(text[:cut])
        text = text[cut:]
    return msgs


# ---------------------------------------------------------------------------
# Deduplication via sent log
# ---------------------------------------------------------------------------
def _sent_key(h: PatternHit) -> str:
    """Unique key for a pattern hit: bar time + pattern + symbol."""
    bar_iso = h.bar_time.strftime("%Y-%m-%dT%H:%M")
    return f"{bar_iso}|{h.pattern}|{h.direction}|{h.symbol}"


def _group_sent_key(slug: str, h: PatternHit) -> str:
    """Dedup key for an extra-group hit; namespaced so QQQ/DIA can sit in two groups."""
    return f"{slug}|{_sent_key(h)}"


def _filter_new(result: dict, sent: dict) -> dict:
    """Remove already-sent hits from the result; return a new result dict.

    The 'overview' key is preserved so the INDEX STATUS section always
    shows all four indexes.
    """
    def _is_new(h: PatternHit) -> bool:
        return _sent_key(h) not in sent

    new_sim = []
    for s in result["simultaneous"]:
        new_hits = [h for h in s["hits"] if _is_new(h)]
        if len(new_hits) >= 2:
            new_sim.append({**s, "hits": new_hits, "count": len(new_hits)})

    # Rebuild the sim_keys to properly assign individual
    sim_keys: set[tuple[str, str]] = set()
    for s in new_sim:
        for h in s["hits"]:
            sim_keys.add((h.symbol, h.pattern))

    new_ind = [h for h in result["individual"] if _is_new(h)]
    # Also check hits that were sim but now have < 2 new members
    demoted: list[PatternHit] = []
    for s in result["simultaneous"]:
        new_hits = [h for h in s["hits"] if _is_new(h)]
        if 0 < len(new_hits) < 2:
            for h in new_hits:
                if (h.symbol, h.pattern) not in sim_keys:
                    demoted.append(h)

    # Extra groups: a group break is (re)sent when it has at least one hit not
    # yet sent AND 2+ members in total; the full set is shown, so a third member
    # joining later on the same bar updates the picture instead of vanishing.
    new_groups = []
    for g in result.get("groups", []):
        keep = []
        for s in g["simultaneous"]:
            if any(_group_sent_key(g["slug"], h) not in sent for h in s["hits"]):
                keep.append(s)
        new_groups.append({**g, "simultaneous": keep})

    return {
        **result,
        "simultaneous": new_sim,
        "individual": new_ind + demoted,
        "groups": new_groups,
    }


def _record_sent(result: dict, sent: dict) -> None:
    """Add all hits in the result to the sent log (mutates *sent*)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for s in result["simultaneous"]:
        for h in s["hits"]:
            sent[_sent_key(h)] = {"at": now, "sim": True}
    for h in result["individual"]:
        sent[_sent_key(h)] = {"at": now, "sim": False}
    for g in result.get("groups", []):
        for s in g["simultaneous"]:
            for h in s["hits"]:
                sent[_group_sent_key(g["slug"], h)] = {"at": now, "sim": True}


# ---------------------------------------------------------------------------
# Telegram send
# ---------------------------------------------------------------------------
def send_telegram(token: str, chat_id: str, text: str,
                  timeout: int = 20) -> None:
    data = urllib.parse.urlencode({
        "chat_id": chat_id, "text": text, "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode()
    req = urllib.request.Request(API.format(token=token), data=data)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    if not body.get("ok"):
        raise RuntimeError(f"Telegram refused: {body}")


# ---------------------------------------------------------------------------
# Market hours check
# ---------------------------------------------------------------------------
def is_market_hours() -> bool:
    """Rough check: 9:30–16:00 ET, weekdays only."""
    now = datetime.now(ET)
    if now.weekday() >= 5:
        return False
    t = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= t <= 16 * 60


# ---------------------------------------------------------------------------
# Main run()
# ---------------------------------------------------------------------------
def run(results_dir: Path, *, dry_run: bool = False,
        token: Optional[str] = None, chat_id: Optional[str] = None,
        force: bool = False) -> dict:
    """Fetch bars, detect patterns, send alerts. Returns a summary dict."""

    if not force and not is_market_hours():
        logger.info("Market closed — skipping scan (use --force to override).")
        return {"status": "market_closed", "sent": 0}

    # --- Fetch data -------------------------------------------------------
    bar_data = fetch_bars_with_retry(ALL_SYMBOLS, days=5)
    bar_data = {sym: drop_forming_bars(b) for sym, b in bar_data.items()}
    if not bar_data or all(len(b) == 0 for b in bar_data.values()):
        logger.error("No bar data fetched.")
        return {"status": "no_data", "sent": 0}

    # --- Detect patterns --------------------------------------------------
    result = scan_all(bar_data)
    result["missing"] = [s for s in INDEXES if not bar_data.get(s)]
    total = sum(len(h) for h in result["all_hits"].values())

    # --- Dedup against sent log -------------------------------------------
    sent_path = results_dir / "intraday_sent.json"
    sent: dict = {}
    if sent_path.exists():
        try:
            sent = json.loads(sent_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass

    filtered = _filter_new(result, sent)
    new_group_sims = sum(len(g["simultaneous"]) for g in filtered["groups"])
    new_sim = len(filtered["simultaneous"]) + new_group_sims
    new_ind = len(filtered["individual"])
    new_total = (sum(len(s["hits"]) for s in filtered["simultaneous"]) + new_ind
                 + sum(len(s["hits"]) for g in filtered["groups"] for s in g["simultaneous"]))

    summary = {
        "status": "ok",
        "scan_time": result["scan_time"].isoformat(),
        "total_patterns": total,
        "new_sim_groups": new_sim,
        "new_individual": new_ind,
        "new_total": new_total,
        "sent": 0,
        "state_changed": False,
    }

    if not new_total:
        logger.info("No new patterns (%d total detected, all already sent).",
                     total)
        return summary

    msgs = format_alert(filtered)
    if not msgs:
        return summary

    # --- Dry run ----------------------------------------------------------
    if dry_run:
        for m in msgs:
            print(m, "\n" + "-" * 60)
        return summary

    # --- Resolve Telegram credentials -------------------------------------
    if token and not chat_id:
        from telegram_alerts import discover_chat_id
        chat_id = discover_chat_id(token)
        if chat_id:
            logger.info("Auto-discovered chat id.")
        else:
            logger.warning("No chat id: message your bot once, then re-run.")
            return summary

    if not token or not chat_id:
        logger.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set.")
        return summary

    # --- Send -------------------------------------------------------------
    for m in msgs:
        send_telegram(token, chat_id, m)

    # --- Update sent log --------------------------------------------------
    _record_sent(filtered, sent)
    # Prune log to last 1000 entries
    if len(sent) > 1000:
        sent = dict(sorted(sent.items(),
                            key=lambda kv: kv[1].get("at", ""))[-1000:])
    results_dir.mkdir(parents=True, exist_ok=True)
    sent_path.write_text(json.dumps(sent, separators=(",",":")))

    summary["sent"] = len(msgs)
    summary["state_changed"] = True
    logger.info("Sent %d message(s): %d sim groups, %d individual.",
                len(msgs), new_sim, new_ind)
    return summary


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Intraday Index Simultaneous Break Scanner")
    ap.add_argument("--results-dir", default="results",
                    help="Directory for sent log (default: results)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print alerts without sending")
    ap.add_argument("--force", action="store_true",
                    help="Run even outside market hours")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        s = run(
            Path(args.results_dir),
            dry_run=args.dry_run,
            token=os.environ.get("TELEGRAM_BOT_TOKEN"),
            chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
            force=args.force,
        )
    except Exception as e:
        logger.error("Intraday scan failed: %s", e, exc_info=True)
        return 1

    logger.info("Result: %s", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
