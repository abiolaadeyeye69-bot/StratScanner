"""
Herman setups: a port of the sweep / C2 / C3 / confirmed-setup logic from the
Pine indicator "Multi Timeframe Fractal Map [Herman]".

What the Pine script does, and what this module keeps
------------------------------------------------------
For each higher timeframe (HTF) it looks at the last closed candles:

* **Sweep**  The candle takes the previous candle's high (or low) and closes
  back inside it:  bearish = high > prev high and close < prev high;
  bullish = low < prev low and close > prev low.
* **C2**  A sweep where the previous candle was a "wrong way" candle: bullish
  C2 needs a red previous candle, bearish C2 a green one. (The Pine labels it
  "2".)
* **C3**  The candle after a C2 that holds the C2 extreme and closes beyond
  the C2 candle's far side (strict) or its midpoint (non-strict).
  (The Pine labels it "3".)
* **Confirmed setup (C2 + CISD)**  After a C2 closes, the CISD level is the
  open of the earliest candle in the run of opposite-colour lower-timeframe
  candles that leads into the C2 extreme. The setup confirms when a candle
  closes beyond that level (on the C2 itself, or on a lower-timeframe bar
  inside the next candle, C3). Stop = the C2 extreme, target = the further of
  the C1/C2 extremes. A setup that has not confirmed by the time C3 closes
  expires, and one whose stop trades before it confirms fails. A confirmed
  setup whose stop later trades is invalidated.
* **SMT / PSP**  The Pine compares against two other index futures. Here the
  correlated markets are SPY, QQQ and IWM. SMT = the symbol and an index
  disagree about a new high/low (two-candle and three-candle forms). PSP = a
  C2 whose close colour is opposite to an index's candle on the same
  timeframe.

Differences from the Pine (deliberate, read these)
--------------------------------------------------
* The Pine runs live on every chart bar. This runs once per scan on closed
  candles; "live" lower-timeframe checks use closed lower bars only.
* Candles are built from Yahoo bars (regular session). 60m candles come from
  15m bars (09:30-10:30 ... 15:30-16:00, the last is a half hour); 4H candles
  from 60m bars (09:30-13:30, 13:30-16:00).
* Lower timeframe used to find the CISD level: M->weekly, W->daily,
  D->60m, 4H->60m, 60m->15m. Monthly candles contain the weekly bars that
  START in that month.
* The Pine's optional time-of-day window is not ported.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

OPEN_ET = dtime(9, 30)
CLOSE_ET = dtime(16, 0)

TFS = ["M", "W", "D", "4H", "60"]
LOWER_OF = {"M": "W", "W": "D", "D": "60", "4H": "60", "60": "15"}
# How many candles back (0 = only the latest closed candle) a setup may have
# been born. D/W/M follow "latest candle only"; intraday keeps one trading
# day so the nightly scan is not limited to the final half-hour candle.
MAX_AGE = {"M": 0, "W": 0, "D": 0, "4H": 1, "60": 6}
CISD_LOOKBACK = 500
INDEX_SYMBOLS = ("SPY", "QQQ", "IWM")


# =========================================================================
# DATA STRUCTURES
# =========================================================================

@dataclass(frozen=True)
class Bar:
    t: datetime          # bar START, timezone-aware UTC
    o: float
    h: float
    l: float
    c: float


@dataclass
class Candle:
    t: datetime          # window start (UTC)
    end: datetime        # window end, exclusive (UTC)
    o: float
    h: float
    l: float
    c: float
    done: bool           # the candle has finished
    lo: int = 0          # slice [lo:hi) of the lower-timeframe bar list
    hi: int = 0


# =========================================================================
# CANDLE BUILDING
# =========================================================================

def et_midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=ET).astimezone(UTC)


def et_at(d: date, t: dtime) -> datetime:
    return datetime.combine(d, t, tzinfo=ET).astimezone(UTC)


def bar_date(b: Bar) -> date:
    return b.t.astimezone(ET).date()


def _span(lower: list[Bar], start: datetime, end: datetime) -> tuple[int, int]:
    ts = [b.t for b in lower]
    return bisect.bisect_left(ts, start), bisect.bisect_left(ts, end)


def _monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _last_weekday_of_month(y: int, m: int) -> date:
    nxt = date(y + (m == 12), (m % 12) + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def weekly_bars(daily: list[Bar]) -> list[Bar]:
    """Aggregate daily bars (Mon-Fri) into weekly bars; t = Monday 00:00 ET."""
    out: list[Bar] = []
    cur: Optional[date] = None
    acc: list[Bar] = []

    def flush():
        if acc:
            out.append(Bar(et_midnight(cur), acc[0].o, max(b.h for b in acc),
                           min(b.l for b in acc), acc[-1].c))

    for b in daily:
        mon = _monday(bar_date(b))
        if mon != cur:
            flush()
            cur, acc = mon, []
        acc.append(b)
    flush()
    return out


def _ohlc(bars: list[Bar]) -> tuple[float, float, float, float]:
    return bars[0].o, max(b.h for b in bars), min(b.l for b in bars), bars[-1].c


def build_daily_candles(daily: list[Bar], lower: list[Bar]) -> list[Candle]:
    """One candle per CLOSED daily bar (the caller has dropped a forming day)."""
    out = []
    for b in daily:
        d = bar_date(b)
        end = et_midnight(d + timedelta(days=1))
        lo, hi = _span(lower, b.t, end)
        out.append(Candle(b.t, end, b.o, b.h, b.l, b.c, True, lo, hi))
    return out


def build_weekly_candles(daily: list[Bar], lower: list[Bar], now: datetime) -> list[Candle]:
    out = []
    groups: dict[date, list[Bar]] = {}
    for b in daily:
        groups.setdefault(_monday(bar_date(b)), []).append(b)
    for mon in sorted(groups):
        bars = groups[mon]
        o, h, l, c = _ohlc(bars)
        start = et_midnight(mon)
        end = et_midnight(mon + timedelta(days=7))
        done = now >= et_at(mon + timedelta(days=4), CLOSE_ET)
        lo, hi = _span(lower, start, end)
        out.append(Candle(start, end, o, h, l, c, done, lo, hi))
    return out


def build_monthly_candles(daily: list[Bar], lower: list[Bar], now: datetime) -> list[Candle]:
    """`lower` must be weekly bars (t = Monday 00:00 ET)."""
    out = []
    groups: dict[tuple[int, int], list[Bar]] = {}
    for b in daily:
        d = bar_date(b)
        groups.setdefault((d.year, d.month), []).append(b)
    for (y, m) in sorted(groups):
        bars = groups[(y, m)]
        o, h, l, c = _ohlc(bars)
        start = et_midnight(date(y, m, 1))
        end = et_midnight(date(y + (m == 12), (m % 12) + 1, 1))
        done = now >= et_at(_last_weekday_of_month(y, m), CLOSE_ET)
        lo, hi = _span(lower, start, end)
        out.append(Candle(start, end, o, h, l, c, done, lo, hi))
    return out


def _intraday_key(b: Bar, tf: str) -> Optional[tuple[date, int]]:
    et = b.t.astimezone(ET)
    tm = et.time()
    if tm < OPEN_ET or tm >= CLOSE_ET:
        return None                                   # outside regular session
    if tf == "60":
        mins = (tm.hour * 60 + tm.minute) - (9 * 60 + 30)
        return et.date(), mins // 60
    if tf == "4H":
        return et.date(), 0 if tm < dtime(13, 30) else 1
    raise ValueError(tf)


def _intraday_window(d: date, k: int, tf: str) -> tuple[datetime, datetime]:
    if tf == "60":
        start = et_at(d, OPEN_ET) + timedelta(minutes=60 * k)
        end = min(start + timedelta(minutes=60), et_at(d, CLOSE_ET))
    else:
        start = et_at(d, OPEN_ET if k == 0 else dtime(13, 30))
        end = et_at(d, dtime(13, 30) if k == 0 else CLOSE_ET)
    return start, end


def build_intraday_candles(lower: list[Bar], tf: str, now: datetime) -> list[Candle]:
    """60m candles from 15m bars, or 4H candles from 60m bars (regular session)."""
    out: list[Candle] = []
    i, n = 0, len(lower)
    while i < n:
        key = _intraday_key(lower[i], tf)
        if key is None:
            i += 1
            continue
        j = i
        while j < n and _intraday_key(lower[j], tf) == key:
            j += 1
        o, h, l, c = _ohlc(lower[i:j])
        start, end = _intraday_window(key[0], key[1], tf)
        out.append(Candle(start, end, o, h, l, c, now >= end, i, j))
        i = j
    return out


# =========================================================================
# PATTERN TESTS (direct ports of the Pine helper functions)
# =========================================================================

def is_bull_rev(prev, cur) -> bool:
    return prev.c < prev.o and cur.l < prev.l and cur.c > prev.l


def is_bear_rev(prev, cur) -> bool:
    return prev.c > prev.o and cur.h > prev.h and cur.c < prev.h


def is_bull_sweep(prev, cur) -> bool:
    return cur.l < prev.l and cur.c > prev.l


def is_bear_sweep(prev, cur) -> bool:
    return cur.h > prev.h and cur.c < prev.h


def is_bull_exp(c2, cur, strict: bool, before_c2) -> bool:
    """cur is C3, c2 the C2 candle, before_c2 the candle before the C2."""
    if not is_bull_rev(before_c2, c2):
        return False
    return cur.l > c2.l and (cur.c > c2.h if strict else cur.c > (c2.h + c2.l) / 2)


def is_bear_exp(c2, cur, strict: bool, before_c2) -> bool:
    if not is_bear_rev(before_c2, c2):
        return False
    return cur.h < c2.h and (cur.c < c2.l if strict else cur.c < (c2.h + c2.l) / 2)


# =========================================================================
# CISD LEVEL
# =========================================================================

def _colour(b) -> int:
    return 1 if b.c > b.o else -1 if b.c < b.o else 0


def cisd_level(lower: list[Bar], ext_idx: int, bias: int) -> tuple[Optional[float], Optional[int]]:
    """Open of the earliest candle in the run of `bias`-coloured lower bars
    that leads into the extreme at `ext_idx` (walking back in time).

    Port of f_cisd_level: bars of the other colour are skipped until the first
    `bias` bar is found, then the run continues until a bar of the other
    colour ends it. Dojis are ignored. At most CISD_LOOKBACK bars are read.
    """
    price: Optional[float] = None
    idx: Optional[int] = None
    stop_at = max(ext_idx - CISD_LOOKBACK, 0)
    i = ext_idx
    while i >= stop_at:
        a = _colour(lower[i])
        if a != 0:
            if a == bias:
                price, idx = lower[i].o, i
            elif price is not None:
                break
        i -= 1
    return price, idx


def _extreme_index(lower: list[Bar], lo: int, hi: int, bullish: bool) -> Optional[int]:
    """First lower bar that made the candle's lowest low (bull) / highest high."""
    best = None
    for i in range(lo, hi):
        if best is None:
            best = i
        elif bullish and lower[i].l < lower[best].l:
            best = i
        elif not bullish and lower[i].h > lower[best].h:
            best = i
    return best


# =========================================================================
# SMT / PSP against the correlated markets
# =========================================================================

def smt_vs(bullish: bool, x0, x1, x2, i0, i1, i2) -> bool:
    """Port of the Pine's two SMT forms for one correlated market."""
    if bullish:
        one = (x0.l < x1.l and i0.l >= i1.l) or (x0.l >= x1.l and i0.l < i1.l)
        two = ((x1.l > x2.l and x0.l < x2.l and i1.l > i0.l and i2.l < i0.l) or
               (x1.l > x0.l and x2.l < x0.l and i1.l > i2.l and i0.l < i2.l))
    else:
        one = (x0.h > x1.h and i0.h <= i1.h) or (x0.h <= x1.h and i0.h > i1.h)
        two = ((x1.h < x2.h and x0.h > x2.h and i1.h < i0.h and i2.h > i0.h) or
               (x1.h < x0.h and x2.h > x0.h and i1.h < i2.h and i0.h > i2.h))
    return one or two


# =========================================================================
# EVALUATION
# =========================================================================

def _setup(candles: list[Candle], lower: list[Bar], k: int, bullish: bool) -> dict:
    """The confirmed-setup state machine for the C2 at candles[k]."""
    d = 1 if bullish else -1
    c0, c1 = candles[k], candles[k - 1]
    out: dict = {"status": "no_data", "cisd": None, "stop": None, "target": None,
                 "entry": None, "rr": None, "rr_at_level": None}
    if not lower or c0.hi <= c0.lo:
        return out
    ext = _extreme_index(lower, c0.lo, c0.hi, bullish)
    level, _ = cisd_level(lower, ext, -d)
    if level is None:
        out["status"] = "no_level"
        return out
    stop = c0.l if bullish else c0.h
    target = max(c0.h, c1.h) if bullish else min(c0.l, c1.l)
    out.update(cisd=level, stop=stop, target=target)
    risk_at_level = abs(level - stop)
    room_at_level = (target - level) if bullish else (level - target)
    if risk_at_level > 0 and room_at_level > 0:
        out["rr_at_level"] = round(room_at_level / risk_at_level, 2)

    state = 1

    def confirm(entry: float) -> int:
        risk = abs(entry - stop)
        room = (target - entry) if bullish else (entry - target)
        if risk <= 0 or room <= 0:
            return -1
        out["entry"] = entry
        out["rr"] = round(room / risk, 2)
        return 2

    if (c0.c > level) if bullish else (c0.c < level):
        state = confirm(c0.c)
        out["confirmed_on"] = "C2"

    c3 = candles[k + 1] if k + 1 < len(candles) else None
    if c3 is not None and state in (1, 2):
        for b in lower[c3.lo:c3.hi]:
            broken = (b.l < stop) if bullish else (b.h > stop)
            if state == 1:
                if broken:
                    state = -2
                    break
                if (b.c > level) if bullish else (b.c < level):
                    state = confirm(b.c)
                    out["confirmed_on"] = "C3"
                    if state == -1:
                        break
            elif broken:                       # state 2
                state = 0
                break

    if state == 1:
        out["status"] = "expired" if (c3 is not None and c3.done) else "armed"
    else:
        out["status"] = {2: "confirmed", 0: "invalidated", -1: "no_room", -2: "failed"}[state]
    return out


def evaluate_candle(
    candles: list[Candle],
    lower: list[Bar],
    k: int,
    strict_c3: bool = True,
    indices: Optional[dict[str, dict[datetime, Candle]]] = None,
    self_sym: str = "",
) -> list[dict]:
    """Rows for the closed candle at index k (needs k >= 1)."""
    if k < 1:
        return []
    c0, c1 = candles[k], candles[k - 1]
    c2 = candles[k - 2] if k >= 2 else None
    rows: list[dict] = []
    for bullish in (True, False):
        sweep = is_bull_sweep(c1, c0) if bullish else is_bear_sweep(c1, c0)
        c2_hit = is_bull_rev(c1, c0) if bullish else is_bear_rev(c1, c0)
        c3_hit = False
        if c2 is not None:
            c3_hit = (is_bull_exp(c1, c0, strict_c3, c2) if bullish
                      else is_bear_exp(c1, c0, strict_c3, c2))
        if not (sweep or c3_hit):
            continue
        pat = "C3" if c3_hit else "C2" if c2_hit else "Sweep"
        row: dict = {
            "dir": "bullish" if bullish else "bearish",
            "pat": pat,
            "t": c0.t.strftime("%Y-%m-%dT%H:%MZ"),
            "o": c0.o, "h": c0.h, "l": c0.l, "c": c0.c,
            "swept": c1.l if bullish else c1.h,
        }
        if pat == "C2":
            row.update(_setup(candles, lower, k, bullish))
        if indices:
            psp, smt = [], []
            for name, series in indices.items():
                if name == self_sym:
                    continue
                i0 = series.get(c0.t)
                i1 = series.get(c1.t)
                i2 = series.get(c2.t) if c2 is not None else None
                if i0 is None or i1 is None:
                    continue
                if pat == "C2" and c0.c != c0.o and ((c0.c > c0.o) == bullish):
                    if (i0.c < i0.o) if bullish else (i0.c > i0.o):
                        psp.append(name)
                if i2 is not None and c2 is not None and smt_vs(bullish, c0, c1, c2, i0, i1, i2):
                    smt.append(name)
            row["psp"] = psp
            row["smt"] = smt
        rows.append(row)
    return rows


FORMING_TFS = ("W", "M")        # the still-open candle is also evaluated on these


def scan_symbol(
    candles: list[Candle],
    lower: list[Bar],
    tf: str,
    strict_c3: bool = True,
    indices: Optional[dict[str, dict[datetime, Candle]]] = None,
    self_sym: str = "",
) -> list[dict]:
    """Rows for every closed candle within MAX_AGE of the newest closed one.

    On FORMING_TFS the candle that is still open is evaluated too, with the latest
    close standing in for its close. Those rows carry forming=True and age 0, and a
    C2's setup state is reported as "forming" (the computed state is kept in
    cisd_status) because the candle's colour and close can still change.
    """
    closed_n = len(candles) if (candles and candles[-1].done) else len(candles) - 1
    rows: list[dict] = []
    if closed_n >= 2:
        for back in range(MAX_AGE[tf] + 1):
            k = closed_n - 1 - back
            if k < 1:
                break
            for r in evaluate_candle(candles, lower, k, strict_c3, indices, self_sym):
                r["age"] = back
                rows.append(r)
    if tf in FORMING_TFS and candles and not candles[-1].done and len(candles) >= 2:
        for r in evaluate_candle(candles, lower, len(candles) - 1, strict_c3, indices, self_sym):
            r["age"] = 0
            r["forming"] = True
            if r["pat"] == "C2":
                r["cisd_status"] = r.get("status")
                r["status"] = "forming"
            rows.append(r)
    return rows
