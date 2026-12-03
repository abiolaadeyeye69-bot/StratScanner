"""
Miyagi 1-3-1 engine: a port of the "MIYAGI 1-3-1" strategy in the Pine indicator
"Miyagi Strats" (the other two strategies in that script, 322 and 4HR, are not
ported here).

The setup
---------
Three consecutive 12H candles (6H on SPX) with Strat types 1 -> 3 -> 1:
  1 = inside bar, 3 = outside bar (takes out both sides of the previous candle).
Entry is 50% of the trailing 1 bar. The first regular-session open (09:30 ET)
after that 1 bar has closed decides the side:
  open ABOVE the 50% -> PUTS      open BELOW the 50% -> CALLS
PT1 = far side of the trailing 1 bar, PT2 = far side of the 3 bar.
Exit: the "60-minute flip" (a break of the last completed 60-minute candle
against the trade). The trade lives for that one session only (flat at 16:00).

Candle anchoring (ASSUMPTION, see README / PR): TradingView with Extended
Trading Hours ON anchors intraday candles to the 04:00 ET session start, so
    12H = [04:00,16:00) [16:00,20:00)
     6H = [04:00,10:00) [10:00,16:00) [16:00,20:00)
and SPX (regular session only) 6H = [09:30,15:30) [15:30,16:00).
This matches the Pine comments (the 20:00 close ends the "trading day"; a 6H SPX
bar starts at 09:30). It is NOT verified against a live TradingView chart.

Replay
------
The Pine script replays sub-bars (1m/5m/15m) inside each chart bar. This port
replays Yahoo 60-minute bars (extended hours), so fills/targets inside one
hourly bar have unknown intrabar order. Rows where the fill and a target landed
in the same hourly bar are flagged `same_bar`. The 60-minute flip candle uses
the Pine definition (clock-hour buckets built from the sub-bars).

Pure functions; no network. Data comes from miyagi_scan.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

PRE_MIN = 240       # 04:00 pre-market
OPEN_MIN = 570      # 09:30 open
EOD_MIN = 960       # 16:00 close
DAY_END_MIN = 1200  # 20:00 extended-hours close

WINDOWS = {
    "12H": [(240, 960), (960, 1200)],
    "6H": [(240, 600), (600, 960), (960, 1200)],
}
SPX_WINDOWS = {"6H": [(570, 930), (930, 960)]}
SPX_SYMBOLS = {"SPX", "^GSPC", "^SPX"}
ARMED_EXPIRY = timedelta(days=5)      # Pine: ms==1 and time > mAdoptT + 5d -> idle

RESULT_LABELS = {
    "PT2": "Both targets",
    "PT1": "Target 1",
    "FLIP": "60-min flip (loss)",
    "NOFILL": "No fill",
    "FLAT": "Flat at the close",
    "EXPIRED": "Expired before the open",
}
WINS = {"PT1", "PT2"}


# =========================================================================
# CANDLES
# =========================================================================

@dataclass
class Candle:
    day: date
    idx: int
    start: datetime         # UTC
    end: datetime           # UTC, = Pine time_close
    o: float
    h: float
    l: float
    c: float
    n: int = 1


def windows_for(tf: str, spx: bool = False) -> Optional[list[tuple[int, int]]]:
    if spx:
        return SPX_WINDOWS.get(tf)          # SPX has no 12H variant in the Pine
    return WINDOWS.get(tf)


def _minute(dt_et: datetime) -> int:
    return dt_et.hour * 60 + dt_et.minute


def bar_end(ts: datetime) -> datetime:
    """End of a Yahoo extended-hours hourly bar (09:00 and 15:30 bars are half hours)."""
    m = _minute(ts.astimezone(ET))
    return ts + timedelta(minutes=30 if m in (540, 930) else 60)


def build_candles(bars: list, tf: str, spx: bool = False) -> list[Candle]:
    """Group hourly bars (.ts UTC, .open/.high/.low/.close) into 6H/12H candles."""
    wins = windows_for(tf, spx)
    if not wins:
        return []
    acc: dict[tuple[date, int], Candle] = {}
    for b in bars:
        et = b.ts.astimezone(ET)
        m = _minute(et)
        for i, (a, z) in enumerate(wins):
            if a <= m < z:
                key = (et.date(), i)
                c = acc.get(key)
                if c is None:
                    end = datetime(et.year, et.month, et.day, z // 60, z % 60, tzinfo=ET)
                    start = datetime(et.year, et.month, et.day, a // 60, a % 60, tzinfo=ET)
                    acc[key] = Candle(et.date(), i, start.astimezone(UTC), end.astimezone(UTC),
                                      b.open, b.high, b.low, b.close)
                else:
                    c.h = max(c.h, b.high)
                    c.l = min(c.l, b.low)
                    c.c = b.close
                    c.n += 1
                break
    return [acc[k] for k in sorted(acc)]


def strat_type(ph: float, pl: float, ch: float, cl: float) -> int:
    """1 inside, 2 up, -2 down, 3 outside (Pine stratType)."""
    up, dn = ch > ph, cl < pl
    if up and dn:
        return 3
    if up:
        return 2
    if dn:
        return -2
    return 1


def find_patterns(candles: list[Candle], strict: bool = True) -> list[int]:
    """Indices of candles that COMPLETE a 1-3-1 (the trailing 1)."""
    ty: list[Optional[int]] = [None] * len(candles)
    for i in range(1, len(candles)):
        p, c = candles[i - 1], candles[i]
        ty[i] = strat_type(p.h, p.l, c.h, c.l)
    out = []
    for i in range(3 if strict else 2, len(candles)):
        if ty[i] == 1 and ty[i - 1] == 3 and (not strict or ty[i - 2] == 1):
            out.append(i)
    return out


# =========================================================================
# SETUP STATE
# =========================================================================

@dataclass
class Setup:
    tf: str
    key: str                    # ISO end time of the trailing 1 candle
    adopt_t: datetime           # UTC, trailing 1 candle close
    mid: float
    h1: float
    l1: float
    h3: float
    l3: float
    starts: list = field(default_factory=list)   # ISO starts of the 1,3,1 candles
    stage: str = "armed"        # armed | wait | in | done
    direction: Optional[str] = None   # PUTS | CALLS
    day: Optional[date] = None        # the session the trade belongs to
    open_px: Optional[float] = None
    entered: bool = False
    pt1: bool = False
    pt2: bool = False
    fade: bool = False
    same_bar: bool = False
    entry_t: Optional[datetime] = None
    result: Optional[str] = None
    done_t: Optional[datetime] = None

    @property
    def pt1_px(self) -> Optional[float]:
        if not self.direction:
            return None
        return self.l1 if self.direction == "PUTS" else self.h1

    @property
    def pt2_px(self) -> Optional[float]:
        if not self.direction:
            return None
        return self.l3 if self.direction == "PUTS" else self.h3


def replay(bars: list, candles: list[Candle], now: datetime,
           strict: bool = True) -> list[Setup]:
    """Run the Pine state machine over closed hourly bars. Returns all setups in
    adoption order; the last one may still be live (stage != 'done')."""
    pend = [i for i in find_patterns(candles, strict) if candles[i].end <= now]
    ptr = 0
    setups: list[Setup] = []
    cur: Optional[Setup] = None
    tf_name = ""

    rth_day = None
    rth_open_t = None
    rth_open = None
    hr_id = None
    hh = hl = None
    fh = fl = None
    fday = None

    def resolve(s: Setup, code: str, t: datetime):
        s.result = code
        s.stage = "done"
        s.done_t = t

    def adopt_upto(t: datetime):
        nonlocal cur, ptr
        while ptr < len(pend) and candles[pend[ptr]].end <= t:
            ci = pend[ptr]
            ptr += 1
            if cur is not None and cur.stage in ("wait", "in"):
                continue                            # a live trade blocks adoption
            c = candles[ci]
            key = c.end.isoformat()
            if cur is not None and cur.key == key:
                continue
            if cur is not None and cur.stage == "armed":
                setups.remove(cur)                  # Pine silently replaces an armed setup
            c3 = candles[ci - 1]
            s = Setup(tf=tf_name, key=key, adopt_t=c.end, mid=(c.h + c.l) / 2,
                      h1=c.h, l1=c.l, h3=c3.h, l3=c3.l,
                      starts=[candles[ci - 2].start.isoformat(), c3.start.isoformat(),
                              c.start.isoformat()])
            setups.append(s)
            cur = s

    for b in bars:
        tj = b.ts
        adopt_upto(tj)
        et = tj.astimezone(ET)
        mj = _minute(et)
        dj = et.date()

        # hard expiries
        if cur is not None:
            if cur.stage in ("wait", "in") and cur.day is not None and dj > cur.day:
                resolve(cur, "PT1" if cur.pt1 else "FLAT" if cur.entered else "NOFILL", tj)
                cur = None
            elif cur.stage == "armed" and tj > cur.adopt_t + ARMED_EXPIRY:
                resolve(cur, "EXPIRED", tj)
                cur = None

        # the regular-session opening print of each day
        if OPEN_MIN <= mj < EOD_MIN and rth_day != dj:
            rth_day, rth_open_t, rth_open = dj, tj, b.open
        if (cur is not None and cur.stage == "armed" and rth_open_t is not None
                and rth_open_t > cur.adopt_t):
            cur.direction = "PUTS" if rth_open > cur.mid else "CALLS"
            cur.day = rth_day
            cur.open_px = rth_open
            cur.stage = "wait"

        # rolling 60-minute candle (extended hours count), Pine bucket = clock hour
        bid = (dj.toordinal(), mj // 60)
        if hr_id is None:
            hr_id, hh, hl = bid, b.high, b.low
        elif bid != hr_id:
            fh, fl, fday = hh, hl, date.fromordinal(hr_id[0])
            hr_id, hh, hl = bid, b.high, b.low
        else:
            hh, hl = max(hh, b.high), min(hl, b.low)
        flip_ok = fh is not None and fday == dj

        if cur is None:
            continue
        s = cur

        # midpoint already tested pre-market -> fade risk
        if (s.stage == "armed" and PRE_MIN <= mj < OPEN_MIN
                and b.high >= s.mid and b.low <= s.mid):
            s.fade = True

        if s.stage in ("wait", "in") and mj >= OPEN_MIN:
            if mj >= EOD_MIN:
                resolve(s, "PT1" if s.pt1 else "FLAT" if s.entered else "NOFILL", tj)
                cur = None
                continue
            puts = s.direction == "PUTS"
            just = False
            if not s.entered and b.high >= s.mid and b.low <= s.mid:
                s.entered, s.stage, s.entry_t, just = True, "in", tj, True
            if s.entered:
                if not s.pt1 and (b.low <= s.l1 if puts else b.high >= s.h1):
                    s.pt1 = True
                    if just:
                        s.same_bar = True
                if s.pt1 and (b.low <= s.l3 if puts else b.high >= s.h3):
                    s.pt2 = True
                    if just:
                        s.same_bar = True
                    resolve(s, "PT2", tj)
                    cur = None
                elif not just and flip_ok and (b.high > fh if puts else b.low < fl):
                    resolve(s, "PT1" if s.pt1 else "FLIP", tj)
                    cur = None

    # candles that closed after the last bar, then the 5-day expiry as of `now`
    adopt_upto(now)
    if cur is not None and cur.stage == "armed" and now > cur.adopt_t + ARMED_EXPIRY:
        resolve(cur, "EXPIRED", now)
    return setups


# =========================================================================
# SNAPSHOT (what the dashboard shows)
# =========================================================================

def _et(dt: Optional[datetime]) -> Optional[str]:
    return dt.astimezone(ET).strftime("%Y-%m-%d %H:%M") if dt else None


def state_label(s: Setup) -> str:
    if s.stage == "armed":
        return "ARMED"
    if s.stage == "wait":
        return "WAITING FILL"
    if s.stage == "in":
        return "IN TRADE"
    return "DONE"


def setup_row(s: Setup, last: float) -> dict:
    r = {
        "tf": s.tf,
        "state": state_label(s),
        "dir": s.direction,
        "adopt": _et(s.adopt_t),
        "starts": [_et(datetime.fromisoformat(x)) for x in s.starts],
        "mid": s.mid, "h1": s.h1, "l1": s.l1, "h3": s.h3, "l3": s.l3,
        "last": last,
        "dist": round((s.mid - last) / last * 100, 2) if last else None,
        "fade": s.fade,
    }
    if s.direction:
        r.update(open=s.open_px, pt1=s.pt1_px, pt2=s.pt2_px, session=s.day.isoformat(),
                 entered=s.entered, hit1=s.pt1, hit2=s.pt2)
        if s.entry_t:
            r["entry_t"] = _et(s.entry_t)
        if s.same_bar:
            r["same_bar"] = True
    if s.result:
        r["res"] = s.result
        r["res_label"] = RESULT_LABELS[s.result]
        r["done_t"] = _et(s.done_t)
    return r


def summarize(setups: list[Setup]) -> dict:
    """Outcome counts over completed setups (a sample, not an edge estimate)."""
    done = [s for s in setups if s.result and s.result != "EXPIRED"]
    out = {"setups": len(done)}
    for code in ("PT2", "PT1", "FLIP", "NOFILL", "FLAT"):
        out[code] = sum(1 for s in done if s.result == code)
    filled = [s for s in done if s.entered]
    out["filled"] = len(filled)
    out["wins"] = sum(1 for s in filled if s.result in WINS)
    return out


def daily_atr(bars: list, now: datetime, n: int = 14) -> Optional[float]:
    """ATR(n), Wilder smoothing, of REGULAR-SESSION daily candles built from the
    hourly bars (09:30-16:00 ET only; extended hours are ignored). Needs n+1
    completed sessions; today's session counts only after 16:00 ET. Seeded with
    the simple average of the first n true ranges, so with ~40 sessions of history
    it is close to, not identical to, a long-history TradingView ATR."""
    now_et = now.astimezone(ET)
    sess: dict[date, list] = {}
    for b in bars:
        et = b.ts.astimezone(ET)
        if OPEN_MIN <= _minute(et) < EOD_MIN:
            if et.date() == now_et.date() and _minute(now_et) < EOD_MIN:
                continue                      # today's session is still open
            sess.setdefault(et.date(), []).append(b)
    days = sorted(sess)
    if len(days) < n + 1:
        return None
    trs: list[float] = []
    prev_close = sess[days[0]][-1].close
    for d in days[1:]:
        bs = sess[d]
        hi, lo = max(x.high for x in bs), min(x.low for x in bs)
        trs.append(max(hi - lo, abs(hi - prev_close), abs(lo - prev_close)))
        prev_close = bs[-1].close
    atr = sum(trs[:n]) / n
    for tr in trs[n:]:
        atr = (atr * (n - 1) + tr) / n
    return atr


def scan_symbol(bars: list, now: datetime, spx: bool = False,
                tfs: tuple = ("12H", "6H"), live_days: int = 6) -> tuple[list[dict], dict]:
    """(rows, per-tf stats) for one symbol. A row is the latest setup if it is
    still live or finished within `live_days` calendar days."""
    rows: list[dict] = []
    stats: dict[str, list[Setup]] = {}
    if not bars:
        return rows, {}
    last = bars[-1].close
    atr = daily_atr(bars, now)
    for tf in tfs:
        candles = build_candles(bars, tf, spx)
        if len(candles) < 4:
            continue
        setups = replay(bars, [c for c in candles], now)
        for s in setups:
            s.tf = tf
        stats[tf] = setups
        if not setups:
            continue
        s = setups[-1]
        ref = s.done_t or s.adopt_t
        if s.stage != "done" or (now - ref) <= timedelta(days=live_days):
            if s.result == "EXPIRED":
                continue
            row = setup_row(s, last)
            if atr is not None:
                row["atr"] = round(atr, 4)
                row["atr_pct"] = round(atr / last * 100, 2) if last else None
            rows.append(row)
    return rows, {tf: summarize(v) for tf, v in stats.items()}
