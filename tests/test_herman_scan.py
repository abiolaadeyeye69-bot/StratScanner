import random
from datetime import date, datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo

import herman_scan as hs
from targets_data import HourBar
from targets_scan import Entry
from timeframes import DailyBar

ET = ZoneInfo("America/New_York")
UTC = timezone.utc
NOW = datetime(2026, 12, 18, 22, 30, tzinfo=UTC)          # Friday after the close


def _days(n, end):
    d, out = end, []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


def make_data(seed, n_daily=400, n_intraday_days=40):
    rnd = random.Random(seed)
    px = 100.0
    daily = []
    for d in _days(n_daily, date(2026, 12, 18)):
        o = px
        c = o * (1 + rnd.uniform(-0.03, 0.03))
        h = max(o, c) * (1 + rnd.uniform(0, 0.015))
        l = min(o, c) * (1 - rnd.uniform(0, 0.015))
        daily.append(DailyBar(d, o, h, l, c, 1e6))
        px = c
    m15, h60 = [], []
    px = daily[-n_intraday_days].open
    for d in _days(n_intraday_days, date(2026, 12, 18)):
        start = datetime.combine(d, dtime(9, 30), tzinfo=ET).astimezone(UTC)
        bars = []
        for i in range(26):
            o = px
            c = o * (1 + rnd.uniform(-0.004, 0.004))
            h = max(o, c) * 1.001
            l = min(o, c) * 0.999
            bars.append(HourBar(start + timedelta(minutes=15 * i), o, h, l, c, 1000))
            px = c
        m15 += bars
        for k in range(7):
            chunk = bars[4 * k:4 * k + 4]
            h60.append(HourBar(chunk[0].ts, chunk[0].open, max(b.high for b in chunk),
                               min(b.low for b in chunk), chunk[-1].close, 4000))
    return daily, h60, m15


def test_end_to_end_with_fake_feeds(tmp_path):
    syms = ["SPY", "QQQ", "IWM", "AAA", "BBB", "CCC"]
    data = {s: make_data(i) for i, s in enumerate(syms)}
    uni = [Entry(symbol=s, yahoo=s) for s in syms]
    res = hs.run_herman(
        results_dir=tmp_path, universe=uni, now=NOW, save=False, pause=0,
        daily_downloader=lambda ss: {s: data[s][0] for s in ss},
        hourly_downloader=lambda ss: {s: data[s][1] for s in ss},
        m15_downloader=lambda ss: {s: data[s][2] for s in ss},
    )
    assert res["scan_date"] == "2026-12-18"
    assert res["rows"], "random data should produce at least one sweep"
    seen_tfs = {r["tf"] for r in res["rows"]}
    assert seen_tfs <= {"M", "W", "D", "4H", "60"}
    for r in res["rows"]:
        assert r["dir"] in ("bullish", "bearish") and r["pat"] in ("Sweep", "C2", "C3")
        assert 0 <= r["age"] <= {"M": 0, "W": 0, "D": 0, "4H": 1, "60": 6}[r["tf"]]
        if r["pat"] == "C2":
            assert r["status"] in ("forming", "armed", "confirmed", "invalidated", "expired",
                                   "failed", "no_room", "no_level", "no_data")
        if r["sym"] in ("SPY", "QQQ", "IWM"):
            assert r["sym"] not in r.get("psp", []) and r["sym"] not in r.get("smt", [])
    daily_rows = [r for r in res["rows"] if r["tf"] == "D"]
    assert all(r["age"] == 0 for r in daily_rows)
    assert any("psp" in r for r in res["rows"])
    forming = [r for r in res["rows"] if r.get("forming")]
    assert all(r["tf"] in ("W", "M") and r["age"] == 0 for r in forming)


def test_feed_outage_is_refused(tmp_path):
    import pytest
    from targets_data import TargetsDataError
    uni = [Entry(symbol=s, yahoo=s) for s in ["A", "B", "C", "D", "E"]]
    with pytest.raises(TargetsDataError):
        hs.run_herman(results_dir=tmp_path, universe=uni, now=NOW, save=False, pause=0,
                      timeframes=["D"],
                      daily_downloader=lambda ss: {})
