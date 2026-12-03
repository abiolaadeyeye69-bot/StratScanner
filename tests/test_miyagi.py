"""Tests for the Miyagi 1-3-1 engine and scan wrapper.

Synthetic bars only (no network). They pin down OUR port of the Pine logic:
candle anchoring, 1-3-1 detection, open-side decision, fill / PT1 / PT2 /
60-minute flip / no-fill / flat, same-bar flag, fade flag, guards. They say
nothing about whether Yahoo serves the extended-hours bars, or whether
TradingView anchors candles the same way.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

import miyagi
import miyagi_scan
from miyagi import ET, build_candles, find_patterns, replay, scan_symbol, strat_type
from targets_data import HourBar, TargetsDataError
from targets_scan import Entry

UTC = timezone.utc
D1, D2, D3 = date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2)   # Mon, Tue, Wed (EST)

FIRST = [(4, 0), (5, 0), (6, 0), (7, 0), (8, 0)] + [(9, 30)] + [(h, 30) for h in range(10, 16)]
SECOND = [(16, 0), (17, 0), (18, 0), (19, 0)]


def hb(day, hh, mm, o, h, l, c):
    ts = datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET).astimezone(UTC)
    return HourBar(ts=ts, open=o, high=h, low=l, close=c, volume=1e5)


def _fill(day, times, lo, hi):
    mid = (lo + hi) / 2
    out = []
    for i, (hh, mm) in enumerate(times):
        h = hi if i == 0 else min(hi, mid + 0.1)
        l = lo if i == 1 else max(lo, mid - 0.1)
        out.append(hb(day, hh, mm, mid, h, l, mid))
    return out


def day_bars(day, first, second):
    return _fill(day, FIRST, *first) + _fill(day, SECOND, *second)


def history():
    """candle0 (100-110), candle1 inside (101-109), candle2 outside (95-115),
    candle3 inside (97-113): 1-3-1 completes at D2 20:00. mid=105."""
    return day_bars(D1, (100, 110), (101, 109)) + day_bars(D2, (95, 115), (97, 113))


NOW_ARMED = datetime(2026, 12, 1, 20, 1, tzinfo=ET).astimezone(UTC)


def end_of(day):
    return datetime(day.year, day.month, day.day, 20, 1, tzinfo=ET).astimezone(UTC)


def session(day, rows):
    """rows: list of (hh, mm, o, h, l, c) explicit regular-session bars; pre-market
    bars sit flat at the first row's open unless given."""
    return [hb(day, *r) for r in rows]


def run(extra, now=None):
    bars = history() + extra
    candles = build_candles(bars, "12H")
    s = replay(bars, candles, now or end_of(D3))
    return s


# ---------------------------------------------------------------- candles
def test_12h_and_6h_windows_and_closes():
    bars = day_bars(D1, (100, 110), (101, 109))
    c12 = build_candles(bars, "12H")
    assert len(c12) == 2
    assert c12[0].end.astimezone(ET).hour == 16 and c12[1].end.astimezone(ET).hour == 20
    assert (c12[0].h, c12[0].l) == (110, 100) and (c12[1].h, c12[1].l) == (109, 101)
    c6 = build_candles(bars, "6H")
    assert [c.end.astimezone(ET).hour for c in c6] == [10, 16, 20]


def test_spx_six_hour_rule():
    bars = [hb(D1, 9, 30, 100, 101, 99, 100), hb(D1, 10, 30, 100, 102, 99, 101),
            hb(D1, 15, 30, 101, 103, 100, 102)]
    c = build_candles(bars, "6H", spx=True)
    assert [x.end.astimezone(ET).strftime("%H:%M") for x in c] == ["15:30", "16:00"]
    assert build_candles(bars, "12H", spx=True) == []


def test_strat_types():
    assert strat_type(110, 100, 109, 101) == 1
    assert strat_type(110, 100, 115, 95) == 3
    assert strat_type(110, 100, 112, 101) == 2
    assert strat_type(110, 100, 109, 98) == -2


def test_pattern_found_once_and_not_for_121():
    c = build_candles(history(), "12H")
    assert find_patterns(c) == [3]
    # make candle 2 only an up-2 (no outside bar): no 1-3-1
    bad = day_bars(D1, (100, 110), (101, 109)) + day_bars(D2, (102, 115), (103, 113))
    assert find_patterns(build_candles(bad, "12H")) == []


# ---------------------------------------------------------------- replay
def test_armed_overnight_before_open():
    bars = history()
    s = replay(bars, build_candles(bars, "12H"), NOW_ARMED)
    assert len(s) == 1 and s[0].stage == "armed" and s[0].direction is None
    assert s[0].mid == 105 and (s[0].h1, s[0].l1, s[0].h3, s[0].l3) == (113, 97, 115, 95)


def test_open_above_mid_is_puts_and_both_targets():
    pre = [hb(D3, h, 0, 108, 108.4, 107.6, 108) for h in range(4, 9)]
    rows = pre + session(D3, [
        (9, 30, 108, 108.5, 107, 107.5),
        (10, 30, 107.5, 107.5, 104.5, 105),     # touches 105 -> fill
        (11, 30, 105, 105, 96.5, 97),           # <= 97 -> PT1
        (12, 30, 97, 97.5, 94.5, 95),           # <= 95 -> PT2
    ])
    s = run(rows)[-1]
    assert s.direction == "PUTS" and s.entered and s.pt1 and s.pt2
    assert s.result == "PT2" and s.stage == "done" and not s.same_bar


def test_open_below_mid_is_calls():
    pre = [hb(D3, h, 0, 102, 102.4, 101.6, 102) for h in range(4, 9)]
    rows = pre + session(D3, [
        (9, 30, 102, 103, 101.5, 102.5),
        (10, 30, 102.5, 105.5, 102, 105),       # fill at 105
        (11, 30, 105, 113.5, 104.9, 113),       # >= 113 PT1
        (12, 30, 113, 115.5, 112.5, 115),       # >= 115 PT2
    ])
    s = run(rows)[-1]
    assert s.direction == "CALLS" and s.result == "PT2"
    assert s.pt1_px == 113 and s.pt2_px == 115


def test_no_fill_closes_at_16():
    rows = session(D3, [(9, 30, 108, 109, 107, 108)] + [(h, 30, 108, 109, 107, 108) for h in range(10, 16)]
                   + [(16, 0, 108, 108.5, 107, 108)])
    s = run(rows)[-1]
    assert s.direction == "PUTS" and not s.entered and s.result == "NOFILL"


def test_flip_loss_uses_prior_completed_hour_not_same_bar():
    rows = session(D3, [
        (9, 30, 108, 108.5, 107, 107.5),
        (10, 30, 107.5, 107.5, 104.5, 105),     # fill; flip level now = this bar's high 107.5 after it completes
        (11, 30, 105, 109, 104.8, 108.5),       # high 109 > 107.5 -> flip, no PT1 -> loss
    ])
    s = run(rows)[-1]
    assert s.entered and not s.pt1 and s.result == "FLIP"


def test_no_flip_on_the_bar_that_filled():
    # the fill bar itself spikes above the previous hour's high: must NOT flip
    rows = session(D3, [
        (9, 30, 108, 108.5, 107, 107.5),
        (10, 30, 107.5, 110, 104.5, 105),
        (16, 0, 105, 105.2, 104.9, 105),
    ])
    s = run(rows)[-1]
    assert s.result == "FLAT"


def test_pt1_then_flip_is_a_win():
    rows = session(D3, [
        (9, 30, 108, 108.5, 107, 107.5),
        (10, 30, 107.5, 107.5, 104.5, 105),
        (11, 30, 105, 105.2, 96.8, 97),         # PT1
        (12, 30, 97, 98.5, 96.5, 98),           # high 98.5 > prior high 105.2? no
        (13, 30, 98, 106, 97.5, 105),           # 106 > 98.5 -> flip after PT1 = win
    ])
    s = run(rows)[-1]
    assert s.pt1 and not s.pt2 and s.result == "PT1"


def test_same_bar_fill_and_target_is_flagged():
    rows = session(D3, [
        (9, 30, 108, 108.5, 107, 107.5),
        (10, 30, 107.5, 107.6, 96.5, 97),       # fills AND hits PT1 in one hourly bar
        (16, 0, 97, 97.5, 96.9, 97),
    ])
    s = run(rows)[-1]
    assert s.same_bar and s.pt1 and s.result == "PT1"


def test_fade_flag_when_midpoint_tested_premarket():
    pre = [hb(D3, 4, 0, 108, 108.5, 104.8, 106), hb(D3, 5, 0, 106, 108, 105.5, 108)]
    rows = pre + session(D3, [(9, 30, 108, 108.5, 107, 107.5), (16, 0, 107.5, 108, 107, 107.5)])
    s = run(rows)[-1]
    assert s.fade


def test_candle_closing_after_the_open_does_not_use_that_days_open():
    """12H first candle closes 16:00; today's 09:30 open is behind it, so the
    side is decided by the NEXT session's open."""
    # day with 1-3-1 completing on the first (04:00-16:00) candle of D2:
    # D1 second candle becomes the 3, so build D0/D1 differently
    d0 = date(2026, 11, 27)
    bars = (day_bars(d0, (100, 110), (101, 109))         # c0, c1(inside)  -> ty 1
            + day_bars(D1, (95, 115), (97, 113))          # c2 outside (3), c3 inside (1) -> pattern at D1 20:00
            )
    s = replay(bars, build_candles(bars, "12H"), end_of(D1))
    assert s and s[-1].stage == "armed"
    # adoption is after D1's own open, so nothing is decided until D2's open
    assert s[-1].adopt_t.astimezone(ET).date() == D1 and s[-1].direction is None


def test_armed_setup_expires_after_five_days():
    bars = history()
    s = replay(bars, build_candles(bars, "12H"), NOW_ARMED + timedelta(days=6))
    assert s[-1].result == "EXPIRED"


# ---------------------------------------------------------------- scan wrapper
def test_scan_symbol_row_shape_and_distance():
    bars = history()
    rows, stats = scan_symbol(bars, NOW_ARMED, tfs=("12H",))
    assert len(rows) == 1
    r = rows[0]
    assert r["tf"] == "12H" and r["state"] == "ARMED" and r["mid"] == 105
    assert r["adopt"] == "2026-12-01 20:00" and len(r["starts"]) == 3
    assert r["dist"] == round((105 - bars[-1].close) / bars[-1].close * 100, 2)
    assert stats["12H"]["setups"] == 0


def test_scan_symbol_reports_outcomes_in_stats():
    rows_ = session(D3, [(9, 30, 108, 108.5, 107, 107.5), (10, 30, 107.5, 107.5, 104.5, 105),
                         (11, 30, 105, 105, 96.5, 97), (12, 30, 97, 97.5, 94.5, 95)])
    bars = history() + rows_
    rows, stats = scan_symbol(bars, end_of(D3), tfs=("12H",))
    assert rows[0]["state"] == "DONE" and rows[0]["res"] == "PT2"
    assert stats["12H"] == {"setups": 1, "PT2": 1, "PT1": 0, "FLIP": 0, "NOFILL": 0, "FLAT": 0,
                            "filled": 1, "wins": 1}


def _downloader(bars_by_sym):
    def dl(symbols):
        return {s: bars_by_sym[s] for s in symbols if s in bars_by_sym}
    return dl


def test_run_miyagi_end_to_end(tmp_path):
    uni = [Entry("AAA", "AAA"), Entry("BBB", "BBB")]
    out = miyagi_scan.run_miyagi(
        universe=uni, downloader=_downloader({"AAA": history(), "BBB": history()}),
        now=NOW_ARMED, pause=0, save=True, output_dir=tmp_path, tfs=["12H"])
    assert out["schema"] == 1 and out["scanned"] == 2
    assert out["counts"]["12H"]["armed"] == 2
    assert {r["sym"] for r in out["rows"]} == {"AAA", "BBB"}
    files = list(tmp_path.glob("miyagi_stocks_*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["rows"]


def test_run_miyagi_refuses_thin_or_stale_feed():
    uni = [Entry(s, s) for s in ("A", "B", "C", "D")]
    with pytest.raises(TargetsDataError):
        miyagi_scan.run_miyagi(universe=uni, downloader=_downloader({"A": history()}),
                               now=NOW_ARMED, pause=0, save=False)
    with pytest.raises(TargetsDataError):
        miyagi_scan.run_miyagi(universe=uni[:1], downloader=_downloader({"A": history()}),
                               now=NOW_ARMED + timedelta(days=10), pause=0, save=False)


def test_open_bar_not_yet_closed_is_dropped():
    uni = [Entry("AAA", "AAA")]
    # now = 15:45 ET on D2: the 15:30 bar ends 16:00 and must not be used
    now = datetime(2026, 12, 1, 15, 45, tzinfo=ET).astimezone(UTC)
    out = miyagi_scan.run_miyagi(universe=uni, downloader=_downloader({"AAA": history()}),
                                 now=now, pause=0, save=False, tfs=["12H"])
    assert out["rows"] == []


# ---------------------------------------------------------------- ATR
def _rth_days(spec, start=date(2026, 11, 2)):
    """spec: list of (high, low, close); one regular-session bar per day."""
    out = []
    for i, (h, l, c) in enumerate(spec):
        d = start + timedelta(days=i)
        out.append(hb(d, 9, 30, (h + l) / 2, h, l, c))
    return out


def _now_after(bars):
    d = bars[-1].ts.astimezone(ET).date() + timedelta(days=1)
    return datetime(d.year, d.month, d.day, 1, 0, tzinfo=ET).astimezone(UTC)


def test_atr_needs_fifteen_sessions():
    bars = _rth_days([(102, 100, 101)] * 14)
    assert miyagi.daily_atr(bars, _now_after(bars)) is None
    bars = _rth_days([(102, 100, 101)] * 15)
    assert miyagi.daily_atr(bars, _now_after(bars)) == pytest.approx(2.0)


def test_atr_uses_gap_from_previous_close():
    spec = [(102, 100, 101)] * 15 + [(110, 108, 109)]      # gap up 7 above prev close 101 -> TR = 9
    bars = _rth_days(spec)
    trs = [2.0] * 14 + [9.0]
    expect = sum(trs[:14]) / 14
    expect = (expect * 13 + trs[14]) / 14
    assert miyagi.daily_atr(bars, _now_after(bars)) == pytest.approx(expect)


def test_atr_ignores_extended_hours_and_the_open_session():
    bars = _rth_days([(102, 100, 101)] * 16)
    # a huge pre-market print on day 10 must not count
    d = date(2026, 11, 2) + timedelta(days=10)
    bars.append(hb(d, 5, 0, 101, 150, 50, 101))
    bars.sort(key=lambda b: b.ts)
    assert miyagi.daily_atr(bars, _now_after(bars)) == pytest.approx(2.0)
    # "now" during the last session (11:00 ET): that session is dropped, 15 remain
    last_day = bars[-1].ts.astimezone(ET).date()
    mid_day = datetime(last_day.year, last_day.month, last_day.day, 11, 0, tzinfo=ET).astimezone(UTC)
    bars2 = [b for b in bars if b.ts <= mid_day]
    assert miyagi.daily_atr(bars2, mid_day) == pytest.approx(2.0)


def test_rows_carry_atr_and_pct_when_history_is_long_enough():
    bars = _rth_days([(102, 100, 101)] * 16) + history()
    bars.sort(key=lambda b: b.ts)
    rows, _ = scan_symbol(bars, NOW_ARMED, tfs=("12H",))
    assert rows and rows[0]["atr"] is not None and rows[0]["atr_pct"] is not None
    rows2, _ = scan_symbol(history(), NOW_ARMED, tfs=("12H",))
    assert "atr" not in rows2[0]
