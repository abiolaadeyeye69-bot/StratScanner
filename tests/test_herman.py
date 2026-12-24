from datetime import date, datetime, timedelta, timezone

import pytest

import herman as hm
from herman import Bar, Candle

UTC = timezone.utc
T0 = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)


def lb(i, o, h, l, c):
    return Bar(T0 + timedelta(minutes=15 * i), o, h, l, c)


def cd(i, o, h, l, c, lo, hi, done=True):
    t = T0 + timedelta(hours=i)
    return Candle(t, t + timedelta(hours=1), o, h, l, c, done, lo, hi)


def test_reversal_helpers():
    prev = Bar(T0, 10, 11, 8, 9)            # red
    cur = Bar(T0, 9, 10, 7, 9.5)            # takes the low, closes back above it
    assert hm.is_bull_rev(prev, cur)
    assert hm.is_bull_sweep(prev, cur)
    green_prev = Bar(T0, 8, 11, 8, 10)
    assert not hm.is_bull_rev(green_prev, cur)      # needs a red previous candle
    assert hm.is_bull_sweep(green_prev, Bar(T0, 9, 10, 7, 8.5))  # a sweep still


def test_bear_helpers():
    prev = Bar(T0, 9, 11, 8, 10)            # green
    cur = Bar(T0, 10, 12, 9, 10.5)          # takes the high, closes back below it
    assert hm.is_bear_rev(prev, cur)
    assert not hm.is_bear_rev(Bar(T0, 10, 11, 8, 9), cur)


def test_c3_strict_and_midpoint():
    before = Bar(T0, 10, 11, 8, 9)
    c2 = Bar(T0, 9, 10, 7, 9.5)             # bullish C2: low 7, high 10
    assert hm.is_bull_rev(before, c2)
    c3_strict = Bar(T0, 9.5, 11, 7.5, 10.5)  # holds 7, closes above 10
    c3_mid = Bar(T0, 9.5, 10, 7.5, 9)        # closes above midpoint 8.5 only
    assert hm.is_bull_exp(c2, c3_strict, True, before)
    assert not hm.is_bull_exp(c2, c3_mid, True, before)
    assert hm.is_bull_exp(c2, c3_mid, False, before)
    assert not hm.is_bull_exp(c2, Bar(T0, 9, 11, 6.5, 10.5), True, before)  # lost the low


def test_cisd_level_run_of_down_bars():
    # newest -> oldest: extreme at index 5; bars 5,4 down; 3 up; bars 2,1 down; 0 up
    lower = [lb(0, 5, 6, 4, 5.5),     # up
             lb(1, 8, 8, 6, 7),       # down
             lb(2, 7, 7, 5, 6),       # down
             lb(3, 6, 8, 6, 7.5),     # up
             lb(4, 7.5, 7.5, 5, 6),   # down
             lb(5, 6, 6, 3, 4)]       # down, extreme
    price, idx = hm.cisd_level(lower, 5, -1)
    # run starts at the extreme bar and ends at the up bar (index 3)
    assert (price, idx) == (7.5, 4) or (price, idx) == (7.5, 4)
    assert price == 7.5 and idx == 4


def test_cisd_skips_wrong_colour_before_run_and_dojis():
    lower = [lb(0, 8, 9, 6, 7),       # down
             lb(1, 7, 7, 7, 7),       # doji
             lb(2, 7, 9, 7, 8),       # up
             lb(3, 8, 8, 5, 6)]       # extreme bar but we start on an up bar below
    lower[3] = lb(3, 6, 8, 4, 7)      # up bar holding the low
    price, idx = hm.cisd_level(lower, 3, -1)
    assert idx == 0 and price == 8    # skipped the up bars, then found the down bar


def _bull_c2_fixture(c2_close_up: bool):
    """C1 red, C2 bullish reversal. Lower bars: a down run then a bounce."""
    lower = [lb(0, 10, 10.2, 8.8, 9),      # C1 member (down)
             lb(1, 9, 9.1, 8.0, 8.2),      # C1 member (down)
             # C2 members
             lb(2, 8.2, 8.3, 6.0, 6.5),    # down, makes the low (ext)
             lb(3, 6.5, 8.5 if c2_close_up else 7.0, 6.4, 8.4 if c2_close_up else 6.9)]
    c1 = cd(0, 10, 10.2, 8.0, 8.2, 0, 2)
    c2 = cd(1, 8.2, 8.5 if c2_close_up else 8.3, 6.0, 8.4 if c2_close_up else 6.9, 2, 4)
    return [cd(-1, 9, 10, 8.5, 9.8, 0, 0), c1, c2], lower


def test_setup_armed_when_c2_closes_below_cisd():
    candles, lower = _bull_c2_fixture(True)
    r = next(x for x in hm.evaluate_candle(candles, lower, 2) if x["dir"] == "bullish")
    assert r["pat"] == "C2"
    assert r["cisd"] == 10            # run of down bars into the low starts at open 10
    assert r["stop"] == 6.0 and r["target"] == 10.2
    assert r["status"] == "armed"     # C2 closed at 8.4, below the level


def test_setup_confirmed_in_c3_and_stop_failure():
    candles, lower = _bull_c2_fixture(True)
    lower += [lb(4, 8.4, 10.3, 8.3, 10.1)]            # C3 bar closes above 10
    candles.append(cd(2, 8.4, 10.3, 8.3, 10.1, 4, 5, done=False))
    r = next(x for x in hm.evaluate_candle(candles, lower, 2) if x["dir"] == "bullish")
    assert r["status"] == "confirmed" and r["confirmed_on"] == "C3"
    assert r["entry"] == 10.1 and r["stop"] == 6.0

    candles2, lower2 = _bull_c2_fixture(True)
    lower2 += [lb(4, 8.4, 8.6, 5.9, 8.0)]             # C3 trades through the stop first
    candles2.append(cd(2, 8.4, 8.6, 5.9, 8.0, 4, 5, done=False))
    r2 = next(x for x in hm.evaluate_candle(candles2, lower2, 2) if x["dir"] == "bullish")
    assert r2["status"] == "failed"


def test_unconfirmed_expires_when_c3_closes():
    candles, lower = _bull_c2_fixture(True)
    lower += [lb(4, 8.4, 9.0, 8.3, 8.8)]
    candles.append(cd(2, 8.4, 9.0, 8.3, 8.8, 4, 5, done=True))
    r = next(x for x in hm.evaluate_candle(candles, lower, 2) if x["dir"] == "bullish")
    assert r["status"] == "expired"


def _confirmed_on_c2():
    lower = [lb(0, 8, 8.1, 7, 7),          # down: run start, open 8
             lb(1, 7, 7.1, 5, 5.5),        # down, the C2 low
             lb(2, 5.5, 9, 5.4, 8.8)]      # up, closes above 8
    c1 = cd(0, 9, 9.5, 7.8, 8.0, 0, 0)     # red C1
    c2 = cd(1, 8, 9, 5, 8.8, 0, 3)
    return [cd(-1, 9, 10, 8.5, 9.8, 0, 0), c1, c2], lower


def test_confirmed_on_c2_close():
    candles, lower = _confirmed_on_c2()
    r = next(x for x in hm.evaluate_candle(candles, lower, 2) if x["dir"] == "bullish")
    assert r["cisd"] == 8 and r["stop"] == 5 and r["target"] == 9.5
    assert r["status"] == "confirmed" and r["confirmed_on"] == "C2"
    assert r["entry"] == 8.8 and r["rr"] == pytest.approx(0.18, abs=0.01)


def test_confirmed_setup_invalidated_by_stop():
    candles, lower = _confirmed_on_c2()
    lower.append(lb(3, 8.8, 8.9, 4.9, 6))                  # C3 trades through the stop
    candles.append(cd(2, 8.8, 8.9, 4.9, 6, 3, 4, done=False))
    r = next(x for x in hm.evaluate_candle(candles, lower, 2) if x["dir"] == "bullish")
    assert r["status"] == "invalidated"


def test_smt_and_psp():
    x0 = Bar(T0, 10, 12, 9, 11); x1 = Bar(T0, 10, 11, 9, 10); x2 = Bar(T0, 9, 10, 8, 9)
    i0 = Bar(T0, 10, 10.8, 9, 10); i1 = Bar(T0, 10, 11, 9, 10); i2 = Bar(T0, 9, 10, 8, 9)
    assert hm.smt_vs(False, x0, x1, x2, i0, i1, i2)       # symbol new high, index did not
    assert not hm.smt_vs(False, x1, x1, x2, i1, i1, i2)


def test_weekly_and_intraday_builders():
    base = datetime(2026, 1, 5, 5, 0, tzinfo=UTC)            # Mon 00:00 ET
    daily = [Bar(base + timedelta(days=i), 10 + i, 11 + i, 9 + i, 10.5 + i) for i in range(5)]
    wk = hm.build_weekly_candles(daily, [], datetime(2026, 1, 7, 18, 0, tzinfo=UTC))
    assert len(wk) == 1 and wk[0].o == 10 and wk[0].h == 15 and wk[0].l == 9 and wk[0].c == 14.5
    assert not wk[0].done                                   # Wednesday: still forming
    wk2 = hm.build_weekly_candles(daily, [], datetime(2026, 1, 9, 22, 0, tzinfo=UTC))
    assert wk2[0].done

    start = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)         # 09:30 ET
    m15 = [Bar(start + timedelta(minutes=15 * i), 1, 2, 0.5, 1.5) for i in range(26)]
    c60 = hm.build_intraday_candles(m15, "60", datetime(2026, 1, 6, 0, 0, tzinfo=UTC))
    assert len(c60) == 7 and all(c.done for c in c60)
    assert (c60[-1].hi - c60[-1].lo) == 2                    # the half-hour candle
    h60 = [Bar(start + timedelta(minutes=60 * i), 1, 2, 0.5, 1.5) for i in range(7)]
    c4 = hm.build_intraday_candles(h60, "4H", datetime(2026, 1, 6, 0, 0, tzinfo=UTC))
    assert len(c4) == 2 and (c4[0].hi - c4[0].lo) == 4 and (c4[1].hi - c4[1].lo) == 3


def test_forming_weekly_candle_is_evaluated_and_provisional():
    # prior week red, this week (still open) sweeps its low and is back inside
    prev = Candle(T0, T0 + timedelta(days=7), 10, 11, 8, 9, True, 8, 11)
    cur = Candle(T0 + timedelta(days=7), T0 + timedelta(days=14), 9, 10, 7, 9.5, False, 7, 10)
    rows = hm.scan_symbol([prev, cur], [], "W")
    assert len(rows) == 1
    r = rows[0]
    assert r["forming"] is True and r["age"] == 0 and r["pat"] == "C2"
    assert r["status"] == "forming" and r["cisd_status"] in ("no_data", "no_level", "armed", "confirmed")


def test_forming_ignored_on_other_timeframes_and_when_closed():
    prev = Candle(T0, T0 + timedelta(hours=1), 10, 11, 8, 9, True, 8, 11)
    cur = Candle(T0 + timedelta(hours=1), T0 + timedelta(hours=2), 9, 10, 7, 9.5, False, 7, 10)
    assert hm.scan_symbol([prev, cur], [], "D") == []
    assert hm.scan_symbol([prev, cur], [], "60") == []
    closed = Candle(cur.t, cur.end, 9, 10, 7, 9.5, True, 7, 10)
    rows = hm.scan_symbol([prev, closed], [], "W")
    assert rows and not rows[0].get("forming")
