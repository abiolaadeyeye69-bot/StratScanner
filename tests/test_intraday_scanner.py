from datetime import datetime
from zoneinfo import ZoneInfo

import intraday_scanner as isc

ET = ZoneInfo("America/New_York")


def _bar(h, m):
    return isc.Bar60(timestamp=datetime(2026, 11, 13, h, m, tzinfo=ET),
                     open=1, high=2, low=0.5, close=1.5, volume=1)


BARS = [_bar(9, 30), _bar(10, 0), _bar(10, 30)]


def _kept(h, m):
    now = datetime(2026, 11, 13, h, m, tzinfo=ET)
    return [b.timestamp.strftime("%H:%M") for b in isc.drop_forming_bars(BARS, now)]


def test_brand_new_bar_is_dropped():
    # Real incident: scan ran 10:31, the 10:30 bar was one minute old.
    assert _kept(10, 31) == ["09:30", "10:00"]


def test_on_time_run_keeps_provisional_bar():
    # :55 run: the 10:30 bar is 25 minutes in, kept (flagged provisional in the alert)
    assert _kept(10, 55) == ["09:30", "10:00", "10:30"]


def test_bar_under_20_minutes_is_dropped():
    assert _kept(10, 49) == ["09:30", "10:00"]


def test_complete_bar_is_kept():
    assert _kept(11, 2) == ["09:30", "10:00", "10:30"]


def test_alert_flags_forming_bar():
    hit = isc.PatternHit(symbol="SPY", pattern="inside_bar", direction="neutral",
                         combo="2d-1", close=600.0, bar_time=datetime(2026, 11, 13, 10, 30, tzinfo=ET), bar_type="1")
    base = {"simultaneous": [], "individual": [hit], "overview": [],
            "latest_bar": datetime(2026, 11, 13, 10, 30, tzinfo=ET)}
    forming = isc.format_alert(dict(base, scan_time=datetime(2026, 11, 13, 10, 56, tzinfo=ET)))[0]
    assert "still forming, closes 11:00" in forming
    done = isc.format_alert(dict(base, scan_time=datetime(2026, 11, 13, 11, 2, tzinfo=ET)))[0]
    assert "still forming" not in done


def test_retry_refetches_missing_index(monkeypatch):
    calls = []

    def fake_fetch(symbols, days=5):
        calls.append(list(symbols))
        if len(symbols) > 1:                      # batch: QQQ dropped ('database is locked')
            return {s: [_bar(10, 0)] for s in symbols if s != "QQQ"}
        return {symbols[0]: [_bar(10, 0)]}

    monkeypatch.setattr(isc, "fetch_bars", fake_fetch)
    monkeypatch.setattr(isc, "FETCH_RETRY_SLEEP", 0)
    out = isc.fetch_bars_with_retry(["SPY", "QQQ", "DIA", "IWM"])
    assert set(out) == {"SPY", "QQQ", "DIA", "IWM"}
    assert calls[1] == ["QQQ"]


def test_retry_gives_up_after_limit(monkeypatch):
    monkeypatch.setattr(isc, "fetch_bars", lambda symbols, days=5: {s: [_bar(10, 0)] for s in symbols if s != "QQQ"})
    monkeypatch.setattr(isc, "FETCH_RETRY_SLEEP", 0)
    out = isc.fetch_bars_with_retry(["SPY", "QQQ", "DIA", "IWM"])
    assert not out.get("QQQ") and out["SPY"]


def test_alert_warns_when_index_missing():
    hit = isc.PatternHit(symbol="SPY", pattern="inside_bar", direction="neutral",
                         combo="2d-1", close=600.0, bar_time=datetime(2026, 11, 13, 10, 30, tzinfo=ET), bar_type="1")
    msg = isc.format_alert({"simultaneous": [], "individual": [hit], "overview": [], "missing": ["QQQ"],
                            "latest_bar": datetime(2026, 11, 13, 10, 30, tzinfo=ET),
                            "scan_time": datetime(2026, 11, 13, 11, 2, tzinfo=ET)})[0]
    assert "No data for QQQ" in msg and "3 of 4" in msg


# ---------------------------------------------------------------------------
# Extra simultaneous-break groups (TECH, DOW & SECTORS)
# ---------------------------------------------------------------------------
from datetime import timedelta


def _series(kind, base=100.0, n=6, start=(9, 30)):
    """Synthetic 30-min bars ending on a clean bar. kind: 'f2d' (failed 2 down,
    bullish), 'up' (rising 2u), or 'flat' (no pattern: alternating 3-bar swings)."""
    t0 = datetime(2026, 11, 16, *start, tzinfo=ET)
    bars = []
    for i in range(n):
        ts = t0 + timedelta(minutes=30 * i)
        if kind == "up":
            o, h, lo, c = base + i, base + i + 1.2, base + i - 0.2, base + i + 1.0
        elif kind == "f2d":
            if i < n - 1:       # wide-ish prior bars
                o, h, lo, c = base, base + 2, base - 2, base + 1
            else:               # breaks prior low, closes back inside prior range
                o, h, lo, c = base + 1, base + 1.5, base - 2.5, base + 0.5
        else:
            o, h, lo, c = base, base + (2 if i % 2 else 1), base - (1 if i % 2 else 2), base + 0.1
        bars.append(isc.Bar60(timestamp=ts, open=o, high=h, low=lo, close=c, volume=1))
    return bars


def _all(kinds):
    return {s: _series(kinds.get(s, "up")) for s in isc.ALL_SYMBOLS}


def _tech(result):
    return next(g for g in result["groups"] if g["slug"] == "tech")


def _dow(result):
    return next(g for g in result["groups"] if g["slug"] == "dow")


def test_groups_cover_requested_symbols():
    by = {g["slug"]: g["symbols"] for g in isc.GROUPS}
    assert by["tech"] == ["XLK", "SMH", "QQQ"]
    assert by["dow"] == ["DIA", "XLV", "XLY", "XLF"]
    assert set(isc.ALL_SYMBOLS) == {"SPY", "QQQ", "DIA", "IWM", "XLK", "SMH", "XLV", "XLY", "XLF"}


def test_tech_group_detects_simultaneous_break():
    r = isc.scan_all(_all({"XLK": "f2d", "SMH": "f2d"}))
    pats = {(s["pattern"], s["direction"], s["count"]) for s in _tech(r)["simultaneous"]}
    assert ("failed_2", "bullish", 2) in pats
    # XLK/SMH are not index members: the index group must not see them
    assert all(h.symbol in isc.INDEXES for s in r["simultaneous"] for h in s["hits"])
    assert all(h.symbol in isc.INDEXES for h in r["individual"])


def test_single_member_is_not_a_simultaneous_break():
    r = isc.scan_all(_all({"XLK": "f2d"}))
    assert not [s for s in _tech(r)["simultaneous"] if s["pattern"] == "failed_2"]


def test_shared_symbol_counts_in_both_groups():
    # QQQ + SMH fail together (tech); QQQ + SPY fail together (index)
    r = isc.scan_all(_all({"QQQ": "f2d", "SMH": "f2d", "SPY": "f2d"}))
    assert any(s["pattern"] == "failed_2" for s in _tech(r)["simultaneous"])
    assert any(s["pattern"] == "failed_2" for s in r["simultaneous"])


def test_hits_on_different_bars_are_not_paired():
    data = _all({"XLV": "f2d", "XLY": "f2d"})
    data["XLY"] = data["XLY"][:-1] + [data["XLY"][-1]]  # same
    # lag XLY by one bar: drop its newest bar and re-pattern the previous one
    lagged = _series("f2d", n=5)
    data["XLY"] = lagged
    r = isc.scan_all(data)
    assert not [s for s in _dow(r)["simultaneous"] if s["pattern"] == "failed_2"]


def test_group_dedup_is_namespaced_and_allows_third_member():
    r = isc.scan_all(_all({"XLV": "f2d", "XLY": "f2d"}))
    sent = {}
    first = isc._filter_new(r, sent)
    assert [s for s in _dow(first)["simultaneous"] if s["pattern"] == "failed_2"]
    isc._record_sent(first, sent)
    again = isc._filter_new(r, sent)
    assert not [s for s in _dow(again)["simultaneous"] if s["pattern"] == "failed_2"]
    # QQQ's tech-group key must not collide with the index-group key
    h = _tech(r)["overview"][0]
    assert isc._group_sent_key("tech", isc.PatternHit(
        symbol="QQQ", bar_time=h.bar_time, pattern="failed_2", direction="bullish",
        bar_type="F2d", combo="x", close=1)) != isc._sent_key(isc.PatternHit(
        symbol="QQQ", bar_time=h.bar_time, pattern="failed_2", direction="bullish",
        bar_type="F2d", combo="x", close=1))
    # a third member joining the same bar re-sends the full set
    r3 = isc.scan_all(_all({"XLV": "f2d", "XLY": "f2d", "XLF": "f2d"}))
    upd = isc._filter_new(r3, sent)
    f2 = [s for s in _dow(upd)["simultaneous"] if s["pattern"] == "failed_2"]
    assert f2 and f2[0]["count"] == 3


def test_alert_has_group_section_with_index_status():
    r = isc.scan_all(_all({"XLK": "f2d", "SMH": "f2d"}))
    r["scan_time"] = datetime(2026, 11, 16, 12, 56, tzinfo=ET)
    r["missing"] = []
    msgs = isc.format_alert(isc._filter_new(r, {}))
    text = "".join(msgs)
    assert "INDEX STATUS" in text                         # index block still present
    assert "TECH SIMULTANEOUS BREAKS" in text and "XLK" in text and "SMH" in text
    assert "DOW &amp; SECTORS SIMULTANEOUS BREAKS" not in text   # nothing there
    assert all(len(m) <= isc.MAX_LEN for m in msgs)


def test_alert_flags_missing_group_member():
    r = isc.scan_all({**_all({"XLK": "f2d", "SMH": "f2d"}), "QQQ": []})
    r["scan_time"] = datetime(2026, 11, 16, 12, 56, tzinfo=ET)
    r["missing"] = ["QQQ"]
    text = "".join(isc.format_alert(isc._filter_new(r, {})))
    assert "No data for QQQ" in text


def test_footer_lists_quiet_groups_only():
    r = isc.scan_all(_all({"XLK": "f2d", "SMH": "f2d"}))     # TECH breaks, DOW is quiet
    r["scan_time"] = datetime(2026, 11, 16, 12, 56, tzinfo=ET)
    r["missing"] = []
    text = "".join(isc.format_alert(isc._filter_new(r, {})))
    assert "DOW &amp; SECTORS: no new simultaneous break" in text
    assert "TECH: no new simultaneous break" not in text      # TECH already has its section
    assert "DIA 2u" in text and "XLF 2u" in text              # current bar per member


def test_footer_present_when_only_index_alert_goes_out():
    r = isc.scan_all(_all({"SPY": "f2d", "QQQ": "f2d"}))
    r["scan_time"] = datetime(2026, 11, 16, 12, 56, tzinfo=ET)
    r["missing"] = []
    f = isc._filter_new(r, {})
    f["groups"] = [dict(g, simultaneous=[]) for g in f["groups"]]   # no group break
    text = "".join(isc.format_alert(f))
    assert "TECH: no new simultaneous break" in text and "DOW &amp; SECTORS: no new simultaneous break" in text


def test_no_alert_means_no_footer():
    r = isc.scan_all(_all({}))
    r["scan_time"] = datetime(2026, 11, 16, 12, 56, tzinfo=ET)
    assert isc.format_alert(isc._filter_new(r, {})) == []
