from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import miyagi_due as M

ET = ZoneInfo("America/New_York")


def et(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=ET).astimezone(timezone.utc)


def test_checkpoint_between_close_and_extended_close():
    now = et(2026, 12, 7, 20, 0)                       # Mon 20:00 ET
    assert M.last_checkpoint(now) == et(2026, 12, 7, 16, 20)


def test_checkpoint_after_extended_close():
    assert M.last_checkpoint(et(2026, 12, 7, 20, 25)) == et(2026, 12, 7, 20, 20)


def test_checkpoint_before_first_of_the_day_is_yesterdays_last():
    assert M.last_checkpoint(et(2026, 12, 8, 9, 0)) == et(2026, 12, 7, 20, 20)


def test_weekend_and_monday_morning_use_friday_evening():
    fri = et(2026, 12, 4, 20, 20)
    assert M.last_checkpoint(et(2026, 12, 5, 10, 0)) == fri      # Sat
    assert M.last_checkpoint(et(2026, 12, 6, 23, 0)) == fri      # Sun
    assert M.last_checkpoint(et(2026, 12, 7, 9, 0)) == fri       # Mon morning


def test_due_logic():
    now = et(2026, 12, 7, 20, 30)
    assert M.is_due(None, now)
    assert M.is_due(et(2026, 12, 7, 16, 40), now)                # older than 20:20
    assert not M.is_due(et(2026, 12, 7, 20, 22), now)
    assert not M.is_due(et(2026, 12, 7, 20, 53), now)
    # Friday scan missed, Saturday makes it up
    assert M.is_due(et(2026, 12, 4, 17, 0), et(2026, 12, 5, 3, 0))
    assert not M.is_due(et(2026, 12, 4, 20, 40), et(2026, 12, 5, 3, 0))


def test_dst_summer_checkpoints_follow_et():
    now = et(2026, 7, 8, 20, 25)                                  # EDT
    assert M.last_checkpoint(now) == et(2026, 7, 8, 20, 20)
    assert M.last_checkpoint(now).hour == 0                       # 00:20 UTC (EDT = UTC-4)


def test_published_at_reads_the_feed(tmp_path):
    p = tmp_path / "f.json"
    p.write_text('{"timestamp":"2026-12-08T01:53:21+00:00"}')
    assert M.published_at(p) == datetime(2026, 12, 8, 1, 53, 21, tzinfo=timezone.utc)
    assert M.published_at(tmp_path / "missing.json") is None
    p.write_text("not json")
    assert M.published_at(p) is None
