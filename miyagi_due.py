"""Decide whether a Miyagi scan is due.

GitHub's cron is best-effort: slots arrive late, out of order, or not at all.
So the workflow fires often through the after-close windows and asks this
script first. A scan is due when the published result is older than the most
recent checkpoint:

    16:20 ET  after the regular close (score the session)
    20:20 ET  after the extended-hours close (the day's last 12H/6H candle)

on weekdays. A run that is not due exits in seconds. Weekends fall out of the
same rule: Friday 20:20 is the last checkpoint, so a Friday scan that never
happened still gets made up on Saturday.

    python miyagi_due.py [path]      # prints due=true|false, writes $GITHUB_OUTPUT
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
CHECKPOINTS = [(16, 20), (20, 20)]          # ET, weekdays
RESULT = Path("results/latest_miyagi.json")


def last_checkpoint(now: datetime) -> datetime:
    """Most recent weekday checkpoint at or before `now` (UTC-aware result)."""
    now_et = now.astimezone(ET)
    for back in range(0, 8):
        day = (now_et - timedelta(days=back)).date()
        if day.weekday() >= 5:
            continue
        for hh, mm in sorted(CHECKPOINTS, reverse=True):
            cp = datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET)
            if cp <= now_et:
                return cp.astimezone(timezone.utc)
    raise RuntimeError("no checkpoint found")


def published_at(path: Path) -> Optional[datetime]:
    try:
        ts = json.loads(path.read_text())["timestamp"]
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def is_due(published: Optional[datetime], now: datetime) -> bool:
    return published is None or published < last_checkpoint(now)


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else RESULT
    now = datetime.fromisoformat(os.environ["MIYAGI_NOW"]) if os.environ.get("MIYAGI_NOW") \
        else datetime.now(timezone.utc)
    pub = published_at(path)
    due = is_due(pub, now)
    print(f"now={now.isoformat()} published={pub.isoformat() if pub else None} "
          f"checkpoint={last_checkpoint(now).isoformat()} due={str(due).lower()}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"due={str(due).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
