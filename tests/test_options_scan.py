"""Offline tests for options_scan.py (no network, no yfinance)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import options_scan as op  # noqa: E402


def _rows():
    base = {"bid": None, "ask": None, "last": None, "iv": 0.3}
    out = []
    for dte, exp in ((3, "2026-12-11"), (10, "2026-12-18"), (25, "2027-01-02")):
        for side in "CP":
            for k in (95.0, 100.0, 105.0, 150.0):
                out.append({**base, "exp": exp, "dte": dte, "side": side, "strike": k,
                            "oi": 600.0 if k == 100.0 else 50.0, "vol": 200.0 if side == "C" else 100.0,
                            "bid": 1.0, "ask": 1.1})
    out.append({**base, "exp": "2026-12-11", "dte": 3, "side": "C", "strike": 100.0,
                "oi": None, "vol": None})                      # blank row must not crash
    return out


def test_window_metrics_counts_and_windows_nest():
    m7, m14, m30 = (op.window_metrics(_rows(), 100.0, w) for w in op.WINDOWS)
    assert m7["contracts"] < m14["contracts"] < m30["contracts"]
    assert m7["contracts_missing_oi"] == 1
    assert m7["atm_contracts"] == 7 and m7["contracts_oi_ge_500"] == 2   # 100-strike C and P; the blank-OI row does not count
    # spread uses only the +/-2% band: the 100-strike rows (3 incl. the blank one), all with a usable quote except the blank
    assert m7["spread_contracts"] == 2 and m7["quotes_usable_pct"] == 67
    assert m7["atm_median_spread_pct"] == 9.5


def test_window_gex_handles_blank_rows_and_returns_sign():
    from config import ScannerConfig
    from datetime import date
    g = op.window_gex(_rows(), "TEST", 100.0, date(2026, 12, 8), 30, ScannerConfig())
    assert "error" not in g and g["sign"] in ("positive", "negative", "flat")


def test_pick_tickers_requires_full_continuity_and_latest_daily_bar():
    scan = {
        "panels": {"UP": {"fd": {"D": "u", "W": "u", "M": "u"}},
                   "MIXED": {"fd": {"D": "u", "W": "d", "M": "u"}},
                   "DN": {"fd": {"D": "d", "W": "d", "M": "d"}}},
        "bf_reversals": [
            {"ticker": "UP", "tf": "D", "bars_ago": 0, "direction": "long"},
            {"ticker": "MIXED", "tf": "D", "bars_ago": 0, "direction": "long"},
            {"ticker": "DN", "tf": "D", "bars_ago": 0, "direction": "short"},
            {"ticker": "DN2", "tf": "W", "bars_ago": 0, "direction": "short"},
            {"ticker": "OLD", "tf": "D", "bars_ago": 2, "direction": "long"},
        ],
    }
    assert op.pick_tickers(scan, ["SPY"], 50) == {"DN": "short", "UP": "long", "SPY": "reference"}


def test_build_universe_orders_rule_names_first_and_covers_everything_scanned():
    scan = {
        "panels": {"UP": {"fd": {"D": "u", "W": "u", "M": "u"}}, "REV": {"fd": {"D": "u", "W": "d", "M": "u"}},
                   "OTHER": {"fd": {}}, "SPY": {"fd": {}}},
        "bf_reversals": [
            {"ticker": "UP", "tf": "D", "bars_ago": 0, "direction": "long"},
            {"ticker": "REV", "tf": "D", "bars_ago": 0, "direction": "long"},
        ],
    }
    u = op.build_universe(scan, ["SPY"])
    assert list(u) == ["SPY", "UP", "REV", "OTHER"]
    assert [v["tier"] for v in u.values()] == [0, 1, 2, 3]
    assert u["UP"]["direction"] == "long"
