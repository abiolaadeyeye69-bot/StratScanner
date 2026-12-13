from datetime import date, timedelta

import pytest

from scanner import liquidity_stats, stock_dollar_volume
from timeframes import DailyBar


def bars(n, close=100.0, volume=1000.0):
    return [DailyBar(dt=date(2026, 1, 1) + timedelta(days=i), open=close,
                     high=close + 1, low=close - 1, close=close, volume=volume)
            for i in range(n)]


def test_atr_and_dollar_volume():
    out = liquidity_stats(bars(30), stock_dollar_volume)
    assert out["atr"] == pytest.approx(2.0)
    assert out["atrp"] == pytest.approx(2.0)
    assert out["adv"] == 100_000


def test_short_history_omits_atr():
    out = liquidity_stats(bars(14), stock_dollar_volume)
    assert "atr" not in out and "atrp" not in out
    assert out["adv"] == 100_000


def test_crypto_volume_is_already_dollars():
    assert liquidity_stats(bars(20), lambda b: b.volume)["adv"] == 1000


def test_zero_volume_omits_adv():
    assert "adv" not in liquidity_stats(bars(20, volume=0), stock_dollar_volume)
