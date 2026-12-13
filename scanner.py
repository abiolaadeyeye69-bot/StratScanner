"""
Scanner Orchestration — main loop that ties everything together.

This is the entry point.  It:
1. Loads configuration from environment / defaults
2. Fetches market data via Polygon.io
3. Derives the stock universe
4. Scans all tickers across all enabled timeframes
5. Generates market/sector summary
6. Sends email alerts
7. Writes results to disk (JSON)

Can be run as a one-shot (python scanner.py) or on a cron/Railway schedule.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

from config import ScannerConfig
from data import DataManager
from signals import (
    TickerScanResult,
    MarketSummary,
    scan_ticker,
    compute_market_summary,
    format_signal_line,
    format_domino_line,
    format_panel,
)
from sfp import (
    TickerSFPResult,
    scan_ticker_sfp,
    format_sfp_line,
)
from broadening_formation import (
    TickerMagnitudeResult,
    scan_ticker_bf,
    format_bf_signal_line,
    format_bf_active_line,
    format_bf_reversal_line,
)
from sector_universe import get_sector_universe
from sector_rotation import (
    RotationResult,
    compute_sector_rotation,
    leaders,
    laggards,
    format_rotation_line,
    format_period_label,
)
from alerts import send_alert_email
from gex import GexSummary, compute_gex_summary
from strat_engine import format_combo

# =========================================================================
# LOGGING SETUP
# =========================================================================

def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the scanner."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# =========================================================================
# CONFIG FROM ENVIRONMENT
# =========================================================================

def load_config() -> ScannerConfig:
    """Load scanner config, overriding defaults from environment variables."""
    config = ScannerConfig()

    # API key
    config.polygon_api_key = os.environ.get("POLYGON_API_KEY", "")

    # SMTP
    config.smtp_email = os.environ.get("SMTP_EMAIL", "")
    config.smtp_password = os.environ.get("SMTP_PASSWORD", "")

    # Recipients (comma-separated)
    recipients_str = os.environ.get("ALERT_RECIPIENTS", "")
    if recipients_str:
        config.alert_recipients = [
            r.strip() for r in recipients_str.split(",") if r.strip()
        ]

    # Timeframes (comma-separated, default M,W,D)
    tf_str = os.environ.get("ENABLED_TIMEFRAMES", "")
    if tf_str:
        config.enabled_timeframes = [
            t.strip() for t in tf_str.split(",") if t.strip()
        ]

    # Universe size
    universe_str = os.environ.get("UNIVERSE_SIZE", "")
    if universe_str:
        try:
            config.universe_size = int(universe_str)
        except ValueError:
            pass

    # Crypto scan
    crypto_size = os.environ.get("CRYPTO_UNIVERSE_SIZE", "")
    if crypto_size:
        try:
            config.crypto_universe_size = int(crypto_size)
        except ValueError:
            pass
    extra = os.environ.get("CRYPTO_EXTRA_SYMBOLS", "")
    if extra:
        config.crypto_extra_symbols = [
            x.strip().upper() for x in extra.split(",") if x.strip()
        ]

    return config


# =========================================================================
# RESULT SERIALIZATION
# =========================================================================

def serialize_results(
    scan_results: list[TickerScanResult],
    market_summaries: list[MarketSummary],
    config: ScannerConfig,
    scan_date: date,
    sfp_results: Optional[list[TickerSFPResult]] = None,
    bf_results: Optional[list[TickerMagnitudeResult]] = None,
    rotation_result: Optional[RotationResult] = None,
    gex_summary: Optional[GexSummary] = None,
    all_panels: Optional[dict[str, dict]] = None,
    market_breadth: Optional[dict] = None,
    etf_holdings: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Serialize scan results to a JSON-compatible dict.

    `extra` adds top-level keys (used by the crypto scan for asset_class
    and per-coin metadata); stock output is unchanged when it is None.
    """
    sfp_results = sfp_results or []
    bf_results = bf_results or []
    all_sfp_signals = [s for r in sfp_results for s in r.signals]
    all_bf_signals = [s for r in bf_results for s in r.signals]
    all_bf_active_long = [s for r in bf_results for s in r.active_long]
    all_bf_active_short = [s for r in bf_results for s in r.active_short]
    all_bf_reversals = [s for r in bf_results for s in r.reversals]

    rotation_json = None
    if rotation_result is not None:
        rotation_json = {
            "as_of_date": (
                rotation_result.as_of_date.isoformat()
                if rotation_result.as_of_date else None
            ),
            "periods": rotation_result.periods,
            "skipped_tickers": rotation_result.skipped_tickers,
            "entries": [
                {
                    "ticker": e.ticker,
                    "label": e.label,
                    "category": e.category,
                    "parent": e.parent,
                    "returns": e.returns,
                    "ranks": e.ranks,
                    "composite_rank": e.composite_rank,
                    "last_close": e.last_close,
                }
                for e in rotation_result.entries
            ],
        }

    gex_json = None
    if gex_summary is not None:
        gex_json = {
            "as_of_date": gex_summary.as_of_date.isoformat(),
            "skipped_tickers": gex_summary.skipped_tickers,
            "results": [
                {
                    "ticker": r.ticker,
                    "spot": r.spot,
                    "error": r.error,
                    "net_gex": r.net_gex,
                    "call_gex": r.call_gex,
                    "put_gex": r.put_gex,
                    "call_oi_total": r.call_oi_total,
                    "put_oi_total": r.put_oi_total,
                    "zero_gamma": r.zero_gamma,
                    "call_wall": r.call_wall,
                    "put_wall": r.put_wall,
                    "contracts_used": r.contracts_used,
                    "by_strike": [
                        {
                            "strike": s.strike,
                            "call_gex": s.call_gex,
                            "put_gex": s.put_gex,
                            "net_gex": s.net_gex,
                            "call_oi": s.call_oi,
                            "put_oi": s.put_oi,
                        }
                        for s in r.by_strike
                    ],
                    "by_expiry": [
                        {
                            "expiry": e.expiry.isoformat(),
                            "dte": e.dte,
                            "bucket": e.bucket,
                            "net_gex": e.net_gex,
                            "gross_gex": e.gross_gex,
                            "pct_of_total": e.pct_of_total,
                        }
                        for e in r.by_expiry
                    ],
                    "heatmap": [
                        {
                            "strike": h.strike,
                            "expiry": h.expiry.isoformat(),
                            "dte": h.dte,
                            "net_gex": h.net_gex,
                        }
                        for h in r.heatmap
                    ],
                    "price_profile": [
                        {"spot": p.spot, "net_gex": p.net_gex}
                        for p in r.price_profile
                    ],
                }
                for r in gex_summary.results
            ],
        }

    out = {
        "scan_date": scan_date.isoformat(),
        "timestamp": datetime.now().isoformat(),
        "config": {
            "timeframes": config.enabled_timeframes,
            "universe_size": config.universe_size,
            "sfp_timeframes": config.sfp_timeframes if config.sfp_enabled else [],
            "bf_timeframes": config.bf_timeframes if config.bf_enabled else [],
        },
        "summary": {
            "tickers_scanned": len(scan_results),
            "total_signals": sum(len(r.signals) for r in scan_results),
            "total_dominos": sum(1 for r in scan_results if r.domino),
            "bullish_signals": sum(
                1 for r in scan_results
                for s in r.signals if s.direction == "bullish"
            ),
            "bearish_signals": sum(
                1 for r in scan_results
                for s in r.signals if s.direction == "bearish"
            ),
            "neutral_signals": sum(
                1 for r in scan_results
                for s in r.signals if s.direction == "neutral"
            ),
            "total_sfp_signals": len(all_sfp_signals),
            "sfp_formed": sum(1 for s in all_sfp_signals if s.stage == "formed"),
            "sfp_confirmed": sum(1 for s in all_sfp_signals if s.stage == "confirmed"),
            "total_bf_signals": len(all_bf_signals),
            "bf_reclaimed": sum(1 for s in all_bf_signals if s.stage == "reclaimed"),
            "bf_target_hit": sum(1 for s in all_bf_signals if s.stage == "target_hit"),
            "bf_active_long": len(all_bf_active_long),
            "bf_active_short": len(all_bf_active_short),
            "bf_reversals": len(all_bf_reversals),
            "sector_rotation_tracked": (
                len(rotation_result.entries) if rotation_result else 0
            ),
            "sector_rotation_skipped": (
                len(rotation_result.skipped_tickers) if rotation_result else 0
            ),
            "gex_tracked": (
                sum(1 for r in gex_summary.results if r.error is None)
                if gex_summary else 0
            ),
            "gex_failed": (
                sum(1 for r in gex_summary.results if r.error is not None)
                if gex_summary else 0
            ),
        },
        "market": [
            {
                "ticker": ms.ticker,
                "panel": ms.panel_state,
                "ftfc_up": ms.ftfc_up,
                "ftfc_down": ms.ftfc_down,
                "signals": [
                    {
                        "combo": s.combo,
                        "direction": s.direction,
                        "signal_type": s.signal_type,
                    }
                    for s in ms.signals
                ],
            }
            for ms in market_summaries
        ],
        "signals": [
            {
                "ticker": s.ticker,
                "tf": s.tf,
                "direction": s.direction,
                "signal_type": s.signal_type,
                "pattern_tag": s.pattern_tag,
                "combo": s.combo,
                "trigger": s.trigger_level,
                "stop": s.stop_level,
                "mag": s.mag_level,
                "exh": s.exh_level,
                "hammer": s.is_hammer,
                "shooter": s.is_shooter,
                "ftfc": s.ftfc_aligned,
                "in_force": s.in_force,
                "c1_f2": s.c1_was_f2,
            }
            for r in scan_results
            for s in r.signals
        ],
        "dominos": [
            {
                "ticker": r.domino.ticker,
                "count": r.domino.count,
                "tfs": r.domino.inside_tfs,
                "patterns": r.domino.tf_patterns,
            }
            for r in scan_results
            if r.domino
        ],
        "market_breadth": market_breadth,
        "panels": all_panels if all_panels is not None else {
            r.ticker: r.panel_state
            for r in scan_results
            if r.panel_state
        },
        "sfp_signals": [
            {
                "ticker": s.ticker,
                "tf": s.tf,
                "direction": s.direction,
                "stage": s.stage,
                "date": s.dt.isoformat(),
                "swing_price": s.swing_price,
                "swing_date": s.swing_date.isoformat(),
                "oppos_price": s.oppos_price,
                "oppos_date": s.oppos_date.isoformat(),
                "sfp_extreme": s.sfp_extreme,
            }
            for s in all_sfp_signals
        ],
        "bf_signals": [
            {
                "ticker": s.ticker,
                "tf": s.tf,
                "direction": s.direction,
                "stage": s.stage,
                "date": s.dt.isoformat(),
                "level": s.level,
                "swing_date": s.swing_date.isoformat(),
                "target": s.target,
                "target_date": s.target_date.isoformat(),
            }
            for s in all_bf_signals
        ],
        "bf_active": {
            "long": [
                {
                    "ticker": s.ticker,
                    "tf": s.tf,
                    "level": s.level,
                    "swing_date": s.swing_date.isoformat(),
                    "target": s.target,
                    "target_date": s.target_date.isoformat(),
                    "magnitude": s.magnitude,
                    "expected_move": s.expected_move,
                    "risk": s.risk,
                }
                for s in all_bf_active_long
            ],
            "short": [
                {
                    "ticker": s.ticker,
                    "tf": s.tf,
                    "level": s.level,
                    "swing_date": s.swing_date.isoformat(),
                    "target": s.target,
                    "target_date": s.target_date.isoformat(),
                    "magnitude": s.magnitude,
                    "expected_move": s.expected_move,
                    "risk": s.risk,
                }
                for s in all_bf_active_short
            ],
        },
        "bf_reversals": [
            {
                "ticker": r.ticker,
                "tf": r.tf,
                "direction": r.direction,
                "patterns": r.patterns,
                "entry": r.entry,
                "date": r.dt.isoformat(),
                "bars_ago": r.bars_ago,
                "level": r.level,
                "swing_date": r.swing_date.isoformat(),
                "target": r.target,
                "target_date": r.target_date.isoformat(),
                "close": r.close,
                "bar_extreme": r.bar_extreme,
                "magnitude": r.magnitude,
                "expected_move": r.expected_move,
                "risk": r.risk,
            }
            for r in all_bf_reversals
        ],
        "sector_rotation": rotation_json,
        "gex": gex_json,
        "etf_holdings": etf_holdings,
    }
    if extra:
        out.update(extra)
    return out


def save_results(results_dict: dict, output_dir: Path) -> Path:
    """Save results to a JSON file with date-stamped name."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scan_date = results_dict["scan_date"]
    path = output_dir / f"scan_{scan_date}.json"
    with open(path, "w") as f:
        json.dump(results_dict, f, indent=2, default=str)
    return path


# =========================================================================
# PER-TICKER SCAN LOOP (shared by the stock and crypto pipelines)
# =========================================================================

@dataclass
class UniverseScan:
    """Everything the per-ticker loop produces."""
    scan_results: list
    sfp_results: list
    bf_results: list
    etf_results: dict
    all_panels: dict
    above_open: int
    below_open: int
    errors: int


def _round_stock_price(x: float) -> float:
    return round(x, 2)


def round_crypto_price(x: float) -> float:
    """Keep 6 significant digits. round(x, 2) turns SHIB / PEPE / BONK
    (fractions of a cent) into 0.0, which would break the dashboard."""
    return float(f"{x:.6g}")


def liquidity_stats(bars: list, dollar_volume_fn: Callable,
                    atr_len: int = 14, dvol_len: int = 20) -> dict:
    """Daily ATR (Wilder) and average dollar volume for a ticker's panel.

    ATR % is volatility relative to price; average dollar volume is the
    liquidity measure (same idea as the universe ranking). A key is left
    out when there is not enough history, rather than published as 0.
    """
    out: dict = {}
    if len(bars) > atr_len:
        trs = [max(b.high - b.low, abs(b.high - a.close), abs(b.low - a.close))
               for a, b in zip(bars, bars[1:])]
        atr = sum(trs[:atr_len]) / atr_len
        for tr in trs[atr_len:]:
            atr = (atr * (atr_len - 1) + tr) / atr_len
        last = bars[-1].close
        if last > 0 and math.isfinite(atr):
            out["atr"] = float(f"{atr:.4g}")
            out["atrp"] = round(atr / last * 100, 2)
    recent = bars[-dvol_len:]
    if recent:
        dvol = sum(dollar_volume_fn(b) for b in recent) / len(recent)
        if math.isfinite(dvol) and dvol > 0:
            out["adv"] = round(dvol)
    return out


def stock_dollar_volume(bar) -> float:
    return bar.close * bar.volume


def scan_universe(
    universe: list[str],
    get_bars: Callable[[str], list],
    config: ScannerConfig,
    market_tickers: set[str],
    price_fn: Callable[[float], float] = _round_stock_price,
    dollar_volume_fn: Callable = stock_dollar_volume,
) -> UniverseScan:
    """Run STRAT + SFP + BF over every ticker in `universe`.

    This is the loop that used to live inline in run_scan(), moved here so
    the crypto pipeline runs the identical detector code.  `get_bars`
    returns a ticker's daily bars (oldest first); `market_tickers` are the
    tickers whose results feed the market summary (SPY/QQQ/... for stocks,
    BTC/ETH for crypto); `price_fn` rounds the panel's last-close value.
    """
    logger = logging.getLogger("scanner")
    scan_results: list[TickerScanResult] = []
    sfp_results: list[TickerSFPResult] = []
    bf_results: list[TickerMagnitudeResult] = []
    etf_results: dict[str, TickerScanResult] = {}
    all_panels: dict[str, dict] = {}
    above_open = 0
    below_open = 0
    errors = 0

    all_etfs = market_tickers

    for i, ticker in enumerate(universe):
        try:
            daily_bars = get_bars(ticker)
            if len(daily_bars) < 4:
                continue

            result = scan_ticker(ticker, daily_bars, config)

            # Collect panel + price for ALL tickers (drill-down coverage)
            if result.panel_state:
                panel_entry = dict(result.panel_state)
                # Full candle combo per TF (e.g. "2d-1-2u") for every ticker,
                # not just the ones where a signal fired — the dashboard's
                # Sim Breaks drill-down shows it for each holding.
                # Full timeframe continuity (close vs open on every TF):
                # "u" = all up, "d" = all down, "" = mixed.
                panel_entry["ft"] = (
                    "u" if result.ftfc_up else "d" if result.ftfc_down else ""
                )
                # Per-TF close-vs-open (u/d) so the dashboard can gate FTFC
                # on a subset of timeframes (e.g. M+W, ignoring D).
                panel_entry["fd"] = dict(result.tf_dirs)
                panel_entry["cb"] = {
                    tf: format_combo(st)
                    for tf, st in result.tf_states.items()
                    if tf in result.panel_state
                }
                if len(daily_bars) >= 2:
                    panel_entry["lc"] = price_fn(daily_bars[-1].close)
                    prev_close = daily_bars[-2].close
                    if prev_close > 0:
                        panel_entry["chg"] = round(
                            (daily_bars[-1].close - prev_close)
                            / prev_close * 100, 2
                        )
                elif daily_bars:
                    panel_entry["lc"] = price_fn(daily_bars[-1].close)
                panel_entry.update(liquidity_stats(daily_bars, dollar_volume_fn))
                all_panels[ticker] = panel_entry

            # Breadth: above/below today's open
            if daily_bars:
                if daily_bars[-1].close >= daily_bars[-1].open:
                    above_open += 1
                else:
                    below_open += 1

            # Separate ETFs from stocks for market summary
            if ticker in all_etfs:
                etf_results[ticker] = result

            # Only include results with signals or dominos
            if result.signals or result.domino:
                scan_results.append(result)

            # Swing Failure Pattern (separate detector, same bar data)
            if config.sfp_enabled:
                sfp_result = scan_ticker_sfp(ticker, daily_bars, config)
                if sfp_result.signals:
                    sfp_results.append(sfp_result)

            # Broadening Formation Reclaim (separate detector, same bar data)
            if config.bf_enabled:
                bf_result = scan_ticker_bf(ticker, daily_bars, config)
                if bf_result.signals or bf_result.active_long or bf_result.active_short:
                    bf_results.append(bf_result)

        except Exception as e:
            logger.warning(f"Error scanning {ticker}: {e}")
            errors += 1

        if (i + 1) % 100 == 0:
            logger.info(f"  Scanned {i + 1}/{len(universe)} tickers")

    return UniverseScan(
        scan_results=scan_results,
        sfp_results=sfp_results,
        bf_results=bf_results,
        etf_results=etf_results,
        all_panels=all_panels,
        above_open=above_open,
        below_open=below_open,
        errors=errors,
    )


# =========================================================================
# MAIN SCAN LOOP
# =========================================================================

def run_scan(
    config: Optional[ScannerConfig] = None,
    scan_date: Optional[date] = None,
    output_dir: Optional[Path] = None,
    skip_email: bool = False,
    verbose: bool = False,
) -> dict:
    """Run the complete scanner pipeline.

    Args:
        config: scanner config (defaults to load_config())
        scan_date: date to scan as-of (defaults to today)
        output_dir: where to save JSON results (defaults to ./output)
        skip_email: if True, don't send email alerts
        verbose: enable debug logging

    Returns:
        The serialized results dict.
    """
    setup_logging(verbose)
    logger = logging.getLogger("scanner")

    if config is None:
        config = load_config()
    if scan_date is None:
        # Market calendar date, not the UTC runner's — an evening ET run
        # is already "tomorrow" in UTC.
        from data import market_today
        scan_date = market_today()
    if output_dir is None:
        output_dir = Path("./output")

    start_time = time.time()

    # -----------------------------------------------------------------
    # Phase 1: Fetch data
    # -----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STRAT Scanner starting")
    logger.info(f"Scan date: {scan_date}")
    logger.info(f"Timeframes: {config.enabled_timeframes}")
    logger.info("=" * 60)

    logger.info("Phase 1: Fetching market data...")
    dm = DataManager(config)
    dm.fetch_history(as_of=scan_date)

    # -----------------------------------------------------------------
    # Phase 2: Derive universe
    # -----------------------------------------------------------------
    logger.info("Phase 2: Deriving universe...")
    universe = dm.get_universe()
    logger.info(f"Universe: {len(universe)} tickers")

    # -----------------------------------------------------------------
    # Phase 2b: Backfill recent gaps via yfinance
    # -----------------------------------------------------------------
    # Polygon free tier has a 1-business-day delay — today's bars return
    # 403. Use yfinance (no delay, already a dependency) to fill the gap
    # for just the universe tickers.
    yf_filled = dm.backfill_recent_yfinance(universe)
    if yf_filled:
        logger.info(f"Backfilled {yf_filled} recent date(s) via yfinance")

    # -----------------------------------------------------------------
    # Phase 3: Scan all tickers
    # -----------------------------------------------------------------
    logger.info("Phase 3: Scanning tickers...")
    scanned = scan_universe(
        universe, dm.get_ticker_bars, config,
        market_tickers=set(config.market_etfs + config.sector_etfs),
    )
    scan_results = scanned.scan_results
    sfp_results = scanned.sfp_results
    bf_results = scanned.bf_results
    etf_results = scanned.etf_results
    all_panels = scanned.all_panels
    above_open = scanned.above_open
    below_open = scanned.below_open
    errors = scanned.errors

    total_sfp_signals = sum(len(r.signals) for r in sfp_results)
    total_bf_signals = sum(len(r.signals) for r in bf_results)
    total_bf_active = sum(
        len(r.active_long) + len(r.active_short) for r in bf_results
    )
    logger.info(
        f"Scan complete: {len(scan_results)} tickers with STRAT signals, "
        f"{len(sfp_results)} tickers with SFP signals ({total_sfp_signals} total), "
        f"{len(bf_results)} tickers with BF activity "
        f"({total_bf_signals} fresh signals, {total_bf_active} active setups), "
        f"{errors} errors"
    )

    # -----------------------------------------------------------------
    # Phase 4: Market/sector summary
    # -----------------------------------------------------------------
    logger.info("Phase 4: Computing market summary...")
    market_summaries = compute_market_summary(etf_results)

    # -----------------------------------------------------------------
    # Phase 4b: Market breadth + VIX
    # -----------------------------------------------------------------
    breadth_total = above_open + below_open
    pct_above = (
        round((above_open / breadth_total) * 100, 1)
        if breadth_total > 0
        else 50.0
    )

    vix_data = None
    try:
        import yfinance as yf

        vix_hist = yf.Ticker("^VIX").history(period="5d")
        if len(vix_hist) >= 1:
            vix_last = vix_hist.iloc[-1]
            vix_data = {"value": round(float(vix_last["Close"]), 2)}
            if len(vix_hist) >= 2:
                vix_prev = vix_hist.iloc[-2]
                vc = float(vix_last["Close"] - vix_prev["Close"])
                vix_data["change"] = round(vc, 2)
                if float(vix_prev["Close"]) > 0:
                    vix_data["change_pct"] = round(
                        vc / float(vix_prev["Close"]) * 100, 1
                    )
            logger.info(f"VIX: {vix_data}")
    except Exception as e:
        logger.warning(f"VIX fetch failed: {e}")

    market_breadth = {
        "above_open": above_open,
        "below_open": below_open,
        "total": breadth_total,
        "pct_above": pct_above,
        "vix": vix_data,
    }

    # -----------------------------------------------------------------
    # Phase 4c: ETF holdings (auto-updated weekly via yfinance)
    # -----------------------------------------------------------------
    etf_holdings_dict: Optional[dict] = None
    try:
        from holdings import HoldingsManager
        from sector_universe import SECTORS, SUBSECTORS, THEMATIC

        holdings_etfs = [sg.ticker for sg in SECTORS + SUBSECTORS + THEMATIC]
        cache_root = Path(os.environ.get("SCANNER_CACHE_DIR", "./cache"))
        holdings_mgr = HoldingsManager(cache_root)
        etf_holdings_dict = holdings_mgr.get_holdings(holdings_etfs)
        logger.info(
            f"Phase 4c: ETF holdings loaded for "
            f"{len(etf_holdings_dict)} ETFs"
        )
    except Exception as e:
        logger.warning(f"Phase 4c: ETF holdings fetch failed: {e}")

    # -----------------------------------------------------------------
    # Phase 5: Sector / subsector / thematic rotation ranking
    # -----------------------------------------------------------------
    rotation_result: Optional[RotationResult] = None
    if config.sector_rotation_enabled:
        logger.info("Phase 5: Computing sector rotation ranking...")
        rotation_universe = get_sector_universe(config)
        rotation_bars: dict[str, list] = {}
        for group in rotation_universe:
            bars = dm.get_ticker_bars(group.ticker)
            if bars:
                rotation_bars[group.ticker] = bars
        rotation_result = compute_sector_rotation(rotation_bars, config)
        logger.info(
            f"  Ranked {len(rotation_result.entries)}/{len(rotation_universe)} "
            f"tracked ETFs across periods {rotation_result.periods}"
        )
        if rotation_result.skipped_tickers:
            logger.warning(
                f"  No data for {len(rotation_result.skipped_tickers)} tracked "
                f"tickers (verify against Polygon — may be delisted/renamed): "
                f"{', '.join(rotation_result.skipped_tickers)}"
            )
    else:
        logger.info("Phase 5: Sector rotation disabled, skipping")

    # -----------------------------------------------------------------
    # Phase 5.5: Gamma Exposure (GEX) — separate options-data source
    # (Yahoo Finance, unofficial), scoped to config.gex_tickers only.
    # See gex.py module docstring for reliability/ToS caveats.
    # -----------------------------------------------------------------
    gex_summary: Optional[GexSummary] = None
    if config.gex_enabled:
        logger.info("Phase 5.5: Computing gamma exposure (GEX)...")
        spot_by_ticker: dict[str, float] = {}
        for ticker in config.gex_tickers:
            bars = dm.get_ticker_bars(ticker)
            if bars:
                spot_by_ticker[ticker] = bars[-1].close
        gex_summary = compute_gex_summary(config, spot_by_ticker, scan_date)
        ok = [r for r in gex_summary.results if r.error is None]
        logger.info(
            f"  GEX computed for {len(ok)}/{len(config.gex_tickers)} tickers"
            + (f", failed: {', '.join(gex_summary.skipped_tickers)}"
               if gex_summary.skipped_tickers else "")
        )
    else:
        logger.info("Phase 5.5: GEX disabled, skipping")

    # -----------------------------------------------------------------
    # Phase 6: Print summary
    # -----------------------------------------------------------------
    total_signals = sum(len(r.signals) for r in scan_results)
    total_dominos = sum(1 for r in scan_results if r.domino)

    logger.info("-" * 60)
    logger.info(f"RESULTS: {total_signals} signals, {total_dominos} dominos")
    logger.info("-" * 60)

    # Print market summary
    for ms in market_summaries:
        panel = format_panel(ms.panel_state, config.enabled_timeframes)
        ftfc = (
            "FTFC ▲" if ms.ftfc_up
            else "FTFC ▼" if ms.ftfc_down
            else ""
        )
        logger.info(f"  {ms.ticker:6s} {panel}  {ftfc}")

    # Print top signals
    all_signals = [s for r in scan_results for s in r.signals]
    # Sort: FTFC-aligned first, then by ticker
    all_signals.sort(key=lambda s: (not s.ftfc_aligned, s.ticker))

    for sig in all_signals[:20]:  # top 20 in console
        logger.info(f"  {format_signal_line(sig)}")

    if total_signals > 20:
        logger.info(f"  ... and {total_signals - 20} more signals")

    # Print dominos
    for r in scan_results:
        if r.domino:
            logger.info(f"  {format_domino_line(r.domino)}")

    # Print SFP signals
    all_sfp_signals = [s for r in sfp_results for s in r.signals]
    if all_sfp_signals:
        logger.info("-" * 60)
        logger.info(f"SFP SIGNALS: {len(all_sfp_signals)}")
        for sig in all_sfp_signals[:20]:
            logger.info(f"  {format_sfp_line(sig)}")
        if len(all_sfp_signals) > 20:
            logger.info(f"  ... and {len(all_sfp_signals) - 20} more SFP signals")

    # Print BF (broadening formation reclaim) signals + top active setups
    all_bf_signals = [s for r in bf_results for s in r.signals]
    all_bf_active_long = [s for r in bf_results for s in r.active_long]
    all_bf_active_short = [s for r in bf_results for s in r.active_short]
    if all_bf_signals:
        logger.info("-" * 60)
        logger.info(f"BF SIGNALS: {len(all_bf_signals)}")
        for sig in all_bf_signals[:20]:
            logger.info(f"  {format_bf_signal_line(sig)}")
        if len(all_bf_signals) > 20:
            logger.info(f"  ... and {len(all_bf_signals) - 20} more BF signals")
    all_bf_reversals = [s for r in bf_results for s in r.reversals]
    if all_bf_reversals:
        logger.info("")
        logger.info(f"BF REVERSALS INTO RANGE: {len(all_bf_reversals)}")
        for rev in all_bf_reversals[:20]:
            logger.info(f"  {format_bf_reversal_line(rev)}")
        if len(all_bf_reversals) > 20:
            logger.info(f"  ... and {len(all_bf_reversals) - 20} more BF reversals")
    if all_bf_active_long or all_bf_active_short:
        all_bf_active_long.sort(key=lambda s: s.magnitude, reverse=True)
        all_bf_active_short.sort(key=lambda s: s.magnitude, reverse=True)
        logger.info(f"BF ACTIVE SETUPS: {len(all_bf_active_long)} long, {len(all_bf_active_short)} short")
        for setup in (all_bf_active_long + all_bf_active_short)[:20]:
            logger.info(f"  {format_bf_active_line(setup)}")

    # Print sector rotation leaderboards (context only — never an email trigger)
    if rotation_result and rotation_result.entries:
        logger.info("-" * 60)
        logger.info(f"SECTOR ROTATION ({len(rotation_result.entries)} tracked)")
        for period in rotation_result.periods:
            label = format_period_label(period)
            top = leaders(rotation_result, period, config.sector_rotation_leaders_count)
            bottom = laggards(rotation_result, period, config.sector_rotation_laggards_count)
            logger.info(f"  --- {label} Leaders ---")
            for entry in top:
                logger.info(f"    {format_rotation_line(entry, period)}")
            logger.info(f"  --- {label} Laggards ---")
            for entry in bottom:
                logger.info(f"    {format_rotation_line(entry, period)}")

    # Print GEX (context only — never an email trigger, same rule as
    # sector rotation and BF's active-setup list)
    if gex_summary and gex_summary.results:
        logger.info("-" * 60)
        logger.info(f"GAMMA EXPOSURE ({len(gex_summary.results)} tickers)")
        for r in gex_summary.results:
            if r.error:
                logger.info(f"  {r.ticker}: error — {r.error}")
                continue
            zero_gamma_str = f"{r.zero_gamma:.2f}" if r.zero_gamma is not None else "n/a"
            logger.info(
                f"  {r.ticker:6s} spot={r.spot:.2f}  net_gex=${r.net_gex/1e6:,.0f}M  "
                f"zero_gamma={zero_gamma_str}  "
                f"call_wall={r.call_wall}  put_wall={r.put_wall}"
            )

    # -----------------------------------------------------------------
    # Phase 7: Save results
    # -----------------------------------------------------------------
    logger.info("Phase 7: Saving results...")
    results_dict = serialize_results(
        scan_results, market_summaries, config, scan_date,
        sfp_results, bf_results, rotation_result, gex_summary,
        all_panels=all_panels,
        market_breadth=market_breadth,
        etf_holdings=etf_holdings_dict,
    )
    results_path = save_results(results_dict, output_dir)
    logger.info(f"Results saved to {results_path}")

    # -----------------------------------------------------------------
    # Phase 8: Send alerts
    # -----------------------------------------------------------------
    # NOTE: sector rotation never independently triggers an email — it is
    # informational context included whenever an email is already going
    # out for another reason (same alert-fatigue rule applied to BF's
    # active-setup list: "ongoing state" alone never fires a send).
    if not skip_email and (
        total_signals > 0 or total_dominos > 0 or all_sfp_signals or all_bf_signals
    ):
        logger.info("Phase 8: Sending email alert...")
        success = send_alert_email(
            config, scan_results, market_summaries, scan_date,
            sfp_results, bf_results, rotation_result,
        )
        if success:
            logger.info("Email alert sent successfully")
        else:
            logger.warning("Email alert failed or not configured")
    else:
        logger.info("Phase 8: Skipping email (no signals or --skip-email)")

    # -----------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------
    dm.clear_old_cache()

    elapsed = time.time() - start_time
    logger.info(f"Scanner finished in {elapsed:.1f}s")

    return results_dict


def run_crypto_scan(
    config: Optional[ScannerConfig] = None,
    scan_date: Optional[date] = None,
    output_dir: Optional[Path] = None,
    send_email: bool = False,
    verbose: bool = False,
    include_partial: bool = False,
    downloader=None,
) -> dict:
    """Run the crypto scan: same STRAT / SFP / BF detectors and the same JSON
    schema as the stock scan, fed by Yahoo daily bars (crypto_data.py).

    Differences from run_scan(), all deliberate:
      * Data: Yahoo Finance, not Polygon; no API key needed.
      * Calendar: UTC days, 7 days a week; only fully closed days are
        scanned unless include_partial is set.
      * No sector rotation, GEX, ETF holdings or VIX (not applicable).
      * Market summary uses BTC / ETH where stocks use SPY / QQQ / ...
      * Email is OFF by default (it runs daily, weekends included).
      * Output goes to <output_dir> (default ./output/crypto) so it can
        never be mistaken for the stock file.

    `downloader` swaps the data provider (tests inject synthetic data).
    """
    from crypto_data import CryptoDataManager

    setup_logging(verbose)
    logger = logging.getLogger("scanner")

    if config is None:
        config = load_config()
    if output_dir is None:
        output_dir = Path("./output/crypto")

    # Crypto-scoped copy: the shared serializer / helpers read these three
    # generic fields, so point them at the crypto values.
    cfg = dataclasses.replace(
        config,
        universe_size=config.crypto_universe_size,
        min_dollar_volume=config.crypto_min_dollar_volume,
        history_calendar_days=config.crypto_history_calendar_days,
    )

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("STRAT Scanner (CRYPTO) starting")
    logger.info(f"Timeframes: {cfg.enabled_timeframes}")
    logger.info("=" * 60)

    # Phase 1: data
    logger.info("Phase 1: Fetching crypto data (Yahoo Finance)...")
    dm = CryptoDataManager(cfg, downloader=downloader)
    dm.fetch_history(as_of=scan_date, include_partial=include_partial)
    scan_date = dm.as_of

    # Phase 2: universe
    universe = dm.get_universe()
    logger.info(f"Phase 2: Universe: {len(universe)} coins")

    # Phase 3: scan (identical detector code to the stock scan)
    logger.info("Phase 3: Scanning coins...")
    scanned = scan_universe(
        universe, dm.get_ticker_bars, cfg,
        market_tickers=set(cfg.crypto_market_tickers),
        price_fn=round_crypto_price,
        # Yahoo crypto volume is already in USD (see crypto_data.py).
        dollar_volume_fn=lambda b: b.volume,
    )
    scan_results = scanned.scan_results
    sfp_results = scanned.sfp_results
    bf_results = scanned.bf_results
    logger.info(
        f"Scan complete: {len(scan_results)} coins with STRAT signals, "
        f"{len(sfp_results)} with SFP, {len(bf_results)} with BF activity, "
        f"{scanned.errors} errors"
    )

    # Phase 4: market summary + breadth (no VIX for crypto)
    market_summaries = compute_market_summary(scanned.etf_results)
    breadth_total = scanned.above_open + scanned.below_open
    market_breadth = {
        "above_open": scanned.above_open,
        "below_open": scanned.below_open,
        "total": breadth_total,
        "pct_above": (
            round(scanned.above_open / breadth_total * 100, 1)
            if breadth_total > 0 else 50.0
        ),
        "vix": None,
    }
    for ms in market_summaries:
        panel = format_panel(ms.panel_state, cfg.enabled_timeframes)
        ftfc = "FTFC ▲" if ms.ftfc_up else "FTFC ▼" if ms.ftfc_down else ""
        logger.info(f"  {ms.ticker:9s} {panel}  {ftfc}")

    # Phase 5: save
    results_dict = serialize_results(
        scan_results, market_summaries, cfg, scan_date,
        sfp_results, bf_results, None, None,
        all_panels=scanned.all_panels,
        market_breadth=market_breadth,
        etf_holdings=None,
        extra={
            "asset_class": "crypto",
            "crypto_meta": dm.meta(universe),
            "skipped_tickers": dm.skipped,
        },
    )
    results_path = save_results(results_dict, output_dir)
    logger.info(f"Results saved to {results_path}")

    # Phase 6: optional email
    all_sfp = [sig for r in sfp_results for sig in r.signals]
    all_bf = [sig for r in bf_results for sig in r.signals]
    total_signals = sum(len(r.signals) for r in scan_results)
    total_dominos = sum(1 for r in scan_results if r.domino)
    if send_email and (total_signals or total_dominos or all_sfp or all_bf):
        ok = send_alert_email(
            cfg, scan_results, market_summaries, scan_date,
            sfp_results, bf_results, None, subject_label="STRAT Scanner (Crypto)",
        )
        logger.info("Email alert sent" if ok else "Email alert failed/not configured")
    else:
        logger.info("Email skipped (off by default for crypto; use --email)")

    logger.info(f"Crypto scanner finished in {time.time() - start_time:.1f}s")
    return results_dict


# =========================================================================
# CLI ENTRY POINT
# =========================================================================

def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="STRAT Scanner — TheStrat v3.1.1 stock scanner"
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Scan date (YYYY-MM-DD, default: today)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Directory for result JSON files",
    )
    parser.add_argument(
        "--skip-email",
        action="store_true",
        help="Don't send email alerts",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--asset",
        choices=["stocks", "crypto"],
        default="stocks",
        help="Which market to scan (default: stocks)",
    )
    parser.add_argument(
        "--email",
        action="store_true",
        help="Send email alerts for a crypto scan (stocks email by default)",
    )
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="Crypto only: include today's in-progress UTC bar (ad-hoc runs)",
    )
    parser.add_argument(
        "--timeframes",
        type=str,
        default=None,
        help="Comma-separated timeframes (e.g. M,W,D,2D,3D)",
    )

    args = parser.parse_args()

    config = load_config()

    scan_date = None
    if args.date:
        scan_date = date.fromisoformat(args.date)

    if args.timeframes:
        config.enabled_timeframes = [
            t.strip() for t in args.timeframes.split(",")
        ]

    if args.asset == "crypto":
        # --output-dir keeps its stock default; crypto gets its own folder
        # unless the caller overrode it.
        out = (
            Path("./output/crypto")
            if args.output_dir == "./output" else Path(args.output_dir)
        )
        run_crypto_scan(
            config=config,
            scan_date=scan_date,
            output_dir=out,
            send_email=args.email and not args.skip_email,
            verbose=args.verbose,
            include_partial=args.include_partial,
        )
        return

    run_scan(
        config=config,
        scan_date=scan_date,
        output_dir=Path(args.output_dir),
        skip_email=args.skip_email,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
