"""
Nightly options liquidity + GEX feed (Yahoo Finance option chains).

Question this answers: for the tickers that match the trading rule today
(daily broadening-formation reversal on the latest bar, with D/W/M
continuity in the reversal's direction), is there enough open interest,
volume and a tight enough bid/ask spread to get in and out of an option, and
how often does Yahoo actually deliver the data from GitHub's servers?

Output: results/latest_options.json, read by the dashboard's Options/GEX tab
for whichever tickers the user has picked. Every scanned ticker is attempted
(rule-matching names first) so any pick has data; a time budget protects the
run, and tickers not reached are marked not_run.

Epistemic notes
---------------
* Data is Yahoo's unofficial chain endpoint via yfinance (see gex.py for the
  reliability and terms caveats). Open interest is the previous session's
  figure, the same lag every provider has. Volume is today's.
* Bid/ask after the close are often 0 or stale. `quotes_usable_pct` reports
  how many near-the-money contracts had a usable two-sided quote, so a wide or
  missing spread is flagged instead of trusted.
* "Liquid" is NOT decided here. The script reports raw metrics per expiry
  window (<=7, <=14, <=30 days); thresholds are the user's call.
* The GEX numbers reuse gex.py's Black-Scholes math. Dealer sign convention
  (calls positive, puts negative) is an assumption, not observed positioning.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from config import ScannerConfig
from gex import RawContract, _finite, compute_gex_from_contracts

WINDOWS = (7, 14, 30)
ATM_BAND = 0.05           # near-the-money (OI / volume counts) = strike within +/-5% of spot
SPREAD_BAND = 0.02        # spread is measured only within +/-2% of spot ...
SPREAD_MIN_MID = 0.50     # ... and only on contracts worth at least $0.50 (a 1-cent gap on a 5-cent option is not illiquidity)
MIN_OI_REPORT = (100, 500)


def pick_tickers(scan: dict, extra: list[str], cap: int) -> dict[str, str]:
    """Tickers matching the rule in the latest scan, with direction."""
    panels = scan.get("panels", {})

    def continuity_ok(t: str, need: str) -> bool:
        fd = (panels.get(t) or {}).get("fd") or {}
        return all(fd.get(x) == need for x in "DWM")

    chosen: dict[str, str] = {}
    for r in scan.get("bf_reversals", []):
        if r.get("tf") != "D" or r.get("bars_ago") != 0:
            continue
        need = "u" if r.get("direction") == "long" else "d"
        if continuity_ok(r["ticker"], need):
            chosen.setdefault(r["ticker"], r["direction"])
    out = dict(sorted(chosen.items())[:cap])
    for t in extra:
        out.setdefault(t, "reference")
    return out


def build_universe(scan: dict, extra: list[str]) -> dict[str, dict]:
    """Every scanned ticker, ordered so the most relevant are fetched first.

    tier 1 = matches the trading rule (daily BF reversal on the latest bar,
             D/W/M continuity in its direction), tier 2 = any daily BF
             reversal on the latest bar, tier 3 = everything else scanned.
    Reference ETFs (extra) go first as tier 0.
    """
    panels = scan.get("panels", {})
    rule = pick_tickers(scan, [], 10**6)
    daily_rev = {r["ticker"] for r in scan.get("bf_reversals", [])
                 if r.get("tf") == "D" and r.get("bars_ago") == 0}
    out: dict[str, dict] = {}
    for t in extra:
        out[t] = {"tier": 0, "direction": "reference"}
    for t in sorted(rule):
        out.setdefault(t, {"tier": 1, "direction": rule[t]})
    for t in sorted(daily_rev):
        out.setdefault(t, {"tier": 2, "direction": None})
    for t in sorted(panels):
        out.setdefault(t, {"tier": 3, "direction": None})
    return out


def fetch_rows(ticker: str, as_of: date, max_dte: int, sleep: float) -> tuple[list[dict], dict]:
    """All contracts expiring within max_dte, with OI, volume and quotes."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    expiries = tk.options
    if not expiries:
        raise RuntimeError("no option expirations listed")
    rows: list[dict] = []
    n_exp = 0
    for exp in expiries:
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (exp_date - as_of).days
        if dte < 0:
            continue
        if dte > max_dte:
            break
        chain = tk.option_chain(exp)
        for side, df in (("C", chain.calls), ("P", chain.puts)):
            for rec in df.to_dict("records"):
                rows.append({
                    "exp": exp, "dte": dte, "side": side,
                    "strike": _finite(rec.get("strike")),
                    "oi": _finite(rec.get("openInterest")),
                    "vol": _finite(rec.get("volume")),
                    "bid": _finite(rec.get("bid")),
                    "ask": _finite(rec.get("ask")),
                    "last": _finite(rec.get("lastPrice")),
                    "iv": _finite(rec.get("impliedVolatility")),
                })
        n_exp += 1
        time.sleep(sleep + random.random() * 0.2)
    return rows, {"expirations_fetched": n_exp}


def window_metrics(rows: list[dict], spot: float, w: int) -> dict:
    sub = [r for r in rows if r["dte"] <= w and r["strike"] is not None]
    atm = [r for r in sub if abs(r["strike"] - spot) <= ATM_BAND * spot + 1e-9]
    oi = [r["oi"] for r in sub if r["oi"] is not None]
    vol = [r["vol"] for r in sub if r["vol"] is not None]
    spreads = []
    near = [r for r in sub if abs(r["strike"] - spot) <= SPREAD_BAND * spot + 1e-9]
    for r in near:
        b, a = r["bid"], r["ask"]
        if b is not None and a is not None and b > 0 and a >= b and (a + b) / 2 >= SPREAD_MIN_MID:
            spreads.append((a - b) / ((a + b) / 2))
    oi_tot, vol_tot = sum(oi), sum(vol)
    top = sorted((r for r in sub if r["vol"]), key=lambda r: r["vol"], reverse=True)[:3]
    out = {
        "contracts": len(sub),
        "contracts_missing_oi": sum(1 for r in sub if r["oi"] is None),
        "contracts_missing_vol": sum(1 for r in sub if r["vol"] is None),
        "oi_total": int(oi_tot),
        "vol_total": int(vol_tot),
        "vol_over_oi": round(vol_tot / oi_tot, 3) if oi_tot else None,
        "call_vol": int(sum(r["vol"] or 0 for r in sub if r["side"] == "C")),
        "put_vol": int(sum(r["vol"] or 0 for r in sub if r["side"] == "P")),
        "atm_contracts": len(atm),
        "atm_oi": int(sum(r["oi"] or 0 for r in atm)),
        "atm_vol": int(sum(r["vol"] or 0 for r in atm)),
        "contracts_oi_ge_100": sum(1 for r in atm if (r["oi"] or 0) >= 100),
        "contracts_oi_ge_500": sum(1 for r in atm if (r["oi"] or 0) >= 500),
        "atm_median_spread_pct": round(100 * statistics.median(spreads), 1) if spreads else None,
        "spread_contracts": len(spreads),
        "quotes_usable_pct": round(100 * len(spreads) / len(near)) if near else None,
        "top_by_volume": [{k: r[k] for k in ("exp", "side", "strike", "vol", "oi", "bid", "ask")} for r in top],
    }
    return out


def window_gex(rows: list[dict], ticker: str, spot: float, as_of: date, w: int, config: ScannerConfig) -> dict:
    contracts = [
        RawContract(expiry=datetime.strptime(r["exp"], "%Y-%m-%d").date(), strike=r["strike"],
                    is_call=(r["side"] == "C"), open_interest=int(r["oi"]), implied_vol=r["iv"])
        for r in rows
        if r["dte"] <= w and r["strike"] is not None and r["oi"] and r["oi"] > 0 and r["iv"] and r["iv"] > 0
    ]
    res = compute_gex_from_contracts(ticker, spot, as_of, contracts, config)
    if res.error:
        return {"error": res.error}
    return {
        "contracts_used": res.contracts_used,
        "net_gex": round(res.net_gex),
        "sign": "positive" if res.net_gex > 0 else "negative" if res.net_gex < 0 else "flat",
        "call_wall": res.call_wall,
        "put_wall": res.put_wall,
        "zero_gamma": res.zero_gamma,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="results/latest.json")
    ap.add_argument("--out", default="results/latest_options.json")
    ap.add_argument("--max-tickers", type=int, default=3000)
    ap.add_argument("--max-dte", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--extra", default="SPY,QQQ,IWM,DIA", help="reference tickers always included")
    ap.add_argument("--budget-min", type=float, default=40, help="stop starting new tickers after this many minutes")
    args = ap.parse_args()

    scan = json.load(open(args.scan))
    panels = scan.get("panels", {})
    extra = [t for t in args.extra.split(",") if t]
    tickers = dict(list(build_universe(scan, extra).items())[: args.max_tickers])
    as_of = datetime.now(ZoneInfo("America/New_York")).date()
    config = ScannerConfig()
    started = time.time()
    results: dict[str, dict] = {}
    print(f"scan_date={scan.get('scan_date')} as_of={as_of} tickers={len(tickers)}", flush=True)

    for i, (t, info) in enumerate(tickers.items(), 1):
        if (time.time() - started) / 60 > args.budget_min:
            results[t] = {"status": "not_run", "reason": "time budget reached"}
            continue
        spot = (panels.get(t) or {}).get("lc")
        if not spot:
            results[t] = {"status": "skipped", "reason": "no spot in scan panels"}
            continue
        t0 = time.time()
        try:
            rows, meta = fetch_rows(t, as_of, args.max_dte, args.sleep)
            entry = {"status": "ok", "tier": info["tier"], "direction": info["direction"], "spot": spot, "seconds": round(time.time() - t0, 1), **meta,
                     "windows": {}}
            for w in WINDOWS:
                m = window_metrics(rows, spot, w)
                m["gex"] = window_gex(rows, t, spot, as_of, w, config)
                entry["windows"][str(w)] = m
            results[t] = entry
        except Exception as e:  # one ticker never aborts the run
            msg = f"{type(e).__name__}: {e}"
            kind = "no_options" if "no option expirations" in msg else \
                   "rate_limited" if ("429" in msg or "Too Many" in msg or "rate" in msg.lower()) else "error"
            results[t] = {"status": kind, "error": msg[:300], "seconds": round(time.time() - t0, 1)}
        print(f"[{i}/{len(tickers)}] {t}: {results[t]['status']} ({results[t].get('seconds')}s)", flush=True)

    statuses: dict[str, int] = {}
    for v in results.values():
        statuses[v["status"]] = statuses.get(v["status"], 0) + 1
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scan_date": scan.get("scan_date"),
        "as_of_et": as_of.isoformat(),
        "run_et": datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M"),
        "note": "Open interest is the prior session's. Volume is today's. Bid/ask are as of run_et and are unreliable outside "
                "market hours. GEX is modelled (Black-Scholes gamma, dealer sign assumed), not observed positioning.",
        "elapsed_min": round((time.time() - started) / 60, 1),
        "status_counts": statuses,
        "tickers": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), separators=(",", ":"))
    print("status_counts:", statuses, "elapsed_min:", out["elapsed_min"], flush=True)
    # Fail (and publish nothing) if Yahoo mostly failed: a thin file must not
    # replace the last good one. no_options/skipped/not_run are not failures.
    good = statuses.get("ok", 0)
    bad = statuses.get("error", 0) + statuses.get("rate_limited", 0)
    if good < 30 or (good + bad and good / (good + bad) < 0.7):
        print(f"FAIL: only {good} ok vs {bad} failed; not publishing", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
