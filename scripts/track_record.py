#!/usr/bin/env python3
"""
Track record builder for the stock-picking sleeve of the portfolio.

What it does (read-only, it never places orders):
  1. Reads every filled order and every dividend from the Trading 212 Public API.
  2. Rebuilds the holdings day by day since the very first purchase.
  3. Values them in EUR with daily closing prices (Yahoo Finance).
  4. Computes the time-weighted return (TWR), which removes the effect of
     monthly contributions, and compares it with the S&P 500 benchmark.
  5. Writes data/track_record.json with percentages only (no euro amounts).

Secrets come from environment variables (GitHub Actions secrets):
  T212_API_KEY, T212_API_SECRET
The API key only needs read scopes: history:orders, history:dividends, portfolio.

Usage:
  python scripts/track_record.py            # live run
  python scripts/track_record.py --offline FILE.json   # use a saved API dump (tests)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "data" / "track_record_config.json"
OUTPUT_PATH = ROOT / "data" / "track_record.json"
BASE_URL = "https://live.trading212.com"

# Trading 212 marks non-US listings with a lowercase exchange letter before "_EQ"
# (e.g. "SXR8d_EQ"). Best-effort mapping to Yahoo suffixes; anything unknown must
# be set explicitly in track_record_config.json -> yahoo_map.
T212_EXCHANGE_TO_YAHOO = {
    "l": ".L",    # London
    "d": ".DE",   # Xetra
    "e": ".MC",   # Madrid (BME)
    "p": ".PA",   # Paris
    "a": ".AS",   # Amsterdam
    "m": ".MI",   # Milan
    "s": ".SW",   # SIX Swiss
}


# --------------------------------------------------------------------------- #
# Trading 212 API
# --------------------------------------------------------------------------- #
class T212Client:
    def __init__(self, key: str, secret: str, base_url: str = BASE_URL):
        import requests  # imported lazily so tests do not need network libs

        token = base64.b64encode(f"{key}:{secret}".encode()).decode()
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Basic {token}"
        self.base_url = base_url

    def _get(self, path: str, params: Optional[dict] = None):
        for attempt in range(5):
            r = self.session.get(self.base_url + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 403:
                raise SystemExit(
                    f"403 on {path}: the API key is missing a scope. "
                    "Enable read access to history (orders, dividends) and portfolio."
                )
            r.raise_for_status()
            return r.json()
        raise SystemExit(f"Rate limited too many times on {path}")

    def _paginate(self, path: str) -> List[dict]:
        items: List[dict] = []
        data = self._get(path, {"limit": 50})
        while True:
            items.extend(data.get("items", []))
            nxt = data.get("nextPagePath")
            if not nxt:
                break
            time.sleep(3.2)  # history endpoints: 20 requests per minute
            if not nxt.startswith("/"):
                nxt = "/" + nxt
            if not nxt.startswith("/api/"):
                nxt = "/api/v0/equity/history/" + nxt.lstrip("/")
            data = self._get(nxt)
        return items

    def dump(self) -> dict:
        orders = self._paginate("/api/v0/equity/history/orders")
        time.sleep(3.2)
        dividends = self._paginate("/api/v0/equity/history/dividends")
        time.sleep(5.5)
        positions = self._get("/api/v0/equity/portfolio")
        return {"orders": orders, "dividends": dividends, "positions": positions}


# --------------------------------------------------------------------------- #
# Market data (Yahoo Finance). Injected as callables so tests can fake it.
# --------------------------------------------------------------------------- #
PriceFn = Callable[[str, date], pd.Series]   # yahoo ticker -> daily close (split-adjusted)
SplitFn = Callable[[str], pd.Series]          # yahoo ticker -> split ratios indexed by date


def yahoo_prices(ticker: str, start: date) -> pd.Series:
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start.isoformat(), auto_adjust=False, actions=False)
    if df.empty:
        raise SystemExit(f"No Yahoo prices for {ticker}. Add it to yahoo_map in the config.")
    s = df["Close"].copy()
    s.index = pd.to_datetime(s.index.date)
    return s[~s.index.duplicated(keep="last")]


def yahoo_splits(ticker: str) -> pd.Series:
    import yfinance as yf

    s = yf.Ticker(ticker).splits
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = s.copy()
    s.index = pd.to_datetime(s.index.date)
    return s


# --------------------------------------------------------------------------- #
# Core calculation
# --------------------------------------------------------------------------- #
@dataclass
class Trade:
    day: pd.Timestamp
    ticker: str          # Trading 212 ticker
    name: str
    currency: str        # instrument currency
    side: str            # BUY / SELL
    quantity: float      # shares, positive
    eur_value: float     # cash in EUR, positive


@dataclass
class Result:
    payload: dict
    warnings: List[str] = field(default_factory=list)


def to_yahoo(t212_ticker: str, overrides: Dict[str, str]) -> str:
    if t212_ticker in overrides:
        return overrides[t212_ticker]
    base = t212_ticker
    if base.endswith("_US_EQ"):
        return base[: -len("_US_EQ")]
    if base.endswith("_EQ"):
        core = base[: -len("_EQ")]
        suffix = core[-1]
        if suffix.islower() and suffix in T212_EXCHANGE_TO_YAHOO:
            return core[:-1] + T212_EXCHANGE_TO_YAHOO[suffix]
    raise SystemExit(
        f"Cannot map Trading 212 ticker {t212_ticker} to Yahoo. "
        "Add it to yahoo_map in data/track_record_config.json."
    )


def is_excluded(ticker: str, name: str, cfg: dict) -> bool:
    if ticker in cfg.get("exclude_tickers", []):
        return True
    if cfg.get("exclude_etfs", True):
        upper = (name or "").upper()
        if "ETF" in upper or "UCITS" in upper:
            return True
    return False


def parse_trades(orders: List[dict], cfg: dict, warnings: List[str]) -> List[Trade]:
    trades: List[Trade] = []
    for item in orders:
        order = item.get("order") or {}
        fill = item.get("fill") or {}
        if order.get("status") not in (None, "FILLED", "PARTIALLY_FILLED"):
            continue
        ftype = fill.get("type", "TRADE")
        instrument = order.get("instrument") or {}
        ticker = order.get("ticker") or instrument.get("ticker")
        name = instrument.get("name", ticker)
        if ftype != "TRADE":
            # Splits are handled through split-adjusted prices; other corporate
            # actions are rare and must be checked by hand.
            if ftype != "STOCK_SPLIT":
                warnings.append(f"Corporate action {ftype} on {ticker} not modelled; check it.")
            continue
        if is_excluded(ticker, name, cfg):
            continue
        qty = abs(float(fill.get("quantity") or order.get("filledQuantity") or 0))
        if qty == 0:
            continue
        wallet = fill.get("walletImpact") or {}
        eur = wallet.get("netValue")
        if eur is None:
            raise SystemExit(f"Order {order.get('id')} has no walletImpact; cannot value it in EUR.")
        when = fill.get("filledAt") or order.get("createdAt")
        day = pd.Timestamp(datetime.fromisoformat(when.replace("Z", "+00:00")).date())
        trades.append(
            Trade(
                day=day,
                ticker=ticker,
                name=name,
                currency=instrument.get("currency") or order.get("currency") or "USD",
                side=order.get("side", "BUY"),
                quantity=qty,
                eur_value=abs(float(eur)),
            )
        )
    trades.sort(key=lambda t: t.day)
    return trades


def split_factor_after(splits: pd.Series, day: pd.Timestamp) -> float:
    """Multiplier that converts shares bought on `day` into today's split-adjusted shares."""
    if splits is None or splits.empty:
        return 1.0
    later = splits[splits.index > day]
    return float(later.prod()) if not later.empty else 1.0


def max_drawdown(index: pd.Series) -> float:
    peak = index.cummax()
    return float((index / peak - 1).min())


def build(
    dump: dict,
    cfg: dict,
    prices: PriceFn = yahoo_prices,
    splits: SplitFn = yahoo_splits,
    today: Optional[date] = None,
) -> Result:
    warnings: List[str] = []
    _pc: Dict[tuple, pd.Series] = {}
    _sc: Dict[str, pd.Series] = {}
    raw_prices, raw_splits = prices, splits

    def prices(sym: str, since: date) -> pd.Series:  # noqa: F811 - cached wrapper
        if (sym, since) not in _pc:
            _pc[(sym, since)] = raw_prices(sym, since)
        return _pc[(sym, since)]

    def splits(sym: str) -> pd.Series:  # noqa: F811 - cached wrapper
        if sym not in _sc:
            _sc[sym] = raw_splits(sym)
        return _sc[sym]

    trades = parse_trades(dump["orders"], cfg, warnings)
    if not trades:
        raise SystemExit("No filled trades found for the stock-picking sleeve.")

    overrides = cfg.get("yahoo_map", {})
    start = trades[0].day
    end = pd.Timestamp(today or date.today())

    tickers = sorted({t.ticker for t in trades})
    meta = {t.ticker: (t.name, t.currency) for t in trades}

    # FX: Yahoo "EURUSD=X" = USD per 1 EUR, so EUR value = local / rate.
    currencies = sorted({meta[t][1] for t in tickers} - {"EUR"})
    fx: Dict[str, pd.Series] = {}
    for cur in currencies:
        if cur == "GBX":
            fx[cur] = prices("EURGBP=X", start.date()) * 100
        else:
            fx[cur] = prices(f"EUR{cur}=X", start.date())

    bench_ticker = cfg["benchmark"]["yahoo"]
    bench = prices(bench_ticker, start.date())
    calendar = bench.index[(bench.index >= start) & (bench.index <= end)]
    if len(calendar) == 0:
        raise SystemExit("Benchmark has no prices in the period.")
    # Make sure trade days that fall on benchmark holidays are not lost.
    calendar = calendar.union(pd.DatetimeIndex(sorted({t.day for t in trades}))).unique().sort_values()
    calendar = calendar[calendar <= end]

    # Holdings in split-adjusted shares, valued in EUR.
    value = pd.DataFrame(0.0, index=calendar, columns=tickers)
    for tk in tickers:
        ysym = to_yahoo(tk, overrides)
        px = prices(ysym, start.date()).reindex(calendar).ffill()
        if px.isna().all():
            raise SystemExit(f"No usable prices for {tk} ({ysym}).")
        px = px.bfill()  # first trade on a day before the first quote
        sp = splits(ysym)
        qty = pd.Series(0.0, index=calendar)
        for t in (x for x in trades if x.ticker == tk):
            adj_qty = t.quantity * split_factor_after(sp, t.day)
            sign = 1 if t.side == "BUY" else -1
            qty[qty.index >= t.day] += sign * adj_qty
        cur = meta[tk][1]
        rate = 1.0 if cur == "EUR" else fx[cur].reindex(calendar).ffill().bfill()
        value[tk] = (qty.clip(lower=0) * px / rate).fillna(0.0)

    total = value.sum(axis=1)

    flows = pd.Series(0.0, index=calendar)
    for t in trades:
        flows[t.day] += t.eur_value if t.side == "BUY" else -t.eur_value

    divs = pd.Series(0.0, index=calendar)
    for d in dump.get("dividends", []):
        tk = d.get("ticker") or (d.get("instrument") or {}).get("ticker")
        name = (d.get("instrument") or {}).get("name", tk)
        if tk not in tickers or is_excluded(tk, name, cfg):
            continue
        paid = d.get("paidOn")
        if not paid:
            continue
        day = pd.Timestamp(datetime.fromisoformat(paid.replace("Z", "+00:00")).date())
        amount = d.get("amountInEuro", d.get("amount", 0.0))
        pos = calendar.searchsorted(day)
        if pos < len(calendar):
            divs.iloc[pos] += float(amount)

    # Daily time-weighted return in EUR.
    # Flows at the end of the day:  r_t = (V_t - F_t + D_t) / V_{t-1} - 1
    # On days that start from zero:  r_t = (V_t + D_t) / F_t - 1
    prev = total.shift(1).fillna(0.0)
    r = pd.Series(0.0, index=calendar)
    has_prev = prev > 1e-9
    r[has_prev] = (total[has_prev] - flows[has_prev] + divs[has_prev]) / prev[has_prev] - 1
    fresh = (~has_prev) & (flows > 1e-9)
    r[fresh] = (total[fresh] + divs[fresh]) / flows[fresh] - 1
    port_idx = 100 * (1 + r).cumprod()

    b = bench.reindex(calendar).ffill().bfill()
    bench_idx = 100 * b / b.iloc[0]

    # ---- metrics ----
    days = (calendar[-1] - calendar[0]).days
    port_cum = port_idx.iloc[-1] / 100 - 1
    bench_cum = bench_idx.iloc[-1] / 100 - 1

    def annualise(cum: float) -> Optional[float]:
        return (1 + cum) ** (365.25 / days) - 1 if days >= 365 else None

    weekly_p = port_idx.resample("W-FRI").last().pct_change().dropna()
    weekly_b = bench_idx.resample("W-FRI").last().pct_change().dropna()
    beta = None
    if len(weekly_p) >= 12:
        cov = weekly_p.cov(weekly_b)
        var = weekly_b.var()
        beta = float(cov / var) if var > 0 else None

    vol = float(r.iloc[1:].std() * math.sqrt(252)) if len(r) > 20 else None

    monthly_p = port_idx.resample("ME").last()
    monthly_b = bench_idx.resample("ME").last()
    first_p = pd.Series([100.0], index=[calendar[0] - pd.Timedelta(days=1)])
    monthly_p = pd.concat([first_p, monthly_p]).pct_change().dropna()
    monthly_b = pd.concat([first_p, monthly_b]).pct_change().dropna()
    monthly = [
        {
            "month": idx.strftime("%Y-%m"),
            "portfolio": round(float(monthly_p[idx]), 5),
            "benchmark": round(float(monthly_b[idx]), 5),
        }
        for idx in monthly_p.index
    ]

    last_day = calendar[-1]
    week_ago = calendar[calendar <= last_day - pd.Timedelta(days=7)]
    last_week = None
    if len(week_ago):
        w0 = week_ago[-1]
        last_week = {
            "from": w0.strftime("%Y-%m-%d"),
            "portfolio": round(float(port_idx[last_day] / port_idx[w0] - 1), 5),
            "benchmark": round(float(bench_idx[last_day] / bench_idx[w0] - 1), 5),
        }

    latest = value.iloc[-1]
    allocation = [
        {"ticker": to_yahoo(tk, overrides).split(".")[0], "name": meta[tk][0],
         "weight": round(float(latest[tk] / total.iloc[-1]), 4)}
        for tk in tickers if latest[tk] > 0
    ]
    allocation.sort(key=lambda a: a["weight"], reverse=True)

    # Reconciliation: rebuilt share counts vs what Trading 212 reports today.
    api_positions = dump.get("positions") or []
    if isinstance(api_positions, dict):
        api_positions = api_positions.get("items", [])
    for p in api_positions:
        tk = p.get("ticker") or (p.get("instrument") or {}).get("ticker")
        if tk not in tickers:
            continue
        ysym = to_yahoo(tk, overrides)
        api_qty = float(p.get("quantity", 0))
        rebuilt = sum(
            (1 if t.side == "BUY" else -1) * t.quantity * split_factor_after(splits(ysym), t.day)
            for t in trades if t.ticker == tk
        )
        if api_qty and abs(rebuilt - api_qty) / api_qty > 0.01:
            warnings.append(
                f"Share count mismatch on {tk}: rebuilt {rebuilt:.4f} vs Trading 212 {api_qty:.4f}."
            )

    live_since = cfg.get("live_since")
    # One point per week, dated on the real last trading day of that week.
    weekly_series = port_idx.groupby(port_idx.index.to_period("W-FRI")).tail(1)
    weekly_bench = bench_idx.reindex(weekly_series.index)
    series = [
        {"date": d.strftime("%Y-%m-%d"), "portfolio": round(float(p), 3), "benchmark": round(float(bm), 3)}
        for d, p, bm in zip(weekly_series.index, weekly_series.values, weekly_bench.values)
    ]
    if series and series[0]["date"] != calendar[0].strftime("%Y-%m-%d"):
        series.insert(0, {"date": calendar[0].strftime("%Y-%m-%d"), "portfolio": 100.0,
                          "benchmark": 100.0})

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": last_day.strftime("%Y-%m-%d"),
        "inception": calendar[0].strftime("%Y-%m-%d"),
        "live_since": live_since,
        "method": "Daily time-weighted return in EUR, net of fees, dividends included; "
                  "contributions do not affect the return.",
        "benchmark": cfg["benchmark"]["name"],
        "summary": {
            "portfolio_return": round(float(port_cum), 5),
            "benchmark_return": round(float(bench_cum), 5),
            "excess_return": round(float(port_cum - bench_cum), 5),
            "portfolio_annualised": None if annualise(port_cum) is None else round(annualise(port_cum), 5),
            "benchmark_annualised": None if annualise(bench_cum) is None else round(annualise(bench_cum), 5),
            "volatility": None if vol is None else round(vol, 4),
            "max_drawdown": round(max_drawdown(port_idx), 5),
            "benchmark_max_drawdown": round(max_drawdown(bench_idx), 5),
            "beta": None if beta is None else round(beta, 2),
            "positions": len(allocation),
            "trades": len(trades),
            "days": int(days),
        },
        "last_week": last_week,
        "allocation": allocation,
        "monthly": monthly,
        "series": series,
        "warnings": warnings,
    }
    return Result(payload=payload, warnings=warnings)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", help="Path to a saved API dump (JSON) instead of calling the API")
    ap.add_argument("--save-dump", help="Also save the raw API dump here (never commit it)")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text())

    if args.offline:
        dump = json.loads(Path(args.offline).read_text())
    else:
        key, secret = os.environ.get("T212_API_KEY"), os.environ.get("T212_API_SECRET")
        if not key or not secret:
            raise SystemExit("Set T212_API_KEY and T212_API_SECRET (GitHub Actions secrets).")
        dump = T212Client(key, secret).dump()
        if args.save_dump:
            Path(args.save_dump).write_text(json.dumps(dump))

    if not cfg.get("live_since") and not args.offline:
        cfg["live_since"] = date.today().isoformat()
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")

    result = build(dump, cfg)
    OUTPUT_PATH.write_text(json.dumps(result.payload, indent=2) + "\n")
    s = result.payload["summary"]
    print(f"Track record updated to {result.payload['as_of']}: "
          f"portfolio {s['portfolio_return']:+.2%} vs benchmark {s['benchmark_return']:+.2%}")
    for w in result.warnings:
        print("WARNING:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
