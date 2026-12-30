#!/usr/bin/env python3
"""
Track record builder for the stock-picking sleeve of the portfolio.

What it does (read-only, it never places orders):
  1. Reads every filled order and every dividend from the Trading 212 Public API.
  2. Rebuilds the holdings day by day since the very first purchase.
  3. Values them in EUR with daily closing prices (Yahoo Finance).
  4. Computes the time-weighted return (TWR), which removes the effect of
     contributions, and compares it with the MSCI World (EUR, net dividends reinvested).
  5. Writes data/track_record.json with percentages only (no euro amounts).

Secrets come from environment variables (GitHub Actions secrets):
  T212_API_KEY, T212_API_SECRET
The API key only needs read scopes: history (orders, dividends), portfolio and,
optionally, metadata (used to tell ETFs from stocks).

The repository and its Actions logs are public: never print or write share
counts or euro amounts, only percentages.

Usage:
  python scripts/track_record.py            # live run
  python scripts/track_record.py --offline FILE.json   # use a saved API dump
  python scripts/track_record.py --check-prices        # test the price source, no key needed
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
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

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


# Product names that reveal an ETF when the API key cannot read instrument metadata.
ETF_NAME_HINTS = ("ETF", "UCITS", "ISHARES", "VANGUARD", "SPDR", "XTRACKERS", "AMUNDI", "INVESCO",
                  "S&P 500")

# Corporate actions that add shares of the same company, usually for free.
SHARE_DIVIDENDS = {"SCRIP_STOCK_DIVIDENDS", "STOCK_DIVIDENDS", "STOCK_DISTRIBUTION",
                   "CUSTOM_STOCK_DISTRIBUTION"}

US_CLOSE_UTC = (21, 15)   # after the US close (20:00 or 21:00 UTC, depending on DST)
TRADING_DAYS = 252
MIN_DAYS_FOR_RISK = 60    # volatility and Sharpe need at least this many daily returns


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

    def _get(self, path: str, params: Optional[dict] = None, optional: bool = False):
        for attempt in range(5):
            r = self.session.get(self.base_url + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 403 and optional:
                return None
            if r.status_code == 401:
                raise SystemExit("401: Trading 212 rejected the API key or secret.")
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
        positions = self._get("/api/v0/equity/positions")
        time.sleep(1.5)
        instruments = self._get("/api/v0/equity/metadata/instruments", optional=True)
        etfs = None if instruments is None else [
            i["ticker"] for i in instruments if i.get("type") == "ETF"]
        return {"orders": orders, "dividends": dividends, "positions": positions, "etfs": etfs}


# --------------------------------------------------------------------------- #
# Market data (Yahoo Finance). Injected as callables so tests can fake it.
# --------------------------------------------------------------------------- #
PriceFn = Callable[[str, date], pd.Series]   # yahoo ticker -> daily close (split-adjusted)
SplitFn = Callable[[str], pd.Series]          # yahoo ticker -> split ratios indexed by date


def with_retries(fetch: Callable, attempts: int = 4):
    """Yahoo sometimes rate-limits shared runners, so back off and try again."""
    for attempt in range(attempts):
        try:
            return fetch()
        except Exception:  # noqa: BLE001 - yfinance raises many unrelated types
            if attempt == attempts - 1:
                raise
            time.sleep(10 * 2 ** attempt)


def fill_last_close(closes: pd.Series, meta: dict) -> pd.Series:
    """Overnight, Yahoo leaves the last European close empty but still gives it as the last price."""
    price, when = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if closes.empty or not pd.isna(closes.iloc[-1]) or price is None or when is None:
        return closes
    when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
    if when.tz_convert(closes.index.tz).date() == closes.index[-1].date():
        closes = closes.copy()
        closes.iloc[-1] = float(price)
    return closes


def yahoo_prices(ticker: str, start: date) -> pd.Series:
    import yfinance as yf

    # A few extra days, so there is a previous quote if `start` is a holiday.
    since = (start - timedelta(days=7)).isoformat()

    def fetch() -> pd.Series:
        source = yf.Ticker(ticker)
        df = source.history(start=since, auto_adjust=False, actions=False)
        closes = df["Close"] if "Close" in df else pd.Series(dtype=float)
        closes = fill_last_close(closes, source.history_metadata or {}).dropna()
        if closes.empty:
            raise RuntimeError(f"No Yahoo prices for {ticker}. Add it to yahoo_map in the config.")
        return closes

    s = with_retries(fetch).copy()
    s.index = pd.to_datetime(s.index.date)
    return s[~s.index.duplicated(keep="last")]


def yahoo_splits(ticker: str) -> pd.Series:
    import yfinance as yf

    s = with_retries(lambda: yf.Ticker(ticker).splits)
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
    cost_ratio: float = 1.0   # median value at close / price paid; should be close to 1


def to_yahoo(t212_ticker: str, overrides: Dict[str, str]) -> str:
    if t212_ticker in overrides:
        return overrides[t212_ticker]
    base = t212_ticker
    if base.endswith(("_US_EQ", "_EQ_US")):   # the API uses both orders
        return base[: -len("_US_EQ")].replace("_", "-")   # BRK_B -> BRK-B
    if base.endswith("_EQ"):
        core = base[: -len("_EQ")]
        suffix = core[-1]
        if suffix.islower() and suffix in T212_EXCHANGE_TO_YAHOO:
            return core[:-1] + T212_EXCHANGE_TO_YAHOO[suffix]
    raise SystemExit(
        f"Cannot map Trading 212 ticker {t212_ticker} to Yahoo. "
        "Add it to yahoo_map in data/track_record_config.json."
    )


def last_complete_day(now: datetime) -> date:
    """Today once the US market has closed; otherwise yesterday, to avoid intraday prices."""
    if (now.hour, now.minute) >= US_CLOSE_UTC:
        return now.date()
    return now.date() - timedelta(days=1)


def is_excluded(ticker: str, name: str, cfg: dict, etfs: Optional[Set[str]] = None) -> bool:
    if ticker in cfg.get("exclude_tickers", []):
        return True
    if cfg.get("exclude_etfs", True):
        upper = (name or "").upper()
        if etfs is not None and ticker in etfs:
            return True
        if any(hint in upper for hint in ETF_NAME_HINTS):
            return True
    return False


def parse_trades(orders: List[dict], cfg: dict, warnings: List[str],
                 etfs: Optional[Set[str]] = None) -> List[Trade]:
    trades: List[Trade] = []
    for item in orders:
        order = item.get("order") or {}
        fill = item.get("fill") or {}
        if not fill:   # never executed (a cancelled order can still have a partial fill)
            continue
        ftype = fill.get("type", "TRADE")
        instrument = order.get("instrument") or {}
        ticker = order.get("ticker") or instrument.get("ticker")
        name = instrument.get("name", ticker)
        if is_excluded(ticker, name, cfg, etfs):
            continue
        if ftype != "TRADE" and ftype not in SHARE_DIVIDENDS:
            # Splits are handled through split-adjusted prices; other corporate
            # actions are rare and must be checked by hand.
            if ftype != "STOCK_SPLIT":
                warnings.append(f"Corporate action {ftype} on {ticker} not modelled; check it.")
            continue
        qty = abs(float(fill.get("quantity") or order.get("filledQuantity") or 0))
        if qty == 0:
            continue
        wallet = fill.get("walletImpact") or {}
        eur = wallet.get("netValue")
        if eur is None and ftype in SHARE_DIVIDENDS:
            eur = 0.0
        if eur is None:
            raise SystemExit(f"Order {order.get('id')} has no walletImpact; cannot value it in EUR.")
        if wallet.get("currency", "EUR") != "EUR":
            raise SystemExit(f"Expected a EUR account, got {wallet['currency']}.")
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


def check_trade_values(trades: List[Trade], value_at_close: Callable[[Trade], float]) -> float:
    """Compare what each trade cost with its value at that day's close.

    Catches a wrong ticker mapping or currency before it is published. Returns the median ratio.
    """
    ratios = []
    for t in trades:
        ratio = value_at_close(t) / t.eur_value if t.eur_value else 1.0
        if not 0.6 < ratio < 1.6:
            raise SystemExit(
                f"{t.ticker} on {t.day.date()}: the market price is {ratio:.2f}x the price paid. "
                "Check its Yahoo ticker in yahoo_map."
            )
        ratios.append(ratio)
    return float(pd.Series(ratios).median())


def print_history(ticker: str, orders: List[dict], rebuilt: float, actual: float) -> None:
    """Every fill of one ticker as a percentage of all shares bought, as the log is public."""
    fills = []
    for item in orders:
        order, fill = item.get("order") or {}, item.get("fill") or {}
        if fill and order.get("ticker") == ticker:
            fills.append((fill.get("filledAt", "")[:10], fill.get("type"), order.get("side"),
                          order.get("status"), float(fill.get("quantity") or 0)))
    bought = sum(abs(f[4]) for f in fills if f[1] == "TRADE" and f[2] == "BUY") or 1.0
    print(f"{ticker}: rebuilt {rebuilt / bought:.2%}, Trading 212 {actual / bought:.2%} of all shares bought")
    for when, kind, side, status, qty in sorted(fills):
        print(f"  {when} {kind} {side} {status} {qty / bought:+.2%}")


def reconcile(trades: List[Trade], positions, cfg: dict, etfs: Optional[Set[str]],
              factor: Callable[[Trade], float], orders: List[dict]) -> None:
    """Stop if the rebuilt holdings differ from what Trading 212 reports today."""
    if isinstance(positions, dict):
        positions = positions.get("items", [])
    actual: Dict[str, float] = {}
    for p in positions:
        inst = p.get("instrument") or {}
        tk = p.get("ticker") or inst.get("ticker")
        if not is_excluded(tk, inst.get("name", tk), cfg, etfs):
            actual[tk] = float(p.get("quantity", 0))
    rebuilt: Dict[str, float] = {}
    for t in trades:
        sign = 1 if t.side == "BUY" else -1
        rebuilt[t.ticker] = rebuilt.get(t.ticker, 0.0) + sign * t.quantity * factor(t)
    bad = [tk for tk in sorted(set(actual) | set(rebuilt))
           if abs(rebuilt.get(tk, 0.0) - actual.get(tk, 0.0))
           > max(0.01 * abs(actual.get(tk, 0.0)), 1e-4)]
    if bad:
        for tk in bad:
            print_history(tk, orders, rebuilt.get(tk, 0.0), actual.get(tk, 0.0))
        raise SystemExit("Rebuilt holdings do not match Trading 212 for: " + ", ".join(bad)
                         + ". Nothing was published; check corporate actions.")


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

    etfs = None if dump.get("etfs") is None else set(dump["etfs"])
    all_trades = parse_trades(dump["orders"], cfg, warnings, etfs)
    end = pd.Timestamp(today or last_complete_day(datetime.now(timezone.utc)))
    trades = [t for t in all_trades if t.day <= end]
    if not trades:
        raise SystemExit("No filled trades found for the stock-picking sleeve.")

    overrides = cfg.get("yahoo_map", {})
    start = trades[0].day

    tickers = sorted({t.ticker for t in trades})
    meta = {t.ticker: (t.name, t.currency) for t in trades}

    unmapped = []
    for tk in tickers:
        try:
            to_yahoo(tk, overrides)
        except SystemExit:
            unmapped.append(tk)
    if unmapped:   # name them all at once, instead of failing one run at a time
        raise SystemExit("Add these to yahoo_map in data/track_record_config.json: " + ", ".join(unmapped))

    missing = []
    for tk in tickers:
        try:
            prices(to_yahoo(tk, overrides), start.date())
        except RuntimeError:
            missing.append(f"{tk} ({meta[tk][0]})")
    if missing:   # Trading 212 can keep a company's old symbol
        raise SystemExit("No Yahoo prices; add the current symbol to yahoo_map: " + ", ".join(missing))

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
    if (end - calendar[-1]).days > 5:
        raise SystemExit(f"Benchmark prices stop on {calendar[-1].date()}; not publishing stale data.")
    # Make sure trade days that fall on benchmark holidays are not lost.
    calendar = calendar.union(pd.DatetimeIndex(sorted({t.day for t in trades}))).unique().sort_values()

    def on_calendar(s: pd.Series) -> pd.Series:
        """Last known quote for every calendar day (the first one, if none is earlier)."""
        return s.reindex(s.index.union(calendar)).ffill().bfill().reindex(calendar)

    # Holdings in split-adjusted shares, valued in EUR.
    value = pd.DataFrame(0.0, index=calendar, columns=tickers)
    unit_eur: Dict[str, pd.Series] = {}   # price of one split-adjusted share, in EUR
    quotes: Dict[str, dict] = {}
    for tk in tickers:
        ysym = to_yahoo(tk, overrides)
        raw = prices(ysym, start.date())
        raw = raw[raw.index <= end]
        if raw.empty:
            raise SystemExit(f"No usable prices for {tk} ({ysym}).")
        px = on_calendar(raw)
        sp = splits(ysym)
        qty = pd.Series(0.0, index=calendar)
        for t in (x for x in trades if x.ticker == tk):
            adj_qty = t.quantity * split_factor_after(sp, t.day)
            sign = 1 if t.side == "BUY" else -1
            qty[qty.index >= t.day] += sign * adj_qty
        cur = meta[tk][1]
        rate = 1.0 if cur == "EUR" else on_calendar(fx[cur])
        unit_eur[tk] = px / rate
        qty[qty.abs() < 1e-6] = 0.0   # rounding left over after selling a whole position
        value[tk] = qty.clip(lower=0) * unit_eur[tk]
        if qty.iloc[-1] > 0:
            if (end - raw.index[-1]).days > 7:
                raise SystemExit(f"Prices for {tk} stop on {raw.index[-1].date()}; not publishing.")
            quotes[tk] = {"price": round(float(raw.iloc[-1]), 2),
                          "change": round(float(raw.iloc[-1] / raw.iloc[-2] - 1), 4) if len(raw) > 1 else None}

    def factor(t: Trade) -> float:
        return split_factor_after(splits(to_yahoo(t.ticker, overrides)), t.day)

    cost_ratio = check_trade_values(
        trades, lambda t: t.quantity * factor(t) * float(unit_eur[t.ticker][t.day]))
    if dump.get("positions") is not None:
        reconcile(all_trades, dump["positions"], cfg, etfs, factor, dump["orders"])
        broker = sum(float((p.get("walletImpact") or {}).get("currentValue") or 0)
                     for p in dump["positions"]
                     if not is_excluded((p.get("instrument") or {}).get("ticker"),
                                        (p.get("instrument") or {}).get("name", ""), cfg, etfs))
        if broker:   # last close against live prices, so a few percent apart is normal
            print(f"Rebuilt value is {value.iloc[-1].sum() / broker:.2%} of what Trading 212 shows now.")

    total = value.sum(axis=1)

    buys = pd.DataFrame(0.0, index=calendar, columns=tickers)
    sells = pd.DataFrame(0.0, index=calendar, columns=tickers)
    for t in trades:
        (buys if t.side == "BUY" else sells).loc[t.day, t.ticker] += t.eur_value

    divs = pd.DataFrame(0.0, index=calendar, columns=tickers)
    for d in dump.get("dividends", []):
        tk = d.get("ticker") or (d.get("instrument") or {}).get("ticker")
        name = (d.get("instrument") or {}).get("name", tk)
        if tk not in tickers or is_excluded(tk, name, cfg, etfs):
            continue
        paid = d.get("paidOn")
        if not paid:
            continue
        day = pd.Timestamp(datetime.fromisoformat(paid.replace("Z", "+00:00")).date())
        amount = d.get("amountInEuro", d.get("amount", 0.0))
        pos = calendar.searchsorted(day)
        if pos < len(calendar):
            divs.iloc[pos, tickers.index(tk)] += float(amount)

    # Daily time-weighted return in EUR. Buys count at the start of the day and
    # sales at the end:  r_t = (V_t + S_t + D_t - V_{t-1} - B_t) / (V_{t-1} + max(B_t - S_t, 0))
    # Only the net purchase is new capital: when a sale pays for a purchase, it is the
    # same money, and counting it twice would shrink that day's return.
    # A contribution that is large next to a small portfolio then cannot distort
    # the return, which it would if it were only divided by yesterday's value.
    prev = value.shift(1).fillna(0.0)
    bought, sold = buys.sum(axis=1), sells.sum(axis=1)
    capital = prev.sum(axis=1) + (bought - sold).clip(lower=0)
    capital = capital.where(capital > 1e-9, bought)   # first purchase sold on the same day
    gain = value + sells + divs - prev - buys
    active = capital > 1e-9
    daily = gain[active].div(capital[active], axis=0).reindex(calendar).fillna(0.0)
    r = daily.sum(axis=1)
    port_idx = 100 * (1 + r).cumprod()

    # Each position's daily contribution, scaled by the index level before that day,
    # adds up exactly to the cumulative return.
    level = port_idx.shift(1).fillna(100.0) / 100
    contribution = daily.mul(level, axis=0).sum()

    b = on_calendar(bench)
    bench_idx = 100 * b / b.iloc[0]

    # A second index for context only; every comparison is made against the benchmark.
    context_idx = None
    if cfg.get("context"):
        c = on_calendar(prices(cfg["context"]["yahoo"], start.date()))
        context_idx = 100 * c / c.iloc[0]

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

    risk_free = float(cfg.get("risk_free_annual", 0.0))

    def risk(returns: pd.Series) -> tuple:
        """Annualised volatility and Sharpe ratio from daily returns."""
        returns = returns.iloc[1:]
        if len(returns) < MIN_DAYS_FOR_RISK:
            return None, None
        vol = float(returns.std() * math.sqrt(TRADING_DAYS))
        if vol < 1e-9:
            return None, None
        return round(vol, 4), round((float(returns.mean()) * TRADING_DAYS - risk_free) / vol, 2)

    vol, sharpe = risk(r)
    bench_vol, bench_sharpe = risk(bench_idx.pct_change().fillna(0.0))

    monthly_p = port_idx.resample("ME").last()
    monthly_b = bench_idx.resample("ME").last()
    first_p = pd.Series([100.0], index=[calendar[0] - pd.Timedelta(days=1)])
    monthly_c = None
    if context_idx is not None:
        monthly_c = pd.concat([first_p, context_idx.resample("ME").last()]).pct_change().dropna()
    monthly_p = pd.concat([first_p, monthly_p]).pct_change().dropna()
    monthly_b = pd.concat([first_p, monthly_b]).pct_change().dropna()
    monthly = [
        {
            "month": idx.strftime("%Y-%m"),
            "portfolio": round(float(monthly_p[idx]), 5),
            "benchmark": round(float(monthly_b[idx]), 5),
            **({} if monthly_c is None else {"context": round(float(monthly_c[idx]), 5)}),
        }
        for idx in monthly_p.index
    ]

    last_day = calendar[-1]
    latest = value.iloc[-1]
    allocation = [
        {"ticker": to_yahoo(tk, overrides).split(".")[0], "name": meta[tk][0],
         "weight": round(float(latest[tk] / total.iloc[-1]), 4), **quotes[tk]}
        for tk in tickers if latest[tk] > 0
    ]
    allocation.sort(key=lambda a: a["weight"], reverse=True)

    contributions = [
        {"ticker": to_yahoo(tk, overrides).split(".")[0], "name": meta[tk][0],
         "contribution": round(float(contribution[tk]), 5), "held": bool(latest[tk] > 0),
         "first": min(t.day for t in trades if t.ticker == tk).strftime("%Y-%m-%d"),
         "last": max(t.day for t in trades if t.ticker == tk).strftime("%Y-%m-%d")}
        for tk in tickers
    ]
    contributions.sort(key=lambda c: c["contribution"], reverse=True)

    series = [
        {"date": d.strftime("%Y-%m-%d"), "portfolio": round(float(p), 2), "benchmark": round(float(bm), 2)}
        for d, p, bm in zip(calendar, port_idx, bench_idx)
    ]
    context = None
    if context_idx is not None:
        for point, level_c in zip(series, context_idx):
            point["context"] = round(float(level_c), 2)
        context_vol, context_sharpe = risk(context_idx.pct_change().fillna(0.0))
        context = {
            "name": cfg["context"]["name"],
            "short": cfg["context"]["short"],
            "return": round(float(context_idx.iloc[-1] / 100 - 1), 5),
            "max_drawdown": round(max_drawdown(context_idx), 5),
            "volatility": context_vol,
            "sharpe": context_sharpe,
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": last_day.strftime("%Y-%m-%d"),
        "inception": calendar[0].strftime("%Y-%m-%d"),
        "live_since": cfg.get("live_since"),
        "method": "Daily time-weighted return in EUR, net of fees, dividends included; "
                  "contributions do not affect the return."
                  + (" Free shares given by the broker are left out." if cfg.get("exclude_tickers") else ""),
        "benchmark": cfg["benchmark"]["name"],
        "context": context,
        "summary": {
            "portfolio_return": round(float(port_cum), 5),
            "benchmark_return": round(float(bench_cum), 5),
            "excess_return": round(float(port_cum - bench_cum), 5),
            "portfolio_annualised": None if annualise(port_cum) is None else round(annualise(port_cum), 5),
            "benchmark_annualised": None if annualise(bench_cum) is None else round(annualise(bench_cum), 5),
            "volatility": vol,
            "benchmark_volatility": bench_vol,
            "sharpe": sharpe,
            "benchmark_sharpe": bench_sharpe,
            "risk_free": risk_free,
            "max_drawdown": round(max_drawdown(port_idx), 5),
            "benchmark_max_drawdown": round(max_drawdown(bench_idx), 5),
            "beta": None if beta is None else round(beta, 2),
            "months_ahead": sum(m["portfolio"] > m["benchmark"] for m in monthly),
            "months": len(monthly),
            "positions": len(allocation),
            "trades": sum(t.eur_value > 0 for t in trades),
            "days": int(days),
        },
        "allocation": allocation,
        "contribution": contributions,
        "monthly": monthly,
        "series": series,
    }
    return Result(payload=payload, warnings=warnings, cost_ratio=cost_ratio)


# --------------------------------------------------------------------------- #
def check_prices(cfg: dict) -> None:
    """Confirm the price source answers for the benchmark, the FX rate and the listed tickers."""
    since = last_complete_day(datetime.now(timezone.utc)) - timedelta(days=30)
    for sym in [cfg["benchmark"]["yahoo"], *([cfg["context"]["yahoo"]] if cfg.get("context") else []), "EURUSD=X", *cfg.get("check_tickers", [])]:
        s = yahoo_prices(sym, since)
        print(f"{sym}: {len(s)} closes, last {s.index[-1].date()} at {s.iloc[-1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", help="Path to a saved API dump (JSON) instead of calling the API")
    ap.add_argument("--save-dump", help="Also save the raw API dump here (never commit it)")
    ap.add_argument("--check-prices", action="store_true", help="Only test the price source")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text())
    if args.check_prices:
        check_prices(cfg)
        return

    if args.offline:
        dump = json.loads(Path(args.offline).read_text())
    else:
        key, secret = os.environ.get("T212_API_KEY"), os.environ.get("T212_API_SECRET")
        if not key or not secret:
            raise SystemExit("Set T212_API_KEY and T212_API_SECRET (GitHub Actions secrets).")
        dump = T212Client(key, secret).dump()
        if args.save_dump:
            Path(args.save_dump).write_text(json.dumps(dump))

    # The live record starts with the first run on the published branch, not with a trial.
    first_live_run = not cfg.get("live_since") and os.environ.get("GITHUB_REF_NAME") == "main"
    if first_live_run:
        cfg["live_since"] = last_complete_day(datetime.now(timezone.utc)).isoformat()

    result = build(dump, cfg)
    if first_live_run:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
    OUTPUT_PATH.write_text(json.dumps(result.payload, indent=2) + "\n")
    s = result.payload["summary"]
    print(f"Track record updated to {result.payload['as_of']}: "
          f"portfolio {s['portfolio_return']:+.2%} vs benchmark {s['benchmark_return']:+.2%}")
    # Tickers only: this log is public.
    measured = {c["ticker"] for c in result.payload["contribution"]}
    seen = {(o.get("order") or {}).get("ticker") for o in dump["orders"] if o.get("fill")} - {None}
    etfs = None if dump.get("etfs") is None else set(dump["etfs"])
    names = {(o["order"].get("ticker")): (o["order"].get("instrument") or {}).get("name", "")
             for o in dump["orders"] if o.get("order")}
    left_out = sorted(t for t in seen if is_excluded(t, names.get(t, ""), cfg, etfs))
    print("Measured:", ", ".join(sorted(measured)))
    print("Left out:", ", ".join(left_out) or "nothing")
    print(f"Sanity check: trades are worth {result.cost_ratio:.4f}x their cost at that day's close (median).")
    for w in result.warnings:
        print("WARNING:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
