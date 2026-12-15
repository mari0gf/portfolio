"""Offline tests: fake API data and fake prices, no network."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import track_record as tr  # noqa: E402

DAYS = pd.bdate_range("2026-02-02", "2026-06-30")
CFG = {"benchmark": {"yahoo": "BENCH", "name": "Bench"}, "exclude_etfs": True,
       "exclude_tickers": [], "yahoo_map": {}, "live_since": None}


def linear(start, end):
    return pd.Series([start + (end - start) * i / (len(DAYS) - 1) for i in range(len(DAYS))], index=DAYS)


def order(day, ticker, side, qty, eur, name="Acme Corp", cur="USD", ftype="TRADE"):
    return {"order": {"status": "FILLED", "ticker": ticker, "side": side,
                      "instrument": {"ticker": ticker, "name": name, "currency": cur}},
            "fill": {"type": ftype, "quantity": qty, "filledAt": f"{day}T15:00:00Z",
                     "walletImpact": {"netValue": -eur if side == "BUY" else eur}}}


def make(px_map, split_map=None):
    def prices(sym, since):
        return px_map[sym]
    def splits(sym):
        return (split_map or {}).get(sym, pd.Series(dtype=float))
    return prices, splits


def test_contributions_do_not_change_twr():
    px = linear(100, 120)
    fx = pd.Series(1.0, index=DAYS)
    mid = DAYS[40]
    orders = [order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, px[DAYS[0]]),
              order(mid.date(), "AAA_US_EQ", "BUY", 3, 3 * px[mid])]
    prices, splits = make({"AAA": px, "EURUSD=X": fx, "BENCH": linear(50, 55)})
    out = tr.build({"orders": orders, "dividends": [], "positions": []}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["portfolio_return"] == pytest.approx(0.20, abs=1e-4)
    assert out["summary"]["benchmark_return"] == pytest.approx(0.10, abs=1e-4)
    assert out["allocation"][0]["weight"] == pytest.approx(1.0)


def test_eur_conversion_and_split():
    # Stock flat in USD, EUR strengthens 10% -> EUR return about -9.09%.
    px_raw = pd.Series(200.0, index=DAYS)
    split_day = DAYS[60]
    px_adj = px_raw.copy()
    px_adj[:] = 100.0  # Yahoo history is split-adjusted (2:1)
    fx = linear(1.0, 1.1)
    orders = [order(DAYS[0].date(), "BBB_US_EQ", "BUY", 1, 200.0),
              order(split_day.date(), "BBB_US_EQ", "BUY", 1, 1, ftype="STOCK_SPLIT")]
    splits = {"BBB": pd.Series([2.0], index=[split_day])}
    prices, sp = make({"BBB": px_adj, "EURUSD=X": fx, "BENCH": linear(10, 10)}, splits)
    out = tr.build({"orders": orders, "dividends": [],
                    "positions": [{"ticker": "BBB_US_EQ", "quantity": 2}]}, CFG, prices, sp,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["portfolio_return"] == pytest.approx(1 / 1.1 - 1, abs=1e-4)
    assert not any("mismatch" in w for w in out["warnings"])


def test_etf_excluded_and_dividends_count():
    px = pd.Series(100.0, index=DAYS)
    fx = pd.Series(1.0, index=DAYS)
    orders = [order(DAYS[0].date(), "CCC_US_EQ", "BUY", 1, 100.0),
              order(DAYS[0].date(), "SXR8d_EQ", "BUY", 1, 500.0,
                    name="iShares Core S&P 500 UCITS ETF", cur="EUR")]
    divs = [{"ticker": "CCC_US_EQ", "paidOn": f"{DAYS[30].date()}T00:00:00Z", "amountInEuro": 2.0,
             "instrument": {"name": "Acme Corp"}}]
    prices, splits = make({"CCC": px, "EURUSD=X": fx, "BENCH": linear(10, 10)})
    out = tr.build({"orders": orders, "dividends": divs, "positions": []}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["positions"] == 1
    assert out["summary"]["portfolio_return"] == pytest.approx(0.02, abs=1e-6)


def test_ticker_mapping():
    assert tr.to_yahoo("MSFT_US_EQ", {}) == "MSFT"
    assert tr.to_yahoo("FERe_EQ", {}) == "FER.MC"
    assert tr.to_yahoo("XYZ_EQ", {"XYZ_EQ": "XYZ.PA"}) == "XYZ.PA"
    with pytest.raises(SystemExit):
        tr.to_yahoo("WEIRD", {})


def test_several_trades_same_day():
    px = linear(100, 110)
    fx = pd.Series(1.0, index=DAYS)
    d0 = DAYS[0].date()
    orders = [order(d0, "AAA_US_EQ", "BUY", 1, 100.0), order(d0, "BBB_US_EQ", "BUY", 2, 200.0),
              order(DAYS[50].date(), "AAA_US_EQ", "BUY", 1, px[DAYS[50]]),
              order(DAYS[50].date(), "BBB_US_EQ", "BUY", 1, px[DAYS[50]])]
    prices, splits = make({"AAA": px, "BBB": px, "EURUSD=X": fx, "BENCH": linear(10, 10)})
    out = tr.build({"orders": orders, "dividends": [], "positions": []}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["portfolio_return"] == pytest.approx(0.10, abs=1e-4)
    assert out["series"] == sorted(out["series"], key=lambda p: p["date"])
