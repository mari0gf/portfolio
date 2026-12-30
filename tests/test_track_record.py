"""Offline tests: fake API data and fake prices, no network."""
import json
import sys
from datetime import date, datetime, timezone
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
                     "walletImpact": {"currency": "EUR", "netValue": -eur if side == "BUY" else eur}}}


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
    out = tr.build({"orders": orders, "dividends": []}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    # Buys count from the start of the day, so a purchase dilutes that single day's move.
    assert out["summary"]["portfolio_return"] == pytest.approx(0.20, abs=2e-3)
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


def test_etf_excluded_and_dividends_count():
    px = pd.Series(100.0, index=DAYS)
    fx = pd.Series(1.0, index=DAYS)
    orders = [order(DAYS[0].date(), "CCC_US_EQ", "BUY", 1, 100.0),
              order(DAYS[0].date(), "SXR8d_EQ", "BUY", 1, 500.0,
                    name="iShares Core S&P 500 UCITS ETF", cur="EUR")]
    divs = [{"ticker": "CCC_US_EQ", "paidOn": f"{DAYS[30].date()}T00:00:00Z", "amountInEuro": 2.0,
             "instrument": {"name": "Acme Corp"}}]
    prices, splits = make({"CCC": px, "EURUSD=X": fx, "BENCH": linear(10, 10)})
    out = tr.build({"orders": orders, "dividends": divs}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["positions"] == 1
    assert out["summary"]["portfolio_return"] == pytest.approx(0.02, abs=1e-6)


def test_excluded_ticker_leaves_no_trace():
    px, gift = linear(100, 110), linear(10, 30)
    fx = pd.Series(1.0, index=DAYS)
    own = [order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0)]
    given = [order(DAYS[5].date(), "GIFT_US_EQ", "BUY", 4, 4 * gift[DAYS[5]], name="Gift Inc"),
             order(DAYS[20].date(), "GIFT_US_EQ", "SELL", 4, 4 * gift[DAYS[20]], name="Gift Inc")]
    divs = [{"ticker": "GIFT_US_EQ", "paidOn": f"{DAYS[10].date()}T00:00:00Z", "amountInEuro": 2.0,
             "instrument": {"name": "Gift Inc"}}]
    prices, splits = make({"AAA": px, "GIFT": gift, "EURUSD=X": fx, "BENCH": linear(10, 10)})
    cfg = {**CFG, "exclude_tickers": ["GIFT_US_EQ"]}
    with_gift = tr.build({"orders": own + given, "dividends": divs}, cfg, prices, splits,
                         today=DAYS[-1].date()).payload
    without = tr.build({"orders": own, "dividends": []}, cfg, prices, splits,
                       today=DAYS[-1].date()).payload
    assert {**with_gift, "generated_at": ""} == {**without, "generated_at": ""}


def test_last_close_missing_overnight():
    idx = pd.DatetimeIndex(["2026-12-28", "2026-12-29"], tz="Europe/Berlin")
    closes = pd.Series([132.3, float("nan")], index=idx)
    at = lambda day: int(pd.Timestamp(f"{day} 16:36", tz="UTC").timestamp())
    fill = lambda **meta: tr.fill_last_close(closes, meta).iloc[-1]
    assert fill(regularMarketPrice=131.5, regularMarketTime=at("2026-12-29")) == 131.5
    assert pd.isna(fill(regularMarketPrice=132.3, regularMarketTime=at("2026-12-28")))   # another day's price
    assert pd.isna(fill())
    done = pd.Series([132.3, 131.0], index=idx)
    assert tr.fill_last_close(done, {"regularMarketPrice": 9, "regularMarketTime": at("2026-12-29")}).iloc[-1] == 131.0


def test_ticker_mapping():
    assert tr.to_yahoo("MSFT_US_EQ", {}) == "MSFT"
    assert tr.to_yahoo("ELF_EQ_US", {}) == "ELF"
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
    out = tr.build({"orders": orders, "dividends": []}, CFG, prices, splits,
                   today=DAYS[-1].date()).payload
    assert out["summary"]["portfolio_return"] == pytest.approx(0.10, abs=1e-3)
    assert out["series"] == sorted(out["series"], key=lambda p: p["date"])


def run(orders, px_map, **dump):
    prices, splits = make({"EURUSD=X": pd.Series(1.0, index=DAYS), "BENCH": linear(50, 55), **px_map})
    return tr.build({"orders": orders, "dividends": [], **dump}, CFG, prices, splits,
                    today=DAYS[-1].date()).payload


def test_switching_companies_does_not_dilute_that_day():
    # AAA jumps 10% and is swapped for BBB at the close: the day's return is 10%, not 5%.
    aaa = pd.Series([100.0 if d < DAYS[40] else 110.0 for d in DAYS], index=DAYS)
    bbb = pd.Series(50.0, index=DAYS)
    out = run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0),
               order(DAYS[40].date(), "AAA_US_EQ", "SELL", 1, 110.0),
               order(DAYS[40].date(), "BBB_US_EQ", "BUY", 2.2, 110.0)], {"AAA": aaa, "BBB": bbb})
    assert out["summary"]["portfolio_return"] == pytest.approx(0.10, abs=1e-6)


def test_large_contribution_does_not_magnify_intraday_move():
    # 100 EUR invested, then 900 EUR bought 1% above that day's close.
    px = pd.Series(100.0, index=DAYS)
    out = run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0),
               order(DAYS[10].date(), "AAA_US_EQ", "BUY", 9, 909.0)], {"AAA": px})
    assert out["summary"]["portfolio_return"] == pytest.approx(1000 / 1009 - 1, abs=1e-5)


def test_contributions_by_position_add_up_to_the_return():
    a, b = linear(100, 150), linear(100, 80)
    out = run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0),
               order(DAYS[0].date(), "BBB_US_EQ", "BUY", 2, 200.0),
               order(DAYS[30].date(), "AAA_US_EQ", "BUY", 1, a.iloc[30]),
               order(DAYS[60].date(), "BBB_US_EQ", "SELL", 2, 2 * b.iloc[60])], {"AAA": a, "BBB": b})
    parts = {c["ticker"]: c for c in out["contribution"]}
    assert sum(c["contribution"] for c in parts.values()) == pytest.approx(
        out["summary"]["portfolio_return"], abs=2e-5)
    assert parts["AAA"]["contribution"] > 0 > parts["BBB"]["contribution"]
    assert not parts["BBB"]["held"] and out["summary"]["positions"] == 1


def test_etf_recognised_without_etf_in_its_name():
    buy = order(DAYS[0].date(), "CCC_US_EQ", "BUY", 1, 100.0)
    px = {"CCC": pd.Series(100.0, index=DAYS)}
    by_name = order(DAYS[0].date(), "SXR8d_EQ", "BUY", 1, 500.0, name="iShares Core S&P 500 (Acc)", cur="EUR")
    assert run([buy, by_name], px)["summary"]["positions"] == 1
    by_type = order(DAYS[0].date(), "ZZZd_EQ", "BUY", 1, 500.0, name="Some fund", cur="EUR")
    assert run([buy, by_type], px, etfs=["ZZZd_EQ"])["summary"]["positions"] == 1


def test_refuses_to_publish_when_holdings_or_prices_do_not_match():
    px = {"AAA": pd.Series(100.0, index=DAYS)}
    buy = [order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0)]
    with pytest.raises(SystemExit, match="do not match"):
        run(buy, px, positions=[{"instrument": {"ticker": "AAA_US_EQ", "name": "Acme"}, "quantity": 2}])
    with pytest.raises(SystemExit, match="Yahoo ticker"):
        run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 10.0)], px)


def test_payload_never_contains_amounts_or_share_counts():
    out = run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 7.7777, 777.77)],
              {"AAA": pd.Series(100.0, index=DAYS)})
    text = json.dumps(out)
    assert "777" not in text and "quantity" not in text


def test_uses_yesterday_until_the_us_market_closes():
    utc = timezone.utc
    assert tr.last_complete_day(datetime(2026, 12, 28, 17, 0, tzinfo=utc)) == date(2026, 12, 27)
    assert tr.last_complete_day(datetime(2026, 12, 28, 22, 37, tzinfo=utc)) == date(2026, 12, 28)


def test_sharpe_and_volatility():
    px = pd.Series([100 * 1.01 ** (i // 2 + i % 2) * 0.995 ** (i // 2) for i in range(len(DAYS))], index=DAYS)
    out = run([order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0)], {"AAA": px})["summary"]
    r = px.pct_change().dropna()
    assert out["volatility"] == pytest.approx(r.std() * 252 ** 0.5, abs=1e-3)
    assert out["sharpe"] == pytest.approx(r.mean() * 252 / (r.std() * 252 ** 0.5), abs=0.01)


def test_dividend_paid_in_shares_adds_them_at_no_cost():
    # 10 shares, one more for free, then everything is sold: a 10% gain and nothing left.
    px = {"AAA": pd.Series(100.0, index=DAYS), "BBB": pd.Series(100.0, index=DAYS)}
    aaa = [order(DAYS[0].date(), "AAA_US_EQ", "BUY", 10, 1000.0),
           order(DAYS[20].date(), "AAA_US_EQ", "BUY", 1, 0.0, ftype="SCRIP_STOCK_DIVIDENDS"),
           order(DAYS[40].date(), "AAA_US_EQ", "SELL", 11, 1100.0)]
    out = run(aaa, px, positions=[])
    assert out["summary"]["portfolio_return"] == pytest.approx(0.10, abs=1e-5)
    assert out["summary"]["trades"] == 2 and out["summary"]["positions"] == 0


def test_context_index_is_shown_but_never_compared():
    buy = [order(DAYS[0].date(), "AAA_US_EQ", "BUY", 1, 100.0)]
    px = {"AAA": linear(100, 120), "NDX": linear(10, 13), "EURUSD=X": pd.Series(1.0, index=DAYS),
          "BENCH": linear(50, 55)}
    prices, splits = make(px)
    cfg = {**CFG, "context": {"yahoo": "NDX", "name": "Nasdaq", "short": "Nasdaq"}}
    out = tr.build({"orders": buy, "dividends": []}, cfg, prices, splits, today=DAYS[-1].date()).payload
    assert out["context"]["return"] == pytest.approx(0.30, abs=1e-4)
    assert out["series"][-1]["context"] == pytest.approx(130, abs=0.01)
    assert out["summary"]["excess_return"] == pytest.approx(0.10, abs=1e-4)
