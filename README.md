# Mario · Portfolio

Long-term, global, ethically filtered equity portfolio, documented in public.

Live site: GitHub Pages (`index.html`).

## Verified track record

The **Track Record** section is rebuilt automatically every weekday, after the US close, from broker data:

- `scripts/track_record.py` reads the full order and dividend history from the Trading 212 Public API (read-only key), rebuilds the holdings day by day since the first purchase, values them in EUR and computes the **time-weighted return** against the MSCI World (iShares Core MSCI World UCITS ETF Acc, EUR).
- `.github/workflows/track-record.yml` runs it from Monday to Friday and commits `data/track_record.json`. Git history makes every data point and every edit traceable.
- Only percentages are published, never amounts or share counts.
- Nothing is published if the rebuilt holdings differ from what Trading 212 reports, or if a price looks wrong; the last good version stays online.
- Convention: purchases count from the start of the day and sales at the end. This dilutes the move of the day of a contribution slightly, in either direction.
- Risk figures: 252 trading days, 2% risk-free rate (`risk_free_annual` in `data/track_record_config.json`), beta from weekly returns.
- `data/decisions.json` is the decision log. Only entries marked `confirmed` appear on the site.
- The index ETF core is excluded: the record measures the stock-picking sleeve only.
- `exclude_tickers` in the config leaves out shares that were never a portfolio decision, such as the Starbucks and Realty Income shares given for free by the broker. The money from selling them counts as a contribution.

Tests: `pip install -r scripts/requirements.txt pytest && pytest tests`

*Not financial advice. Past performance is not indicative of future results.*
