# Mario · Portfolio

Long-term, global, ethically filtered equity portfolio, documented in public.

Live site: GitHub Pages (`index.html`).

## Verified track record

The **Track Record** section is rebuilt automatically every Saturday from broker data:

- `scripts/track_record.py` reads the full order and dividend history from the Trading 212 Public API (read-only key), rebuilds the holdings day by day since the first purchase, values them in EUR and computes the **time-weighted return** against the S&P 500 (iShares Core S&P 500 UCITS Acc, EUR).
- `.github/workflows/track-record.yml` runs it weekly and commits `data/track_record.json`. Git history makes every data point and every edit traceable.
- Only percentages are published, never amounts.
- `data/decisions.json` is the decision log. Only entries marked `confirmed` appear on the site.
- The index ETF core is excluded: the record measures the stock-picking sleeve only.

Tests: `pip install -r scripts/requirements.txt pytest && pytest tests`

*Not financial advice. Past performance is not indicative of future results.*
