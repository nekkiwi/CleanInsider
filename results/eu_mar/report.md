# EU MAR Art. 19 director dealings: report

**Verdict: NO-GO** for the pre-registered Swedish designs, 2016–2026
(`docs/PREREG_EU_MAR.md`, commit 8d927ac, made before any return was computed). Insider
purchases carry about +40 bps gross over 5 sessions. Most of that move happens before a
retail trader can enter, and realistic costs take the rest.

Details: [`sources.md`](sources.md) (source matrix), [`prices_brokers.md`](prices_brokers.md)
(price data and brokers), [`fi_se_data.md`](fi_se_data.md) (Swedish register),
[`evidence.md`](evidence.md) (study), [`redteam_results.md`](redteam_results.md) and
[`redteam_timestamps.md`](redteam_timestamps.md). CSVs are in this directory. Code:
`src/research/eu_mar/` and `scripts/research/eu_mar/`.

## Data sources

- **Best: Sweden, Finansinspektionen insynsregister.**
  - Free, with history from 2016-07.
  - The CSV export carries publication timestamps to the second, Stockholm time. An
    earlier "date only" note was corrected in bc15812.
  - Full fields, and it is the legal first public release.
  - Rows become visible 0.5–4 min after their timestamp.
- **Germany, EQS News:** minute-level timestamps, but no free archive to backfill. It can
  only be collected going forward.
- **Norway, Newsweb:** millisecond timestamps since 2010, the next best for research. The
  transaction details are in free text.
- **Other regulators:** see `sources.md`.

## Price data and broker

- **Price data:** free daily bars plus limited free minute history (yfinance). EODHD costs
  about €30/month for 5-minute history since 2020-10. None was bought.
- **Broker:** IBKR Pro is the only suitable API broker. Paper trading requires a funded
  live account.
  - Real-time quotes: about €2/month for Nordic, about €16/month for German.
  - Commissions: about SEK 49 per Stockholm order, €3–5 per Xetra order.
- No accounts were created.

## Evidence (Sweden, PDMR open-market purchases, net excess, bps per trade)

| Design | N | Net | 95 % CI |
|---|---|---|---|
| P1: published out of hours, buy at the next open | 338 | −42 | [−101, +16] |
| P2: published in hours, buy at the same-day close | 1,177 | −45 | [−71, −19] |
| P3: published in hours, first 60-min bar | 425 | −65 | – |

- **No positive result.** None is significantly positive after correcting for 3 tests.
- **Overnight:** the gap to the next open is +60 bps, which an out-of-hours publication
  cannot capture.
- **In hours:** within 1 min of the register timestamp the price moves +45 bps, but on
  only 7 events.

## Red team

- **No errors found:** no look-ahead, mapping or currency errors.
- **Costs were set too high.** The pre-registered costs were about 25–30 bps above
  realistic levels. At realistic costs, P1/P2 are −12/−16 bps: still negative.
- **Survivorship:** delisted names without price data would each need +228–304 bps to flip
  the sign, which is implausible.

## Next step (optional, needs a new pre-registration)

The only open lead is minute-level data collected going forward, for example free yfinance
minute bars plus the register's second-level timestamps. This would show whether an entry
within about 1–5 min of publication keeps part of the move. Expectation: weak, given that
the register lags its own timestamp by 0.5–4 min.
