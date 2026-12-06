# Schedule 13D study: red-team report

Red-team review of the study run under `docs/PREREG_13D.md`, done 2026-12-04 after the
results were in. Code: `scripts/research/13d/red_team_13d.py`. The `edgar` subcommand
made 11 SEC requests. `analyze` and `placebo` use local data only. Every number below
comes from that script's output.

## Bottom line

**The NO-GO verdict stands.** Nothing found changes it. The primary numbers reproduce
exactly from `trades_13d.parquet`, and every timestamp checked matches EDGAR. The one
real data bug (wrong price series for 16 events) moves the primary numbers by a few bps
at most.

The exploratory lead (F1 `d1_pskip` h5) holds up well in-sample. However, it was picked
post hoc, it depends on the first minutes after acceptance, and 71 % of its fills are
extended-hours fills (outside regular trading hours). Its regular-hours part alone is not
significant.

## Findings, ranked by severity

### 1. Data bug: 16 events (1.2 %) are priced with another company's bars

**How it was found.** For each event, recent DERA Form 3/4/5 P/S prices of the subject
company were compared with the Alpaca raw close of the mapped symbol on the same date.
Of 1,352 events that could be checked, 35 were flagged. After reading each one by hand,
16 are genuine errors. The rest have a legitimate explanation: insider purchases at an
IPO or SPAC $10 price, preferred stock, B-shares, or a fund.

**The cause.** For a symbol that a different issuer took over later (through a ticker
change), Alpaca returns that later holder's history:

| symbol | real subject | bars actually served |
|---|---|---|
| AXON (×4) | Axovant | Axon Enterprise (ex-AAXN) |
| CZR (×4) | old Caesars | Eldorado |
| GEN | Genesis Healthcare | Gen Digital / Symantec |
| SGI | Silicon Graphics | Tempur / Somnigroup |
| HZN (×4) | Horizon Global | another issuer's series |
| OSG (×2) | Overseas Shipholding | another issuer's series |

Example: Horizon Global traded around $2–4, but the bars show $55–77. These events
passed the $10 liquidity filter only because of the wrong prices.

`TickerPIT`'s reuse guard does not catch this. It only looks for reuse *before* the event
date, and the PIT mapping itself is correct. The error is in Alpaca's history for the
symbol.

**Effect.** Three primary trades are affected, including the Icahn/CZR 2019 F1 trade.

| config | train, bps (t) | full, bps (t) |
|---|---|---|
| F0 primary | −69.4 (−2.40) → −66.6 (−2.25) | −28.1 → −25.8 |
| F1 primary | +2.8 → +7.3 | +99 → +104 |
| Lead | | +303 → +312 |

**Fix.** Validate each event's price series against DERA prices before using it. The 32
events with no DERA price could not be checked.

### 2. The lead is real in-sample but fragile as a strategy

Selection:
- It was picked post hoc from a 144-config grid.
- Holm p over the 144 configs is 1.0 for every config.
- The Deflated Sharpe probability of the best grid portfolio is 0.756.
- The holdout has only n = 17 trades.

Robustness, F1 `d1_pskip` h5 (n = 55, +303 bps, t 3.51):
- **Costs:** ×3 costs give +250 bps (t 2.89); train at ×3 is t 1.94.
- **Concentration:** the top 5 trades make up 51 % of the summed net excess, and PLAN
  (the Anaplan takeover) alone 30 %. Dropping top-1 / top-3 / top-5 trades leaves
  +253 / +203 / +163 bps (t 3.51 / 3.06 / 2.60).
- **By year:** 8 of 10 years are positive. Excluding 2020 gives +360 bps (t 4.19);
  excluding 2022 gives +222 bps (t 3.17).
- **Clustering:** no two events fall on the same day (51 clusters).

Placebo (same ticker, same time of day, the 20 pre-drawn dates, 299 trades):
- Pooled mean is −29 bps.
- Size-matched to n = 55: p95 = 142 bps, P(mean ≥ actual) = 0.003. The lead passes.
- Using the G5 form of the test (95th percentile of the 20 per-draw means, about 15
  trades each), p95 = 315 bps, above the actual 303. As written, the lead would
  **fail G5**. The cause is one OXY June-2020 placebo trade at +73 %.

Tradeability:
- **Extended hours:** 39 of 55 fills are extended-hours fills. Regular-hours fills alone:
  n = 16, +199 bps, t 1.43.
- **Latency:** delaying entry by 4 minutes (`d5_pskip` h5) gives +235 bps, but train
  falls to +104 bps (t 1.2). `next_open` h5 gives +111 bps.
- **Exit:** the result depends on the exit. OCO ±3 % gives −38 bps, OCO ±5 % +124, h5
  +303. This is the known multi-day drift after activist 13Ds.

Fill selection. Filled F1 events react far more than unfilled ones: day-5 excess is
+735 bps when filled vs +182 when not (at `d1`). The fill gate (volume known at decision
time) picks the high-attention events. That is not look-ahead, but the 46 % fill rate is
part of the rule.

F1 `next_open` OCO ±5 % (n = 119, +85 bps, t 2.17) is weaker:
- ×3 costs: t 1.45
- drop top-5: t 1.45
- excluding 2022: t 1.47

### 3. News often comes before acceptance for F1 RTH and pre-market filings

Raw return in the 30 minutes before acceptance:

| group | 30 min before | 5 min after |
|---|---|---|
| F1 RTH (n = 16) | +101 bps | +318 bps |
| F1 pre-market (n = 29) | +57 bps | |
| non-F1 RTH / AH | +3–6 bps | |

This suggests press releases or media reports sometimes come out before the EDGAR
acceptance. It is not look-ahead, since all entries are after acceptance. It does mean
the reaction path measures from a p0 that already includes part of the move.

### 4. F0 train −69 bps (t −2.4) is real, not a bug

- Gross excess, before any cost, is already −50 bps (t −1.73).
- It is negative for both fill kinds: RTH −49 bps (n = 136), extended hours −116 bps
  (n = 59).
- Exit prices are exact: `sl` = −5.00 %, `tp` = +5.00 %, gap exits at the open.
- Costs are charged as specified: 25 bps in for extended-hours fills, 7 bps out.
- The SPY leg has the correct sign (corr +0.21, mean beta 1.1).
- The economics fit: F0 RTH filings show +80 bps excess at +5 min but only +13 bps by
  day 5, so entering after the pop meets a reversal.
- The holdout +58 bps (t 0.9) is consistent with noise.

## What checked out clean

- **Timestamps.** 11 of 11 EDGAR index pages show "Accepted" equal to the header
  ACCEPTANCE-DATETIME to the second. The sample was PLAN, VRT, BWLD, FRPT, three AH
  filings accepted after 17:30, two night filings, one RTH and one pre-market filing.
  Only 2.4 % of acceptance times have seconds == 0, close to the 1.7 % expected by
  chance.
- **Late filings.** Filings accepted after 17:30 get a next-day filing date (except under
  the 13D 22:00 rule since Dec 2024, e.g. ASTS), but their price reaction starts at
  acceptance: +64 bps at +5 min, vs +63 for AH filings accepted earlier. They are
  disseminated immediately.
- **Look-ahead.** None found:
  - The entry window starts strictly after ceil(t + d).
  - The volume gate uses [start − 5, start).
  - The PIT ticker and the liquidity filter use only data strictly before the
    acceptance date.
  - The p0 bar ends at or before acceptance.
  - Dedupe uses only earlier events.
  - Item 4 and stake come from the filing itself.
  - Every primary activist has `first_year` ≤ 2015 (enforced in code); spot-checked
    Engaged 2014, Corvex 2013, Marcato 2014 and Elliott 2010.
  - Residual risk: the list was curated in 2026, so some hindsight in who counts as
    "primary" remains.
- **Recompute.** All five configs match `tables.md` / `grid.csv` exactly.
- **Hand checks.** Five trades were recomputed from the raw minute and daily files: PLAN,
  VRT, BBWI `sl_gap`, TSE intraday `tp`, HDS pre-market `sl`. Entry VWAP, exit price and
  SPY leg all match to 4 decimals.
- **Survivorship.** Delisted and acquired names are present (TMH, BWLD, ATHN, PLAN).
  Excluded filings are mainly companies that never got a PIT ticker or failed the loose
  liquidity filter: unlisted companies, micro-caps, funds, and foreign private issuers
  (which file no Form 4). The observed bias against F1 is low; the share of foreign
  private issuers was not measured.
- **Capacity (lead).** Median dollar volume in the 5-minute fill window is $564k (p25
  $143k). A $10k order stays at or below 10 % participation in 82 % of trades; $100k
  only in 44 %.
