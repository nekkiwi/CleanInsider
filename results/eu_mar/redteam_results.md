# EU MAR Sweden: red team of the study results

Review of the pre-registered Swedish PDMR study (`docs/PREREG_EU_MAR.md`, run in
ccfa039, report `evidence.md`). The review looks for errors in both directions:
some would hide a real edge (late entry, costs set too high, wrong benchmark) and
some would flatter it. **The pre-registered verdict (NO-GO) stands.** Every number
below that is not in `evidence.md` is **exploratory**. Code:
`scripts/research/eu_mar/redteam_results.py` (reads the study caches and trade
files; the only new fetch is 1-minute yfinance bars for 7 recent events). CSVs:
`results/eu_mar/redteam_*.csv`. bps = 0.01 %. No personal names.

## Summary by severity

| # | check | finding | severity | bias direction |
|---|---|---|---|---|
| 1 | cost realism | The pre-registered round-trip costs (81–105 bps) are about 25–30 bps higher than the public quoted spreads and the high-low estimators suggest. The auction legs (P1 open, P1/P2/P3 exit at the close, P2 entry at the close) arguably pay no spread. **No plausible cost level gives a primary hypothesis a significant +30 bps.** | material, verdict unchanged | against the edge (costs set too high) |
| 7 | reaction timing | Most of the price reaction comes before every pre-registered entry. OOH events: the T1 opening gap is +59 bps excess. Intraday events: +97 bps from the open of the publication-hour bar to the P3 entry. The 1-minute bars for 7 recent events show +45 bps one minute after the FI stamp. | material (design limit, not a code error) | hides a fast-latency edge, which this design cannot test |
| 2 | signal timing | No look-ahead: the signal time is `published_at`, the universe and guard use only earlier bars, half days and DST are handled, and every P3 entry is ≥ pub + 5 min. 7 P1 events were published 0–5 min before the open, which an FI reader probably cannot make. | minor | flatters P1 by about 3 bps |
| 3 | survivorship / mapping | 23 % of the events after cooldown have no `.ST` prices. They are smaller, older and more often First North / Spotlight / NGM. To lift the pooled mean to +30 bps they would need a mean net of +228 bps (P1) or +304 bps (P2). Mapping checks pass (10/10 spot check; 93 % of insider VWAPs fall inside that day's range). | minor | unknown, bounded |
| 6 | benchmark | ^OMXSPI vs the equal-weighted universe differs by ≤ 2 bps. A size-matched benchmark raises gross excess by 2–5 bps. Index dividends (price index) flatter the result by about 6–7 bps. | minor | roughly cancels |
| 5 | corporate actions | No rights / BTA / interim instruments are among the traded events and no splits fall inside a hold. 1 unadjusted spin-off-like drop and few rights-issue overlaps. | minor | slightly against the edge (~2 bps) |
| 4 | currency | The SEK filter works and all 194 traded symbols are quoted in SEK on Yahoo. The non-SEK rows dropped on Stockholm venues come from 26 ISINs, mostly one EUR-quoted preference-share issuer. | none | none |

## 1. Cost realism (decides the verdict)

### 1a. Spread estimates from daily OHLC

For each traded event, over the 60 sessions with volume before the publication
date:

- **Abdi–Ranaldo (2017):** s² = 4·E[(c_t − η_t)(c_t − η_{t+1})] in logs, where η is the mid-range. The window mean is floored at 0 before the square root.
- **Corwin–Schultz (2012):** two-day estimates with the overnight adjustment, floored at 0, then averaged.

Both estimate the full effective spread, so the one-way cost is half of it.
Distinct events: P1 ∪ P2 ∪ P3 (N = 1,517).

| turnover bucket | events | AR median | AR mean | AR = 0 share | CS median | CS mean | one-way AR/2 (mean) | one-way CS/2 (mean) | **assumed one-way** |
|---|---|---|---|---|---|---|---|---|---|
| ≥ SEK 200M | 259 | 19 | 32 | 47 % | 47 | 53 | 16 | 26 | **10** |
| 50–200M | 437 | 14 | 38 | 49 % | 57 | 66 | 19 | 33 | **25** |
| 10–50M | 821 | 26 | 50 | 47 % | 74 | 82 | 25 | 41 | **50** |

All values are full spreads in bps unless labelled one-way. The P3 entry uses the
assumed value × 1.5.

**Public evidence (Nasdaq Nordic, Swedish House of Finance / Hagströmer, January
2022):** the average quoted spread was **9.1 bps for large stocks** and **84.3 bps
for small stocks**. Spreads narrowed somewhat from 2010 to 2022, but the gap
between size segments is far larger than the change over time. No mid-cap or
First North figure was found. Nasdaq offers an auction model to First North
companies whose spread stays above 7 % for two quarters, so the tail is extreme.
Sources:
houseoffinance.se "The retail investment boom and the cost of trading small
stocks" (2023); SNS Research Brief 112 (2025, qualitative: Swedish small and mid
caps are less liquid than US peers, the smallest companies are getting worse); a
Realtid article on the First North auction model.

**Reading:**

- **The estimators are noisy and biased upward for liquid names.** CS puts the ≥ 200M bucket at 47 bps full, against about 9 bps quoted for large caps. AR comes out at exactly 0 for about half of all events.
- **Both estimators put the 10–50M bucket at 25–41 bps one-way, below the assumed 50.** The pre-registered 50 bps one-way is a full small-cap quoted spread charged on each side. This bucket is the most liquid part of the small-cap segment (turnover ≥ SEK 10M a day), so its true half-spread is probably 20–35 bps. The order is SEK ~100k against SEK 10–50M of daily turnover, so impact is small.
- **≥ 200M:** the assumed 10 bps one-way is about twice the public quoted half-spread.
- **50–200M:** the assumed 25 bps is roughly right.
- **Auction legs:** P1 enters in the opening auction, P2 enters in the closing auction, and every trade exits in the closing auction. A marketable auction order pays the uncross price and no half-spread. It still pays impact, which is not zero for a SEK 100k order in a thin small-cap auction.

### 1b. Exploratory nets under other cost levels

Mean net excess per event in bps, with a 4,000-resample week bootstrap 95 % CI and
a one-sided week-clustered p. Holm is not applied.

| cost scenario (one-way spread; commission 5 bps a side) | P1 | P2 | P3 | mean RT cost P1/P2/P3 |
|---|---|---|---|---|
| pre-registered 10/25/50 (×1.5 P3 entry) | −42 [−99, +18] | −45 [−72, −19] | −65 [−112, −13] | 85 / 81 / 105 |
| CS/2 bucket median | −33 [−90, +27] | −38 [−65, −11] | −52 [−99, 0] | 75 / 74 / 92 |
| public half-spread 5/15/30 | −12 [−69, +48] | −16 [−43, +11] | −27 [−73, +26] | 55 / 52 / 67 |
| AR/2 bucket mean | −11 [−69, +48] | −17 [−44, +10] | −25 [−72, +27] | 54 / 53 / 65 |
| AR/2 per event (own estimate) | −15 [−73, +45] | −16 [−43, +12] | −27 [−75, +25] | 58 / 52 / 67 |
| AR/2 bucket median (pulled toward 0 by the zero estimates) | +11 [−46, +70] | +5 [−22, +32] | +3 [−43, +55] | 32 / 31 / 37 |
| **auction legs at commission only** (P3 continuous entry at AR/2 × 1.5) | **+33 [−25, +92], p 0.13** | **+26 [−1, +53], p 0.029** | +14 [−33, +66] | 10 / 10 / 26 |
| auction legs + index dividend correction (≈ −1.2 bps/session) | ≈ +27 | ≈ +19 | ≈ +7 | |

**Answer:** under any realistic cost, between "public half-spread" and "AR mean",
every primary hypothesis is still negative: P1 about −12, P2 about −16, P3 about
−26. A positive result needs the optimistic case of zero spread and zero impact on
the auction legs. Even then P1 reaches +33 with a CI that includes 0 (p = 0.13).
After the total-return index correction P1 is ≈ +27 and P2 ≈ +19, both below the
+30 bps GO threshold, and neither survives Holm.

**The cost assumption is the largest source of bias against the edge, and it
does not flip the verdict.**

By bucket under AR-mean-like costs (`redteam_cost_by_bucket.csv`), the only
striking cell is P1 ≥ 200M at +117 [+13, +219], N = 48. Its mirror, P2 ≥ 200M,
is −55. This is a multiple-comparison hint, not evidence.

## 2. Signal timing and look-ahead

- **Signal time.** `classify_timing` and every entry index use `published_at`, the first publication after `point_in_time` drops corrections and re-publications. `trade_date` is never used for timing. The median gap from the last trade date to publication is 0 calendar days (p90: 3).
- **Session split.** The `exchange_calendars` XSTO schedule has 58 early-close sessions (13:00) from 2016 to 2026, and 104 qualifying events were published on half days. The latest intraday publication on a half day was at 12:41, before the 12:50 cutoff, so half-day afternoons correctly fall into OOH.
- **Universe and guard.** `pre_event_stats` uses `ses.last_before(pub_date)`, so only sessions strictly before the publication date count. This is conservative for evening publications, which do not use their own day's bar. The cost bucket comes from the same pre-publication median. No look-ahead.
- **P3.** 60m bar stamps are tz-aware Europe/Stockholm bar starts. Across 400 symbol files, bars start on the hour from 09 to 17 in both winter and summer time, with no non-zero minutes, so DST is handled. Every P3 entry is ≥ 5.1 min after publication (median 35 min).
- **P2.** The latest publication is 10.5 min before the close. With FI visibility at +0.5–4 min and the closing call opening at 17:25, a closing-auction order is feasible. Events published less than 30 min before the close: N = 46, net +78 (CI includes 0).
- **P1 pre-open publications (flatters the result).** P1 enters in the 09:00 opening auction. 7 events were published 0–5 min before the open, and with the FI visibility lag an order may miss the uncross. They average +110 bps net. Dropping them moves P1 from −42 to −45. Other buckets: 5–15 min before the open N = 17 (+33), 15–60 min N = 38 (+6).
- **Index leg.** The ^OMXSPI daily Open is fine: missing or stale on only 0.7 % of sessions.

**Severity:** minor. Bias: about +3 bps for P1.

## 3. Survivorship and mapping

Events after the cooldown (N = 4,996) by price status:

| status | events | ISINs | Main Market share | First North share | OOH share | median value kSEK | value ≥ 1M | median year |
|---|---|---|---|---|---|---|---|---|
| priced | 3,861 | 642 | 81 % | 16 % | 27 % | 346 | 23 % | 2023 |
| mapped, no `.ST` prices | 930 | 291 | 44 % | 21 % | 27 % | 248 | 15 % | 2021 |
| not mapped by OpenFIGI | 205 | 105 | 48 % | 21 % | 31 % | 237 | 19 % | 2020 |

Mapped-unpriced events by reason: no Yahoo prices 572, no candidate ticker 269,
name mismatch 28. Their venue labels are Nasdaq Stockholm 399, First North 193,
Spotlight / AktieTorget 185, NGM / Nordic SME 135. So the missing events are
largely delisted companies and the smaller-venue companies Yahoo does not carry.
They are smaller and less liquid, so more of them would fail the SEK 10M universe
and they would carry higher costs.

**Bound.** Of the priced events, 39.2 % became P1/P2 trades. Applied to the
unpriced events of each timing class, that gives about 123 extra P1 and 323 extra
P2 trades. To lift the pooled mean net to +30 bps, those trades would need a mean
net of **+228 bps (P1)** or **+304 bps (P2)**. That is 5–7 times the gross excess
of the priced events, so it is implausible.

**Mapping checks:**

- **Spot check.** 10 random P1/P2 trades from all four routes (`redteam_spotcheck.csv`). In every case the Yahoo name matches the FI issuer (name score 1.0), the insider VWAP lies inside that day's [Low, High], and the currency is SEK.
- **All traded events.** The insider VWAP lies inside the trade-date range (±2 %) for 93 % of the `figi_SS` events, 95 % of the composite, 90 % of the successor-ISIN and 94 % of the Yahoo-ISIN routes. The 7 % outside the range (off-book prices or a wrong trade date) average −137 bps net. Without them the pooled P1+P2 net is −37 instead of about −44. This is minor, against the edge.

## 4. Currency

- The SEK filter is applied in `filter_rows`, and all 194 traded symbols have currency SEK in the Yahoo metadata. The [0.5, 2] price guard catches unit mismatches: 49 drops, median close/VWAP ratio 0.31.
- CEO/CFO share buys on venues by currency (rows): SEK 17,899, EUR 879, CAD 56, GBP 37, NOK 31, others ≤ 8.
- The non-SEK rows on Stockholm venues come from 26 ISINs. One EUR-quoted preference-share issuer accounts for 756 rows; a few issuers reported EUR prices for SEK-traded shares. Foreign-venue rows (TSX, Xetra) are correctly excluded.
- Dropping them loses some events but biases nothing.

**Severity:** none.

## 5. Corporate actions and instrument type

- **Instrument type.** Among traded events, the instrument types are `Aktie` (1,338) or missing (177, older notifications). No instrument name matches BTA / BTU / TR / interim / teckningsrätt / uniträtt / rights. The loader's `NON_SHARE_NAME_RE` and the `Förvärv`-only nature filter, which excludes `Teckning`, already keep subscriptions and paid-subscription shares out.
- **Splits and dividends.** No split falls inside any hold. Dividends fall inside 9 / 62 / 22 holds (P1 / P2 / P3) and are handled by `Adj Close`.
- **Rights issues.** Yahoo seldom encodes them: only 6 of 300 split events in the cache have a fractional factor. Rights ex-dates are therefore mostly unadjusted and show up as negative returns, against the edge.
- **Holds near issuer subscriptions.** 7 P1 and 30 P2 holds are within ±60 days of an issuer's `Teckning` rows. Gross: P1 +465 (N = 7), P2 −49. Without them, P1 net is −51 and P2 −43.
- **Gap-downs below −15 % at an open during a hold (6 trades).** Most are real news: a 2016 profit warning, February 2022 Russia exposure. One looks like an unadjusted distribution: an investment company's shares on 2019-11-08, consistent with the in-kind share distribution of that period, at −19 % gross. Removing it adds about +1.6 bps to P2.
- **Early ends and the adjustment-artifact guard.** No early ends (0 %), and the artifact guard dropped 0 trades.
- **Insider VWAP far from the market.** Events with last close / VWAP in (1.25, 2] are probably not open-market prices (N = 6, −791 bps). They pass the pre-registered guard. Tightening the guard to [0.8, 1.25] would help the edge by a few bps.

**Severity:** minor. Bias: slightly against the edge.

## 6. Benchmark (gross, exploratory)

| | P1 | P2 |
|---|---|---|
| raw stock total return | +50 [−30, +129] | +46 [+1, +89] |
| excess vs ^OMXSPI (as reported) | +43 [−15, +102] | +36 [+9, +63] |
| excess vs equal-weighted universe mean | +42 | +38 |
| excess vs universe median | +50 | +44 |
| excess vs equal-weighted same turnover bucket | +46 [−8, +98] | +41 [+14, +68] |
| ^OMXSPI minus equal-weighted universe | −0.5 | +1.9 |

The universe benchmark is every cached `.ST` symbol in the study universe at the
entry date (pre-entry median turnover ≥ SEK 10M, price ≥ SEK 2), excluding the
event stock, over the same entry and exit, with returns clipped at ±50 %.

**Reading:**

- Small caps did not drift away from the index over these windows. A size-matched benchmark adds 2–5 bps of gross excess, and the median benchmark adds 7–8 bps, but a median is not a tradable benchmark.
- ^OMXSPI is a price index. A total-return benchmark (yield about 3 %) would remove about 6–7 bps over a 5–6 session hold.
- Net effect ≈ 0.

**Severity:** minor.

## 7. Reaction timing (descriptive)

**OOH events (P1 set), by publication time.** Gap = prior close → T1 open,
excess vs the index Open.

| publication | N | gap excess | T1 open → close excess | P1 gross | P1 net | share ≥ 200M |
|---|---|---|---|---|---|---|
| trading day 17:20–22:00 | 162 | +61 | +25 | +9 | −79 | 10 % |
| trading day after 22:00 | 30 | +43 | +72 | +109 | +31 | 13 % |
| pre-open, same day | 96 | +63 | +102 | +76 | −7 | 16 % |
| non-trading day | 45 | +58 | +23 | +35 | −44 | 24 % |

- **Evening publications.** The whole reaction (+61 bps) is in the overnight gap; after the T1 open only +9 bps of gross excess remains over the hold. Prior close → T1+4 totals +71 bps gross. The gap could only be captured on a venue that trades Swedish shares in the evening: Tradegate, gettex or Lang & Schwarz until 22:00 CET.
- **Why that is not testable here.**
  - Those venues quote mainly large caps. Only 17 evening events are in the ≥ 200M bucket (gap +67).
  - Off-hours market-maker quotes on Nordic names tend to be wide and may already move on the FI release, which is the same public information.
  - Historical quote and trade data for those venues is not free (Tradegate offers only recent daily statistics), so whether the gap can be captured cannot be tested here.
  - Feasibility: low, N small.
- **Intraday events (P3 set, 60m bars).**
  - Prior close → open of the publication-hour bar: **−77 bps** (hit 39 %).
  - Publication-hour bar open → P3 entry: **+97 bps** [+82, +113], hit 78 %. It is the same whether publication came ≤ 15 min after the bar start (+99, N = 115) or later (+97).
  - P3 entry → T0+5: +40 gross.
  - In short, insiders buy after an intraday drop, and the rebound happens in the hour of publication, before even the P3 entry. P2 enters at the close, well after it.
- **1-minute bars** (yfinance keeps them about 30 days; the 7 P2 events published 2026-11-05..25). Mean raw return from the last 1m close ≥ 1 min before the FI stamp:

  | to | mean | median | share > 0 |
  |---|---|---|---|
  | +1 min | +45 | +31 | 71 % |
  | +5 min | +47 | +31 | 100 % |
  | +15 min | +58 | +57 | 86 % |
  | +60 min | +62 | +24 | 71 % |
  | same-day close | +6 | −19 | 43 % |

  This is anecdotal (N = 7). It suggests the jump comes within about a minute of the stamp, which is about the FI visibility lag measured in `redteam_timestamps.md` (0.5–4 min). Part of the hour's move could also be the insider's own same-day buying, or a liquidity rebound, rather than information.

**Implication.** Every pre-registered entry comes after most of the reaction,
which biases the study against an edge that might exist at seconds-to-minutes
latency. This is a design limit, not an error: the PREREG chose auction and 60m
entries on purpose. Testing a fast-latency edge would need a new pre-registration
with forward-collected 1-minute (or tick) data, entry at FI visibility + ~1 min,
and continuous-market costs (a half-spread, at the 10–50M bucket's 20–35 bps
one-way). In the 1m anecdote the move by +1 to +5 min is already +45 bps, so the
remaining capturable part may be small.

## Does anything flip the NO-GO?

No.

- **Costs.** The largest bias against the edge is the cost assumption, about 25–30 bps too high per round trip. At realistic costs every primary hypothesis is still negative: P1 −12, P2 −16, P3 −26. Only the zero-spread, zero-impact auction case brings P1 to +33 (CI [−25, +92]) and P2 to +26. After the index dividend correction both are below +30, and neither survives Holm.
- **Errors that flatter the edge** (pre-open P1 entries, price-index benchmark) are small, about 3–7 bps.
- **Survivorship** cannot plausibly flip the verdict.
- **The only open lead** is the reaction within minutes of FI publication. It is a new hypothesis that would need its own pre-registration and forward-collected data; it does not reinterpret this study.
