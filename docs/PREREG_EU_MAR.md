# Pre-registration: Swedish PDMR purchases (EU MAR Art. 19) as a near-real-time signal

Written and committed 2026-12-04 **before any price return of any event below was
computed**. The git commit that adds this file is the proof of order. Only outcome-free
facts were inspected beforehand: the register schema, event counts per year, the
publication-hour distribution, the trade-to-publication lag (`results/eu_mar/fi_se_data.md`),
source and price-data availability (`results/eu_mar/sources.md`,
`results/eu_mar/prices_brokers.md`), and which benchmark tickers exist on yfinance.
This is a first look at Swedish returns; no configuration was tuned on them.

Implementation: `src/research/eu_mar/` + `scripts/research/eu_mar/`.
Report: `results/eu_mar/report.md`.

## 1. Data

- **Events:** Finansinspektionen insynsregister (`src/research/eu_mar/fi_se.py`, loader as
  of commit d4d08ab), publications 2016-07-04 .. 2026-11-25 (so every 5-session exit is
  observable by 2026-12-04).
- **Signal time:** `Publiceringsdatum` (second precision, Europe/Stockholm). Sweden uses
  the MAR 19(3) option: FI's publication is the legal public release.
- **Prices:** yfinance daily bars for `.ST` listings (`auto_adjust=False`: raw Open/Close,
  split+dividend factor from `Adj Close / Close`); 60-minute bars for P3 only, whatever
  history yfinance serves on the fetch date (about 730 days).
- **ISIN to ticker:** OpenFIGI (exchange code `SS`, so `.ST`), cross-checked by name.
  Events whose ISIN has no `.ST` price history are dropped and counted (survivorship).
- **Benchmark:** `^OMXSPI` (OMX Stockholm All-Share, price index), same window as the
  trade. If the index Open is missing or equals the prior close on > 20 % of days, the
  benchmark for open entries uses the index close of the previous session instead
  (documented in the report). Excess returns are therefore slightly flattered by index
  dividends (about 5 bps per week); this is stated, not corrected.
- **Calendar:** `exchange_calendars` `XSTO` (holidays, half days).

## 2. Event definition (fixed)

1. Loader dedupe: drop correction rows (`Korrigering = Ja`) and identical transactions
   re-published later; keep the first publication. The `Status` column is current state
   and is never used.
2. Row filters: nature `Förvärv` (acquisition), instrument is a share, not linked to a
   share programme, venue is a trading venue (not `Utanför handelsplats`), currency SEK.
3. Role: `is_ceo or is_cfo` from the loader's classifier (deputies, vice VD, subsidiary
   and regional heads excluded; interim/acting included). Related-party rows (`Närstående`)
   count and are attributed to the PDMR.
4. **Event** = all qualifying rows of one ISIN with the same publication timestamp
   (to the second). Event value = Σ volume × price ≥ **SEK 100,000**.
5. **Issuer cooldown:** per ISIN, an event within 5 sessions after the entry session of an
   earlier qualifying event (traded or not) is dropped.
6. **Universe** (daily bars strictly before the publication date): 20-session median raw
   close × volume ≥ **SEK 10M** with ≥ 15 valid sessions, and last raw close ≥ SEK 2.
7. **Data guards:** drop the event if last raw close / the insider's volume-weighted
   purchase price is outside [0.5, 2] (mapping/currency mismatch). Drop a trade if any day
   in the hold has |adjusted log-return| > 0.4 while |raw log-return| < 0.1 (adjustment
   artifact).
8. **Time split** (by publication time and the XSTO session of that date):
   - **intraday:** trading day and open ≤ t < close − 10 min;
   - **out-of-hours (OOH):** everything else (before open, last 10 min, after close,
     non-trading days).

## 3. Primary hypotheses (family of three, Holm, family-wise α = 0.05, one-sided)

H0 for each: mean net excess return per event ≤ 0.

| id | events | entry | exit |
|---|---|---|---|
| **P1** | OOH | open of the first session after publication (opening auction), T1 | close of T1 + 4 (5 sessions) |
| **P2** | intraday | close of the publication session T0 (closing auction) | close of T0 + 5 |
| **P3** | intraday, 60-min-bar subsample | open of the first 60-min bar starting ≥ publication + 5 min | close of T0 + 5 |

Returns are total returns (raw entry price converted with that day's adjustment factor;
exit on the adjusted close). If prices end before the exit, the position exits at the last
available close and the share of early ends is reported.

## 4. Costs (one-way, charged at entry and exit)

- Commission 5 bps (IBKR fixed, about SEK 49 on a SEK 100k order).
- Spread/impact by 20-session median turnover: ≥ SEK 200M → 10 bps; SEK 50–200M → 25 bps;
  SEK 10–50M → 50 bps.
- P3 entry (within about an hour of news): entry spread component × 1.5.
- Sensitivity (reported, used in the GO rule): all costs × 2.

## 5. Statistics

- Per-event mean net excess, 95 % CI from a block bootstrap over calendar weeks
  (10,000 resamples); one-sided p-value from week-clustered t. Holm over P1–P3.
- Also reported for each P: N, median, hit rate, SD, gross mean, raw (non-excess) net mean,
  mean by half (2016-07..2021-06 / 2021-07..2026-11; P3 by calendar year), cost ×2 mean.

## 6. Decision rule (fixed)

- **GO** (for a forward paper test, not money) if at least one primary hypothesis:
  is Holm-significant; has mean net excess ≥ **+30 bps**; has N ≥ 150 (P3: N ≥ 80);
  is positive in both halves; stays > 0 at costs × 2; and the red-team review finds no
  fatal flaw (timestamp, look-ahead, survivorship, currency, corporate actions).
- **NO-GO** if every primary hypothesis has mean net excess ≤ +10 bps, or every 95 % CI
  upper bound is < +30 bps.
- **INCONCLUSIVE (needs X)** otherwise, including: price coverage of mapped events < 70 %
  in either half; or only P3 passes (short intraday history).

## 7. Secondary analyses (exploratory, no correction, never a basis for GO)

S1 turnover buckets; S2 CEO vs CFO; S3 event value ≥ SEK 1M; S4 own vs related-party;
S5 gross reaction windows: prior close → T0 close (intraday events), last close → T1 open
(OOH overnight gap), cumulative day-1..5 path from entry; S6 by year; S7 thinner universe
SEK 3–10M at 125 bps; S8 Main Market vs First North; S9 placebo: same ISINs, 200 random
dates (±10..250 sessions), same timing class and exit; S10 one-day hold (P1: T1 open → T1
close).
