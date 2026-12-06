# EU MAR Sweden: pre-registered PDMR purchase study, evidence

Run of `docs/PREREG_EU_MAR.md` (committed 8d927ac before any return was computed). Code: `src/research/eu_mar/{events_se,prices,study}.py`, `scripts/research/eu_mar/run_study.py` (+ `analyze_study.py`), tests `tests/research/eu_mar/`. Data: FI insynsregister (parsed 2026-12-04), yfinance daily/60m bars and OpenFIGI fetched 2026-12-04. All numbers are per-event means; bps = 0.01 %. No personal names are reported.

## 1. Funnel

| step | n |
|---|---|
| register rows (raw) | 170949 |
| point-in-time rows | 155645 |
| in publication window | 155264 |
| nature Förvärv | 88916 |
| instrument is a share | 78822 |
| not linked to a share programme | 74774 |
| trading venue (not off-venue) | 64310 |
| currency SEK | 62648 |
| volume unit Antal (shares) | 62335 |
| CEO or CFO | 17784 |
| volume and price present, > 0 | 17777 |
| events (ISIN x publication second) | 11893 |
| events with value >= SEK 100k | 6359 |
| after issuer cooldown (5 sessions) | 4996 |
| OpenFIGI mapped the ISIN | 4566 |
| with .ST daily prices before publication | 3861 |
| >= 15 valid sessions of 20 | 3829 |
| + median turnover >= SEK 10M | 1578 |
| + last raw close >= SEK 2 (universe) | 1571 |
| + price guard [0.5, 2] vs insider VWAP | 1522 |

Cooldown dropped 1363 of 6359 qualifying events. Mapping source of priced events: figi_SS 2553, yahoo_isin 984, successor_isin 232, figi_composite 92.

Final event set (universe + price guard): 1522 events (339 OOH, 1183 intraday). Trades: P1 N = 338, P2 N = 1177, P3 N = 425.

Trade-level drops after the event funnel:

- P1: no_index 1
- P2: no_index 6
- P3: before_60m_history 4, no_60m_bar_after_pub 28, no_60m_data 1, no_index 1

## 2. Price coverage

Coverage = events (after cooldown) whose ISIN OpenFIGI maps AND that have a `.ST` daily history with at least one bar in the 20 sessions before publication, divided by mapped events. PREREG rule: < 70 % in either half caps the verdict at INCONCLUSIVE.

| half | events | mapped | mapped_and_priced | priced_any_route | priced_of_mapped | priced_of_all |
|---|---|---|---|---|---|---|
| H1 2016-07..2021-06 | 1814 | 1552 | 1113 | 1244 | 71.7 % | 68.6 % |
| H2 2021-07..2026-11 | 3182 | 3014 | 2523 | 2617 | 83.7 % | 82.2 % |

| year | events | mapped | mapped_and_priced | priced_any_route | priced_of_mapped | priced_of_all |
|---|---|---|---|---|---|---|
| 2016 | 103 | 86 | 55 | 62 | 64.0 % | 60.2 % |
| 2017 | 301 | 240 | 163 | 191 | 67.9 % | 63.5 % |
| 2018 | 393 | 327 | 233 | 262 | 71.3 % | 66.7 % |
| 2019 | 344 | 306 | 223 | 249 | 72.9 % | 72.4 % |
| 2020 | 428 | 376 | 278 | 306 | 73.9 % | 71.5 % |
| 2021 | 527 | 477 | 345 | 365 | 72.3 % | 69.3 % |
| 2022 | 608 | 560 | 464 | 484 | 82.9 % | 79.6 % |
| 2023 | 558 | 525 | 424 | 437 | 80.8 % | 78.3 % |
| 2024 | 532 | 500 | 418 | 441 | 83.6 % | 82.9 % |
| 2025 | 619 | 596 | 534 | 555 | 89.6 % | 89.7 % |
| 2026 | 583 | 573 | 499 | 509 | 87.1 % | 87.3 % |

Coverage rule satisfied: **True**.

## 3. Benchmark and data checks

- `^OMXSPI` daily Open missing or equal to the previous close on 0.7 % of sessions 2016-07..2026-12 -> prior-close fallback for open entries: **False**.
- Excess returns use the price index (no dividends): flattered by about 5 bps per week (stated, not corrected).
- yfinance `Close`/`Open` with `auto_adjust=False` are split-adjusted, not dividend-adjusted (verified: INVE-B.ST 4:1 split 2021-05-19, Close 186.25 -> 184.46 across the split with Stock Splits = 4; ERIC-B.ST 1:5 reverse split 2008-06-02, Stock Splits = 0.2). Raw close is rebuilt as Close x product of later split ratios; volume is split-adjusted too, so Close x Volume is the raw SEK turnover.
- 60m bars: stamps are bar start, Europe/Stockholm, first bar 09:00; P3 entry = open of the first bar starting >= publication + 5 min and before the session close (XSTO, half days close 13:00).

## 4. Primary results (PREREG section 3, one-sided, Holm over P1-P3)

|  | N | weeks | gross excess | net excess | 95 % CI (week bootstrap) | p (week-clustered t) | Holm p | median | hit | SD | raw net | costs x2 | early end | by half (P3: by year) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 338 | 223 | +43 | -42 | [-101, +16] | 0.921 | 1.000 | -24 | 47.6 % | +510 | -35 | -126 | 0.0 % | H1 2016-07..2021-06: -60 (N 104); H2 2021-07..2026-11: -34 (N 234) |
| P2 | 1177 | 386 | +36 | -45 | [-71, -19] | 1.000 | 1.000 | -52 | 43.0 % | +452 | -35 | -126 | 0.0 % | H1 2016-07..2021-06: -54 (N 397); H2 2021-07..2026-11: -41 (N 780) |
| P3 | 425 | 123 | +40 | -65 | [-112, -12] | 0.994 | 1.000 | -78 | 40.2 % | +535 | -24 | -170 | 0.0 % | 2024: +14 (N 113); 2025: -111 (N 157); 2026: -76 (N 155) |

Robustness, not part of the decision rule: the same trades split by mapping route (pre-registered OpenFIGI `SS` line vs other routes: composite ticker, Yahoo ISIN search, successor ISIN).

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 OpenFIGI SS | 295 | 38.2 | -46.6 | -107.8 | 9.8 | 0.938 | 0.464 |
| P1 other routes | 43 | 73.5 | -9.8 | -194.1 | 156.2 | 0.542 | 0.558 |
| P2 OpenFIGI SS | 958 | 41.3 | -39.0 | -68.7 | -10.8 | 0.995 | 0.441 |
| P2 other routes | 219 | 12.5 | -72.2 | -133.0 | -6.7 | 0.987 | 0.384 |
| P3 OpenFIGI SS | 382 | 51.9 | -52.6 | -106.5 | 5.4 | 0.965 | 0.414 |
| P3 other routes | 43 | -63.1 | -173.7 | -296.7 | -49.6 | 0.994 | 0.302 |

P3 entry delay after publication: median 35 min, p90 59 min (60m bar grid).

## 5. Decision rule (PREREG section 6, applied mechanically)

|  | holm_sig | mean>=30bps | N_min | pos_all_halves | x2>0 | all |
|---|---|---|---|---|---|---|
| P1 | no | no | yes | no | no | no |
| P2 | no | no | yes | no | no | no |
| P3 | no | no | yes | no | no | no |

- NO-GO (a) every mean net excess <= +10 bps: True; (b) every CI upper bound < +30 bps: True.
- Coverage >= 70 % in both halves: True.

**Verdict: NO-GO: every primary mean net excess <= +10 bps; every 95 % CI upper bound < +30 bps.**

A GO additionally needs the red-team review (timestamp, look-ahead, survivorship, currency, corporate actions); it has not run yet.

## 6. Secondary analyses (EXPLORATORY: no correction, never a basis for GO)

Net excess in bps; CI from a 2,000-resample week bootstrap; one-sided week-clustered p. P1 = OOH events (T1 open -> T1+4 close), P2 = intraday events (T0 close -> T0+5 close).

### S1 turnover / cost bucket

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 10-50M | 195 | 19.6 | -90.4 | -181.8 | -11.9 | 0.983 | 0.441 |
| P1 50-200M | 95 | 38.2 | -21.8 | -110.3 | 69.0 | 0.687 | 0.463 |
| P1 >=200M | 48 | 145.5 | 115.5 | 13.8 | 218.3 | 0.019 | 0.646 |
| P2 10-50M | 624 | 38.8 | -71.2 | -110.6 | -30.0 | 1.000 | 0.407 |
| P2 50-200M | 342 | 68.9 | 8.9 | -30.8 | 50.7 | 0.333 | 0.503 |
| P2 >=200M | 211 | -25.7 | -55.7 | -103.2 | -13.5 | 0.992 | 0.379 |

### S2 CEO vs CFO (event role)

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 CEO | 245 | 42.8 | -42.5 | -100.5 | 15.8 | 0.923 | 0.478 |
| P1 CFO | 91 | 39.7 | -43.1 | -197.7 | 97.3 | 0.716 | 0.473 |
| P1 both | 2 | 168.5 | 83.5 | -147.6 | 314.6 | 0.390 | 0.5 |
| P2 CEO | 840 | 22.9 | -58.1 | -93.2 | -25.6 | 1.000 | 0.417 |
| P2 CFO | 334 | 66.9 | -15.0 | -59.4 | 26.8 | 0.756 | 0.458 |
| P2 both | 3 | 253.3 | 203.3 | 83.1 | 416.8 | 0.099 | 1.0 |

### S3 event value >= SEK 1M

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 value >= 1M | 122 | 126.4 | 42.4 | -28.4 | 116.8 | 0.131 | 0.541 |
| P2 value >= 1M | 398 | 38.9 | -35.8 | -84.1 | 13.4 | 0.931 | 0.46 |
| P1 value < 1M | 216 | -4.6 | -89.5 | -162.3 | -19.1 | 0.991 | 0.44 |
| P2 value < 1M | 779 | 34.4 | -50.0 | -80.5 | -18.3 | 0.999 | 0.415 |

### S4 own account vs related-party-only events

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 own (any own row) | 297 | 31.2 | -51.6 | -113.5 | 10.7 | 0.948 | 0.475 |
| P1 related-only | 41 | 126.2 | 28.2 | -113.7 | 176.8 | 0.355 | 0.488 |
| P2 own (any own row) | 1060 | 41.8 | -37.6 | -65.3 | -8.1 | 0.996 | 0.437 |
| P2 related-only | 117 | -16.6 | -113.8 | -203.6 | -30.6 | 0.994 | 0.368 |

### S5 reaction windows (gross, means)

| window | N | raw | excess |
|---|---|---|---|
| intraday events (P2 set): prior close -> T0 close | 1177 | +21 | +28 |
| OOH events (P1 set): last close -> T1 open (overnight gap) | 338 | +51 | +59 (vs index Open) |
| P3 subsample: prior close -> P3 entry (60m bar open) | 425 | +24 | +29 |
| P3 subsample: P3 entry -> T0 close | 425 | +12 | +11 |

Cumulative gross excess from entry (bps), mean path:

| close of | P1 | P2 |
|---|---|---|
| day 1 | 53.0 | 35.3 |
| day 2 | 64.6 | 43.6 |
| day 3 | 60.0 | 36.7 |
| day 4 | 67.1 | 36.2 |
| day 5 | 42.3 | 35.6 |

P1 day 1 = close of T1 (entry at T1 open); P2 day k = close of T0 + k (entry at T0 close).

### S6 by publication year

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 2016 | 5 | -907.3 | -1017.3 | -1934.9 | -192.7 | 0.895 | 0.0 |
| P1 2017 | 12 | 21.9 | -41.5 | -185.5 | 81.2 | 0.719 | 0.333 |
| P1 2018 | 24 | 88.5 | 4.7 | -177.9 | 142.2 | 0.477 | 0.625 |
| P1 2019 | 17 | -8.3 | -104.8 | -246.7 | 36.1 | 0.912 | 0.471 |
| P1 2020 | 34 | 156.7 | 74.9 | -155.9 | 283.6 | 0.268 | 0.588 |
| P1 2021 | 31 | 65.9 | -12.8 | -127.0 | 90.4 | 0.589 | 0.516 |
| P1 2022 | 46 | 181.5 | 103.3 | -65.3 | 260.9 | 0.122 | 0.565 |
| P1 2023 | 43 | -75.4 | -150.3 | -343.4 | 41.7 | 0.926 | 0.349 |
| P1 2024 | 35 | 181.0 | 94.8 | -15.9 | 200.1 | 0.054 | 0.714 |
| P1 2025 | 49 | -7.4 | -98.0 | -194.9 | -3.0 | 0.968 | 0.347 |
| P1 2026 | 42 | -41.3 | -139.6 | -238.4 | -24.1 | 0.994 | 0.357 |
| P2 2016 | 19 | 45.1 | -30.7 | -142.2 | 96.5 | 0.675 | 0.368 |
| P2 2017 | 75 | 25.6 | -51.1 | -112.5 | 14.2 | 0.926 | 0.373 |
| P2 2018 | 67 | -23.7 | -92.0 | -152.3 | -33.2 | 0.997 | 0.418 |
| P2 2019 | 70 | 76.7 | -3.6 | -118.0 | 99.2 | 0.526 | 0.457 |
| P2 2020 | 106 | 12.3 | -68.4 | -173.0 | 42.2 | 0.881 | 0.368 |
| P2 2021 | 120 | 3.2 | -74.0 | -149.2 | -0.8 | 0.969 | 0.408 |
| P2 2022 | 153 | 28.3 | -50.4 | -152.0 | 52.6 | 0.847 | 0.418 |
| P2 2023 | 111 | 110.2 | 29.4 | -57.6 | 118.8 | 0.257 | 0.495 |
| P2 2024 | 122 | 78.9 | -2.8 | -96.9 | 98.5 | 0.522 | 0.475 |
| P2 2025 | 169 | 14.1 | -73.9 | -132.7 | -9.1 | 0.989 | 0.408 |
| P2 2026 | 165 | 33.5 | -54.0 | -112.5 | 2.7 | 0.956 | 0.467 |

### S7 thinner universe SEK 3-10M at 125 bps spread

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 thin 3-10M @125 bps | 154 | 45.8 | -214.2 | -309.4 | -114.1 | 1.000 | 0.26 |
| P2 thin 3-10M @125 bps | 416 | -10.4 | -270.4 | -320.8 | -219.3 | 1.000 | 0.245 |

### S8 trading venue of the insider rows: Main Market vs First North

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 first_north | 7 | 78.8 | -24.0 | -311.5 | 333.6 | 0.553 | 0.286 |
| P1 main | 318 | 46.9 | -37.4 | -100.3 | 20.5 | 0.884 | 0.491 |
| P1 other | 13 | -79.0 | -160.6 | -309.8 | -29.7 | 0.968 | 0.231 |
| P2 first_north | 42 | 157.2 | 53.4 | -168.3 | 243.6 | 0.309 | 0.524 |
| P2 main | 1108 | 31.4 | -49.1 | -77.3 | -21.6 | 1.000 | 0.427 |
| P2 other | 27 | 33.9 | -38.7 | -182.5 | 102.7 | 0.695 | 0.407 |

### S9 placebo (same ISINs, 200 random dates +-10..250 sessions, same timing class, exit and cost)

|  | actual_bps | placebo_mean_bps | placebo_p5_bps | placebo_p95_bps | share_placebo_ge_actual | placebo_obs_per_draw |
|---|---|---|---|---|---|---|
| P1 | -41.896 | -92.841 | -138.822 | -45.089 | 0.04 | 322.985 |
| P2 | -45.167 | -78.752 | -102.216 | -54.094 | 0.015 | 1122.17 |

Placebo dates are not re-screened for the universe; the event's own cost is charged. `share_placebo_ge_actual` = share of the 200 placebo means at or above the actual mean.

### S10 one-day hold (P1 events: T1 open -> T1 close, P1 costs)

| subset | N | gross_bps | net_bps | ci_lo_bps | ci_hi_bps | p_one_sided | hit |
|---|---|---|---|---|---|---|---|
| P1 one-day | 338 | 53.0 | -31.5 | -55.8 | -4.1 | 0.991 | 0.361 |

## 7. Deviations and interpretations (most conservative reading)

- **Report file.** PREREG names `results/eu_mar/report.md`; the study report is this file (`evidence.md`) as requested by the study lead.
- **Venue filter.** Besides `Utanför handelsplats`, rows whose venue says OTC / off-exchange / no market are not trading venues (3 qualifying rows: 2 `OFF-EXCHANGE TRANSACTIONS`, 1 `OTC MARKETS`). Systematic internalisers and MTFs are kept (they are named venues, not `Utanför handelsplats`).
- **Volume unit.** Rows with `Volymsenhet = Belopp` (an amount, not a share count; 59 otherwise-qualifying rows) are dropped, because the PREREG event value Σ volume × price needs a share count.
- **Cooldown.** 'Any earlier qualifying event, traded or not' is read as every earlier event that passed steps 1-4, including events that the cooldown itself dropped (chains of buys keep extending the block). An event in the same entry session as an earlier one (distance 0) is dropped. The cooldown runs before the price-based universe, so events outside the universe still block later ones.
- **Universe validity.** A session is valid if its yfinance bar exists with a close and a volume; zero-volume sessions count as valid with turnover 0 (lowers the median: conservative). Turnover = split-adjusted Close × split-adjusted Volume = raw SEK turnover.
- **ISIN to ticker.** PREREG: OpenFIGI exchange code `SS`, cross-checked by name. Many ISINs that were replaced (Swedish issuers get a new ISIN at splits / redemption programmes) or delisted no longer carry an `SS` line, which would silently drop big caps before their ISIN change. Fallbacks, in order: the home ticker on Bloomberg's pan-European composite lines (EO/XS/E1/...), a Yahoo ISIN search `.ST` hit, and a successor ISIN of the same issuer (LEI) and share class from the register (assigned only if all successors resolve to one symbol). Every route needs a Yahoo name match (score >= 0.5 against the FI issuer or OpenFIGI name), then a final check that the Yahoo name matches one of the FI issuer names reported for that ISIN (3 ISINs rejected, e.g. a mistyped ISIN that OpenFIGI maps to another company; 1 was a genuine rename, dropped conservatively), and the [0.5, 2] price guard. Priced events by route: figi_SS 2553, yahoo_isin 984, successor_isin 232, figi_composite 92. Section 4 reports the primary trades split by route.
- **Coverage metric.** 'Price coverage of mapped events' = events (after the cooldown) whose ISIN OpenFIGI maps and that have `.ST` bars before publication / events whose ISIN OpenFIGI maps. Coverage of all events by any route is shown next to it.
- **No fill.** A trade whose entry session has no bar, no volume or no price is dropped (counted under trade-level drops). Exit on a missing bar uses the last close at or before the exit session.
- **P3 index leg.** PREREG says 'same window as the trade'; the index entry level is the `^OMXSPI` 60-minute bar open with the same bar start (a trade without that bar is dropped).
- **P3 data check.** The 60m entry price must lie within [0.67, 1.5] × the T0 daily close (same split basis); outside means a data mismatch and the trade is dropped.
- **P3 'both halves'.** P3 lies entirely in the second half; the GO criterion 'positive in both halves' is applied to every calendar year (the PREREG's P3 split), which is stricter.
- **Hit rate / gross.** Hit rate = share of trades with net excess > 0; 'gross mean' = mean excess before costs.
- **Placebo (S9).** Placebo dates are not re-screened for the universe, the event's own cost is charged, and entries with zero volume are skipped.
- **Red team.** The GO rule's last condition (red-team review) has not been run; a numeric GO is reported as 'pending red-team review'.

