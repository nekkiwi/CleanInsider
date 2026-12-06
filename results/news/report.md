# News test: results of the pre-registered study

Pre-registration: `docs/PREREG_NEWS.md` (commit 2d51357, written before any return below was computed). Code: `scripts/research/news/run_news_test.py`, `src/research/news/stats.py`. Aggregates: `results/news/test_*.csv`.

> **Final verdict (after red team): NO-GO.** No hypothesis passes Holm (smallest
> Holm p 0.21). H2 (Benzinga headline drift) is a clean null: negative net in every
> cell, H2a holdout -6 bps (t -0.19, n 1,962). H1 (prior news as an insider filter) is
> under-powered rather than disproven: H1a holdout D1-D0 -82 bps (t -2.08, n 342/2,128)
> but the discovery sign is +98 bps (driven by 2020). The red team found no bug and
> re-derived all 7 numbers. Only lead (post hoc, not a test): "8-K by the issuer in the
> prior 72 h hurts the insider signal" is negative in every year except 2016–17 and
> 2020; testing it needs a new pre-registration on forward data.
>
> Numbers are produced mechanically by the script; the verdict follows section 4 of
> the prereg with no discretion. The red-team section is at the end.

## 0. Sanity reproduction (burned number, not a test)

Latency study, rule `r_liquid_ceocfo`, entry `d5_fall`, exit `h5`, costs x1, net excess vs SPY, t clustered by 5-trading-day blocks (CR0, as there). Reference: `results/latency_event_stats.csv`.

| split | n | ex_mean_bps | ex_t_cl | ref_n | ref_ex_mean_bps | ref_ex_t_cl | match |
|---|---|---|---|---|---|---|---|
| IS | 4,405 | 27.17 | 1.130 | 4,405 | 27.17 | 1.130 | yes |
| HO | 247 | 12.08 | 0.217 | 247 | 12.08 | 0.217 | yes |
| pooled | 4,652 | 26.36 | 1.149 | - | - | - | - |

## 1. Family of K = 7 (configs tried = exactly these 7)

Outcome units: bps per trade. H1 = difference in mean net excess D=1 minus D=0 (two-sided). H2 = mean net outcome (side x (stock TR - SPY TR) - 7 bps one-way x2), one-sided p in the predicted direction (> 0) used for Holm; two-sided shown. t: OLS with CR1 cluster-robust SE, clusters = non-overlapping blocks of 5 entry trading days, t(G-1) reference. CI: 95% percentile block bootstrap (10,000 resamples of the blocks, seed 20261204). Holm over the 7 holdout p-values. `est_x2`: same statistic at costs x2. H1 columns: `D1_gross` = mean raw stock return before costs (not excess), `D1_mean` / `D1_median` / `D1_hit` = net excess (the outcome); same for D0. H2 columns: `gross` = side x excess before costs, `net` = outcome.

### H1 holdout (H1a/b: 2021-01-01..2026-11-24; H1c: 2019-01-01..2020-06-10)

| id | n | n1 | n0 | D1_gross_bps | D1_mean_bps | D1_median_bps | D1_hit | D0_gross_bps | D0_mean_bps | D0_median_bps | D0_hit | est_bps | t | p_two | p_holm | ci_lo_bps | ci_hi_bps | est_x2_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | 2,470 | 342 | 2,128 | -6.8 | -38.4 | -36.8 | 0.465 | 87.7 | 43.8 | -0.5 | 0.499 | -82.2 | -2.08 | 0.0380 | 0.2281 | -158.5 | -3.8 | -82.9 |
| H1b | 2,470 | 117 | 2,353 | -65.1 | -106.7 | -95.7 | 0.419 | 81.5 | 39.3 | -1.1 | 0.498 | -146.1 | -2.19 | 0.0295 | 0.2062 | -276.9 | -14.7 | -147.6 |
| H1c | 516 | 114 | 402 | -28.6 | 49.0 | -45.5 | 0.482 | -170.8 | -85.4 | -21.8 | 0.480 | 134.4 | 1.50 | 0.1395 | 0.6976 | -39.0 | 313.6 | 134.2 |

### H1 discovery (H1a/b: 2016-01-04..2020-12-31; H1c: 2016-01-04..2018-12-31)

| id | n | n1 | n0 | D1_gross_bps | D1_mean_bps | D1_median_bps | D1_hit | D0_gross_bps | D0_mean_bps | D0_median_bps | D0_hit | est_bps | t | p_two | ci_lo_bps | ci_hi_bps | est_x2_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1a | 2,182 | 311 | 1,871 | 134.3 | 103.8 | 34.9 | 0.537 | 1.9 | 5.5 | 17.8 | 0.517 | 98.3 | 1.47 | 0.1438 | -21.6 | 236.9 | 98.0 |
| H1b | 2,182 | 104 | 2,078 | 137.0 | 138.3 | 13.1 | 0.519 | 14.9 | 13.6 | 21.4 | 0.520 | 124.7 | 0.91 | 0.3615 | -116.6 | 403.4 | 124.0 |
| H1c | 875 | 162 | 713 | 51.7 | 3.1 | 33.6 | 0.525 | 88.4 | 57.8 | 46.3 | 0.564 | -54.7 | -1.13 | 0.2603 | -147.5 | 42.4 | -55.1 |

### H2 holdout (2019-01-01..2020-06-10)

| id | n | gross_bps | net_bps | median_bps | hit | t | p_one | p_two | p_holm | ci_lo_bps | ci_hi_bps | est_x2_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2a | 1,962 | 7.7 | -6.3 | -19.0 | 0.479 | -0.19 | 0.5760 | 0.8481 | 1.0000 | -71.2 | 54.8 | -20.3 |
| H2b | 2,095 | -27.9 | -41.9 | 0.3 | 0.500 | -0.69 | 0.7552 | 0.4896 | 1.0000 | -154.0 | 88.1 | -55.9 |
| H2c | 1,962 | 8.8 | -5.2 | -9.3 | 0.460 | -0.97 | 0.8327 | 0.3345 | 1.0000 | -15.0 | 5.9 | -19.2 |
| H2d | 2,095 | 7.8 | -6.2 | -3.0 | 0.493 | -0.74 | 0.7681 | 0.4639 | 1.0000 | -22.6 | 10.3 | -20.2 |

### H2 discovery (2016-01-01..2018-12-31)

| id | n | gross_bps | net_bps | median_bps | hit | t | p_one | p_two | ci_lo_bps | ci_hi_bps | est_x2_bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H2a | 1,798 | 4.6 | -9.4 | -19.7 | 0.468 | -0.70 | 0.7562 | 0.4876 | -35.4 | 16.9 | -23.4 |
| H2b | 1,387 | 0.5 | -13.5 | -7.7 | 0.490 | -0.74 | 0.7694 | 0.4613 | -47.3 | 23.0 | -27.5 |
| H2c | 1,798 | 4.8 | -9.2 | -10.8 | 0.436 | -2.28 | 0.9879 | 0.0241 | -16.9 | -1.2 | -23.2 |
| H2d | 1,387 | 13.3 | -0.7 | -9.8 | 0.454 | -0.14 | 0.5558 | 0.8885 | -10.2 | 8.8 | -14.7 |

### Pass conditions (section 4)

| id | holm_p_lt_05 | same_sign_discovery | economic_size | x2_cost_positive | pass |
|---|---|---|---|---|---|
| H1a | no | no | yes | - | no |
| H1b | no | no | yes | - | no |
| H1c | no | no | yes | - | no |
| H2a | no | yes | no | no | no |
| H2b | no | yes | no | no | no |
| H2c | no | yes | no | no | no |
| H2d | no | yes | no | no | no |

## 2. Verdict (section 4) -- to be red-teamed

**NO-GO**

- H1a: discovery sign +1, holdout sign -1, holdout t -2.08 -> does not meet the INCONCLUSIVE bar
- H2a: discovery sign -1, holdout sign -1, holdout t -0.19 -> does not meet the INCONCLUSIVE bar

## 3. Reported regardless (section 5; not gates)

Bps per trade; `mean` = outcome (H1 net excess, H2 net), `x2` = costs x2.

| hyp | dim | group | n | gross_bps | net_bps | mean_bps | median_bps | hit | mean_x2_bps |
|---|---|---|---|---|---|---|---|---|---|
| H1a | cell | D=1 | 653 | 60.4 | 44.9 | 29.3 | -0.4 | 0.499 | 13.9 |
| H1a | session:D=1 | ah | 394 | -15.1 | -31.0 | -36.4 | -39.5 | 0.470 | -52.3 |
| H1a | session:D=1 | late | 28 | -266.1 | -280.1 | -313.0 | -241.4 | 0.321 | -327.0 |
| H1a | session:D=1 | pre | 62 | 167.8 | 151.8 | 111.7 | 31.5 | 0.516 | 95.7 |
| H1a | session:D=1 | rth | 169 | 251.0 | 236.5 | 209.1 | 77.0 | 0.592 | 194.6 |
| H1a | cell | D=0 | 3,999 | 47.5 | 32.6 | 25.9 | 10.3 | 0.507 | 10.9 |
| H1a | session:D=0 | ah | 2,513 | 28.1 | 13.1 | 4.0 | -16.0 | 0.485 | -11.0 |
| H1a | session:D=0 | late | 186 | 59.8 | 45.8 | 39.5 | 31.5 | 0.516 | 25.5 |
| H1a | session:D=0 | nontrading | 4 | -612.1 | -626.1 | -860.6 | -719.2 | 0.000 | -874.6 |
| H1a | session:D=0 | pre | 472 | 91.7 | 76.0 | 77.4 | 74.5 | 0.549 | 61.7 |
| H1a | session:D=0 | rth | 824 | 81.9 | 67.4 | 64.3 | 55.8 | 0.553 | 49.8 |
| H1b | cell | D=1 | 221 | 30.0 | 13.9 | 8.5 | -55.0 | 0.466 | -7.6 |
| H1b | session:D=1 | ah | 148 | -129.7 | -146.3 | -127.1 | -113.4 | 0.419 | -143.6 |
| H1b | session:D=1 | late | 16 | -435.3 | -449.3 | -445.3 | -153.3 | 0.312 | -459.3 |
| H1b | session:D=1 | pre | 15 | 787.2 | 770.8 | 655.1 | 303.7 | 0.667 | 638.7 |
| H1b | session:D=1 | rth | 42 | 499.6 | 484.3 | 428.5 | 120.4 | 0.619 | 413.2 |
| H1b | cell | D=0 | 4,431 | 50.3 | 35.3 | 27.3 | 10.9 | 0.508 | 12.3 |
| H1b | session:D=0 | ah | 2,759 | 30.4 | 15.4 | 5.3 | -14.7 | 0.486 | -9.8 |
| H1b | session:D=0 | late | 198 | 53.7 | 39.7 | 28.8 | 8.1 | 0.505 | 14.8 |
| H1b | session:D=0 | nontrading | 4 | -612.1 | -626.1 | -860.6 | -719.2 | 0.000 | -874.6 |
| H1b | session:D=0 | pre | 519 | 80.7 | 65.0 | 64.8 | 63.3 | 0.541 | 49.1 |
| H1b | session:D=0 | rth | 951 | 93.5 | 79.0 | 73.9 | 55.9 | 0.557 | 59.5 |
| H1c | cell | D=1 | 276 | 18.6 | 4.0 | 22.0 | 8.3 | 0.507 | 7.4 |
| H1c | session:D=1 | ah | 150 | -31.6 | -46.3 | -37.3 | -50.9 | 0.473 | -52.1 |
| H1c | session:D=1 | late | 4 | 795.7 | 781.7 | 854.4 | 187.2 | 0.500 | 840.4 |
| H1c | session:D=1 | nontrading | 1 | -1,011.2 | -1,025.2 | -1,155.1 | -1,155.1 | 0.000 | -1,169.1 |
| H1c | session:D=1 | pre | 36 | 333.9 | 319.4 | 305.2 | 134.4 | 0.556 | 290.7 |
| H1c | session:D=1 | rth | 85 | -51.0 | -65.4 | -18.5 | 14.9 | 0.553 | -32.9 |
| H1c | cell | D=0 | 1,115 | -5.0 | -19.3 | 6.1 | 25.6 | 0.534 | -8.1 |
| H1c | session:D=0 | ah | 616 | -36.2 | -50.3 | -20.5 | 15.1 | 0.518 | -34.6 |
| H1c | session:D=0 | late | 38 | -277.7 | -291.7 | -189.3 | -83.9 | 0.447 | -203.3 |
| H1c | session:D=0 | nontrading | 1 | -1,814.2 | -1,828.2 | -1,995.1 | -1,995.1 | 0.000 | -2,009.1 |
| H1c | session:D=0 | pre | 130 | 43.8 | 29.5 | 65.8 | 136.1 | 0.562 | 51.5 |
| H1c | session:D=0 | rth | 330 | 70.7 | 56.2 | 61.0 | 42.1 | 0.564 | 46.5 |
| H1a | item202 | D=1 with Item 2.02 | 213 | 48.4 | 33.2 | 15.4 | 28.5 | 0.526 | 0.2 |
| H1a | item202 | D=1 other 8-K only | 440 | 66.2 | 50.6 | 36.1 | -13.9 | 0.486 | 20.5 |
| H1a | item202 | D=0 | 3,999 | 47.5 | 32.6 | 25.9 | 10.3 | 0.507 | 10.9 |
| alpaca_72h | cell | D=1 | 159 | -57.2 | -74.4 | -37.3 | -10.9 | 0.497 | -54.4 |
| alpaca_72h | cell | D=0 | 151 | 57.9 | 42.1 | 70.9 | 50.5 | 0.530 | 55.1 |
| H2a | cell | all | 3,760 | 6.2 | -7.8 | -7.8 | -19.2 | 0.474 | -21.8 |
| H2a | headline_type | other | 548 | -20.7 | -34.7 | -34.7 | -45.7 | 0.445 | -48.7 |
| H2a | headline_type | analyst action | 3,212 | 10.8 | -3.2 | -3.2 | -16.4 | 0.479 | -17.2 |
| H2a | sensitivity | excl factor jump >10% (not a gate) | 3,760 | 6.2 | -7.8 | -7.8 | -19.2 | 0.474 | -21.8 |
| H2b | cell | all | 3,482 | -16.6 | -30.6 | -30.6 | -5.2 | 0.496 | -44.6 |
| H2b | headline_type | other | 374 | 64.2 | 50.2 | 50.2 | 13.6 | 0.524 | 36.2 |
| H2b | headline_type | analyst action | 3,108 | -26.3 | -40.3 | -40.3 | -8.4 | 0.493 | -54.3 |
| H2b | sensitivity | excl factor jump >10% (not a gate) | 3,480 | -16.6 | -30.6 | -30.6 | -5.2 | 0.496 | -44.6 |
| H2c | cell | all | 3,760 | 6.9 | -7.1 | -7.1 | -10.3 | 0.448 | -21.1 |
| H2c | headline_type | other | 548 | 7.8 | -6.2 | -6.2 | -12.9 | 0.420 | -20.2 |
| H2c | headline_type | analyst action | 3,212 | 6.8 | -7.2 | -7.2 | -9.8 | 0.453 | -21.2 |
| H2c | sensitivity | excl factor jump >10% (not a gate) | 3,760 | 6.9 | -7.1 | -7.1 | -10.3 | 0.448 | -21.1 |
| H2d | cell | all | 3,482 | 10.0 | -4.0 | -4.0 | -6.3 | 0.477 | -18.0 |
| H2d | headline_type | other | 374 | 30.2 | 16.2 | 16.2 | -10.3 | 0.439 | 2.2 |
| H2d | headline_type | analyst action | 3,108 | 7.6 | -6.4 | -6.4 | -5.5 | 0.482 | -20.4 |
| H2d | sensitivity | excl factor jump >10% (not a gate) | 3,482 | 10.0 | -4.0 | -4.0 | -6.3 | 0.477 | -18.0 |

### Per-year means (bps per trade, n in parentheses; both periods)

| year | H1a D=0 | H1a D=1 | H1b D=0 | H1b D=1 | H1c D=0 | H1c D=1 | H2a | H2b | H2c | H2d |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 108 (312) | 114 (47) | 110 (340) | 75 (19) | 101 (222) | 30 (46) | 31 (440) | -15 (399) | -9 (440) | 10 (399) |
| 2017 | 22 (327) | 33 (57) | 33 (367) | -167 (17) | 55 (209) | 5 (54) | -30 (442) | 4 (274) | 5 (442) | 14 (274) |
| 2018 | 35 (417) | 24 (78) | 32 (466) | 49 (29) | 26 (282) | -19 (62) | -19 (916) | -19 (714) | -16 (916) | -12 (714) |
| 2019 | 14 (354) | -51 (59) | 6 (397) | -26 (16) | 1 (213) | 133 (57) | 5 (874) | -17 (561) | -6 (874) | -0 (561) |
| 2020 | -109 (461) | 374 (70) | -76 (508) | 643 (23) | -182 (189) | -35 (57) | -15 (1088) | -51 (1534) | -5 (1088) | -8 (1534) |
| 2021 | 76 (300) | 25 (63) | 72 (342) | -6 (21) | - | - | - | - | - | - |
| 2022 | 92 (408) | 26 (51) | 92 (444) | -134 (15) | - | - | - | - | - | - |
| 2023 | -21 (406) | -107 (54) | -33 (443) | 26 (17) | - | - | - | - | - | - |
| 2024 | -51 (269) | -60 (40) | -54 (292) | -20 (17) | - | - | - | - | - | - |
| 2025 | 93 (358) | 47 (66) | 89 (400) | 37 (24) | - | - | - | - | - | - |
| 2026 | 56 (387) | -161 (68) | 51 (432) | -492 (23) | - | - | - | - | - | - |


## 4. Implementation choices where the prereg is silent (conservative reading)

1. **Standard errors / p-values.** CR1 cluster-robust SE (factor
   G/(G-1)·(N-1)/(N-K), slightly larger than CR0) and a t(G-1) reference for p. The
   sanity reproduction uses the latency study's own CR0 `event_stats`.
2. **Blocks** = `entry_idx // 5` on the trading calendar (the latency study's
   cluster key for h5), assigned by the entry day.
3. **Bootstrap.** Percentile CI; each resample draws G blocks with replacement; a
   fresh generator seeded 20261204 per hypothesis and period; resamples without a
   D=1 or D=0 trade are discarded (none occurred; `boot_invalid` in
   `test_family.csv`).
4. **"Same-minute stamps excluded"** is applied to all three flags: a news item
   counts iff `a - h < p < floor_minute(a)`. For the 8-K flag this is stricter than
   `sec_8k.prior_news_flags` (`[a - h, a)`).
5. **8-K originals** = `form == "8-K"` (no 8-K/A, no 6-K); issuer CIK from
   `event_cik.parquet` (all 4,652 H1 events matched, method `issuer_flag`).
6. **H1c coverage**: `benzinga.prior_news` with coverage computed on the full
   archive (incl. roundups), counting non-roundup headlines only, plus the explicit
   bound acceptance date <= 2020-06-10.
7. **H1 sample** = the latency study's trade set for `r_liquid_ceocfo` /
   `d5_fall` / `h5` (minute-coverage filter, factor-jump guard, issuer dedupe via
   `rule_events` imported from `run_latency_study.py`), restricted to acceptance
   2016-01-04..2026-11-24 (nothing fell outside).
8. **Pass conditions 3 and 4** (economic size, costs x2) are evaluated on the
   holdout estimate; "same sign in discovery" = sign(discovery estimate) ==
   sign(holdout estimate).
9. **INCONCLUSIVE bar**: H1a (two-sided, no predicted sign) needs the same sign in
   both periods; H2a needs the predicted sign (> 0) in both periods; plus holdout
   |t| >= 1.5.
10. **H2 entry** = `backtest_v2.vwap_entry` (delay 5 min, 5-min window, >= $100k in
    the window), times that day's factor (adj/raw close); SPY VWAP in the same
    window (no $ gate), prior-close fallback as in the latency study. A trade whose
    window was not fully inside RTH would have been dropped (none occurred, so the
    7 bps RTH cost applies to every H2 trade). Exits: `fixed_exit` with hold 5 / 0
    on the adjusted close (delisting -> last valid close).
11. **No factor-jump guard for H2** (not in the prereg); the guarded numbers are
    shown as a sensitivity row only.
12. **H2 bars**: new cache `news_dir()/bars_minute_vw/` (1-min SIP raw bars
    09:25-15:50 ET with `vw`), because the spot-check cache has no VWAP column.
13. **H2 universe check**: 30,242 rows, 4,058 score > 0, 3,757 score < 0; titles
    joined back by ticker + stamp + normalised title and re-scored with lexicon v1:
    100 % identical.
14. **Headline type** (descriptive): "analyst action" = the title matches one of
    the lexicon's six analyst patterns (upgrade, downgrade, initiation with
    rating, price-target raise/cut); no new words.
15. **Alpaca/fiscal.ai split** (descriptive): events accepted 2026-05-01..2026-11-24,
    an article tagged with the ticker in `(a - 72 h, floor_minute(a))` by
    `created_at` (a batch stamp, often hours late).

## 5. Limitations

- Declared in advance (prereg section 6): Benzinga per-ticker cap (H2 tilted to
  mid caps; H1c only for covered events), H2 tickers limited to the insider bar
  store (mild selection on a future attribute), the 2020 crash inside the H2
  holdout, spot-check bars overlapping some H2 windows (unsigned).
- Short H2 trades assume zero borrow fee and no locate failures (optimistic).
- H1c holdout is small (516 events, 68 blocks); H2 holdouts have ~73 blocks, so
  the clustered SEs carry real small-sample uncertainty.
- 8-K acceptance follows the wire release; a filing accepted shortly before the
  Form 4 may describe news that was public earlier, which this flag cannot date.
- The H1 family reuses the burned latency-study sample: the pooled mean was known;
  only the split by prior news is new.

### Data funnel

- `factor_guard_rows_d5_h5`: 13
- `rule_events`: 4663
- `h1ab_no_cik`: 0
- `h1ab_cik_method`: {'issuer_flag': 4652}
- `h1c_covered`: 1391
- `h1c_in_span`: 2004
- `universe`: 30242
- `pos`: 4058
- `neg`: 3757
- `signed`: 7815
- `skip_no_daily`: 0
- `skip_no_bar_or_lt_100k`: 573
- `skip_not_rth`: 0
- `skip_no_factor`: 0
- `skip_exit_h0`: 0
- `skip_exit_h5`: 0
- `skip_no_minute_bar_at_all`: 1
- `analyst_patterns`: 6
- `h2_trades_h5`: 7242
- `h2_share_skipped_liquidity`: 0.0733

## 6. Interpretation and next steps (hand-written after the run; not produced by the script)

- **No hypothesis comes close to passing.** The smallest Holm-adjusted holdout p is
  0.21 (H1b). Every H2 cell is negative net of 7 bps in both periods; even gross
  (before costs) the long cells are only +5..+9 bps, far below the +25 bps bar.
- **H1 flips sign between periods.** Prior-8-K events did better than no-news events
  in 2016-2020 (+98 bps, t 1.47) and worse in 2021-2026 (-82 bps, t -2.08, raw
  p 0.038, Holm 0.23). The discovery sign is mostly 2020 (D=1: +374 bps on 70
  events). The same-sign check fails, so this is not a filter result in either
  direction. The Alpaca/fiscal.ai 2026 descriptive points the same way as the H1
  holdout (news events -37 bps vs +71 bps; 159 / 151 events, no test).
- **H1c (Benzinga) also flips** (-55 discovery, +134 holdout) on small samples.
- **Live rule:** nothing in this study supports changing the frozen variant A or
  adding a news filter. Per section 4 NO-GO, news stays out of the insider rule.
- **What could still be asked (needs a new pre-registration and fresh data):**
  whether the H1 holdout sign ("recent 8-K news hurts the insider signal", 2021-2026)
  holds forward. The live daemon's paper fills from 2026-12 onward give that test
  for free if the 8-K flag is logged with each event. The headline-drift idea (H2)
  has no support at all and should not be revived on this lexicon.

## Red team (2026-12-04)

Independent re-run of `build_h1` / `h1_flags` / `build_h2` reproduces every family
number exactly. No bug found that changes a number or the verdict. Items below marked
EXPLORATORY are outside the pre-registered family and cannot turn the verdict into GO.

| # | Attack | Verdict |
|---|---|---|
| 1 | Timestamp leakage | OK. H2 stamps all minute-floored ET (0 % non-zero seconds); entry window starts exactly t+5 min ET (bars UTC->ET, request window DST-aware). Unsigned \|abn 1-min\| curve on the 7.8k signed H2 headlines (stamps >= 11:00) peaks at k = -1..-2 in DST and EST months alike and in 2016-2018; no bump at k = +-60 (no DST hour error). 2019-2020 curves are flat (weak headlines, 2020 noise), never peaking after the stamp. 8-K/Benzinga H1 windows use `p < floor_minute(a)` correctly. 4 H2 trades on early-close days, none after 12:50. |
| 2 | Survivorship / selection | Minor, as declared. 14 % of H2 trades are on tickers no longer in Alpaca's active asset list (delisted names are in). 27,489 headlines (1,685 tickers) lost as "not in store". H1c covered vs not-covered events have similar net excess (9.3 vs -0.3 bps) and 8-K-news shares (0.146 vs 0.132): no sign that the coverage rule biases the D=0 group. |
| 3 | Ticker mapping | OK. 60 random H2 headlines checked by eye (company in title vs ticker): 60/60 correct. 30 random H1a D=1 8-K matches: primary-document names agree with the ticker 30/30. 43 CIKs carry >1 ticker (renames, e.g. HCP/PEAK/DOC, VRX/BHC) and 23 tickers >1 CIK (reuse); H1a/b key on the Form 4 issuer CIK, so both are handled. |
| 4 | Roundups / duplicates / overlap | 47.5 % of rows are flagged by syndication (>= 2 tickers, same title, +-30 min), only 0.25 % by template. 2-ticker titles include real company news (M&A, partnerships), so H1c undercounts news slightly. EXPLORATORY: counting 2-ticker (or <= 3-ticker) non-template titles as news flips only 14 (21) events and leaves H1c at -37 / +130 bps (disc / HO), versus -55 / +134. No ticker-day duplicates in H2. 12 % of H2 h5 trades overlap a same-ticker trade within 5 days. Clustering by ticker, by 10/20-day blocks or two-way (block x ticker) moves holdout \|t\| by <= 0.4 and changes no conclusion (largest H1 holdout \|t\| 2.36, still Holm p > 0.05). |
| 5 | Statistics | OK. Hand CR0/CR1 matches `stats.py` (H2a HO t -0.194 / -0.192); Holm re-computed by hand. D1-D0 sign, one-sided direction for short cells (y = side x excess), net excess = gross - c_in - c_out - spy_ret (as the latency study), entry x day factor vs adjusted-close exit are all correct. 1 % winsorising changes no sign in the holdout. |
| 6 | Multiple testing / order | OK. Prereg 2d51357 (18:36) precedes the H2 VWAP bar cache (first file 18:43) and the run; reflog linear, no amend; prereg, lexicon, Benzinga loader and sizing script unchanged since. No pre-prereg script computes signed returns (spot-checks use \|abn\| only). Caveat: H1 reuses the burned latency sample (declared). |
| 7 | Power | Holdout SEs: H1a 39, H1b 67, H1c 90, H2a 33, H2b 60, H2c 5, H2d 8 bps. MDE at 80 % power (first Holm step, alpha 0.05/7): H1a 139, H1b 236, H1c 317, H2a 108, H2b 199, H2c 18, H2d 28 bps. The H1 tests and H2a/H2b could not detect their own economic bars (50 / 25 bps). Classification per section 4 is still mechanical and correct: H1a fails the INCONCLUSIVE bar on sign (+98 disc, -82 HO), H2a on \|t\| (-0.19). |
| 8 | Other | H1a's discovery sign rests on 2020 (D1-D0 +483 bps; 70 D=1 events). EXPLORATORY: per year, D1-D0 is negative in 2018-2019 and in every holdout year 2021-2026 (-9 to -218 bps); pooled ex-2020 H1a -56 bps (t -1.97), H1b -106 bps (t -2.25). This is a post-hoc pattern, not a test. H2 is negative in 2019 and 2020 apart and ex-2020 (H2a -4.7, H2b -14.5 bps); gross long H2 is only +5..+9 bps, so the cost model and the zero borrow fee do not matter. 8-Ks filed just after a Form 4 for news already wired (e.g. 16:05 release, 16:10 Form 4, 16:15 8-K) count as D=0, which dilutes H1 toward zero. |

**NO-GO stands.** H2 is a clean null; its pooled 95 % CI for H2a is [-43, +28] bps and
H2c is significantly negative. H1 is under-powered (pooled H1a CI [-73, +80] bps), so it
is "no evidence", not "no effect". The only lead is the post-hoc "recent 8-K hurts"
pattern. It needs a new pre-registration on forward data (log the 8-K 72 h flag with
every live event), as section 6 already says.
