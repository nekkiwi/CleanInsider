# Long-horizon insider-purchase hypotheses H1–H6: results (2026-12-04)

Pre-registration: `docs/PREREG_HYPOTHESES.md`, commit `085f4db` (2026-12-04 08:21 +01:00).
It was committed before any return of any rule was computed.
Code: `scripts/research/hypotheses.py`, `src/research/hyp_engine.py`, data fetch `scripts/research/hyp_fetch_data.py`.
Raw outputs: `results/hypotheses_configs.csv`, `hypotheses_placebo.csv`, `hypotheses_by_year.csv`, `hypotheses_10b5_1.csv`.

## Verdict

**All 32 pre-registered configs FAIL. None is PASS and none is LOG-WORTHY.**
The six hypotheses × parameters were each run in both universes.

- **Best results:**
  - The best α t-stat vs SPY in any config is **+0.09** (H3 ΔOwn≥10%, h63, liquid-strict).
  - The best SPY-hedged Sharpe is **0.20**.
  - No config has positive α in more than 1 of the 3 sub-periods in the primary (liquid) universe.
- **Raw Sharpe:** every book's raw Sharpe (0.18–0.64) is **below SPY's own 0.90–0.94 on the same days**. A fully invested long book of insider-bought names was worse than holding SPY.
- **Deflated Sharpe:** probability is 0.00 everywhere.
- **Dip-buying (H4) and the combination (H6)** are *negative* with borderline significance: α t −2.0 to −2.5, liquid universe.

**Overall answer: (b) nothing.**
- No simple, literature-based long-horizon rule in this data earns a worthwhile signal net of costs vs SPY.
- None earns one vs IWM either: the best is α +3–4%/yr with t ≤ 0.93 (H5).
- The results do not justify even a free paper-only forward log. No live trading is proposed.

Context: at short horizons, next-open entry gives net Sharpe 0.5–0.6. These long holds are not better. They hold more beta and more small-cap exposure, which lagged SPY by about 7%/yr over 2016–2026.

### Per-hypothesis verdicts (primary liquid universe; strict agrees)

| H | rule | verdict | why |
|---|---|---|---|
| H1 | officer / all insiders, hold 63/126 | FAIL | α vs SPY −4 to −8 %/yr (t −0.9…−1.7), vs IWM −3.1…+0.6 %/yr (t within ±1.0). Median event net-excess −160 to −390 bps. Longer hold is worse. |
| H2 | opportunistic (CMP), 21/63 | FAIL | α t −1.4…−1.8. The h21 hedged Sharpe of 0.14 sits inside the label-shuffle placebo (P-B 95th pct 0.22). Being opportunistic adds nothing over a random draw from all insider purchases. |
| H3 | ΔOwn ≥10/25%, 21/63 | FAIL | α t −1.6…−0.8. Event net-excess −22…+15 bps. Below the P-B 95th pct in every config. |
| H4 | prior-60d ≤ −20/−30%, 21/63 | FAIL (negative) | α −8.7 to −14.5 %/yr, t −1.5…−2.5. Insiders buying into a drawdown do not stop the drawdown; momentum dominates. |
| H5 | small cap (point-in-time XBRL), 63 | FAIL | Point-in-time coverage 84.6% (≥ 70%), so H5 was run. Raw SR 0.59, α vs SPY −0.4%/yr (t −0.07), vs IWM +3.2%/yr (t 0.68). Positive in 1/3 sub-periods. |
| H6 | opportunistic ∧ (ΔOwn≥10% ∨ dip≤−20%), 63 | FAIL (negative) | α −9.3 %/yr, t −2.08. Below 0/3 sub-periods. |

## The one honest positive, and why it is not tradeable
- **Real configs beat same-stock random dates.** Their hedged Sharpe is above the 95th
  percentile of the insider-free same-stock random-date placebo (P-A) in 30 of 32
  configs. Against the post-event-only variant it is above in 21 of 32; H4 is the
  exception.
- **So timing has some information.** Insider purchase dates are better times to own
  *those* stocks than random other dates.
- **But the stocks insiders buy lag SPY badly.** On random dates the P-A median hedged Sharpe is
  −0.1 to −1.2, and mostly below −0.6.
  - These stocks are small, value-tilted and post-decline names.
  - Placebo P-A includes pre-purchase dates, and insiders buy *after* declines, so P-A is
    biased low. That makes C5 easier to pass than intended.
- **The label-shuffle placebo (P-B) is the fair test, and every config fails it.** P-B
  draws random subsets of all insider purchases. No feature (role, opportunistic, ΔOwn,
  dip, size) beats a random subset of insider purchases.
- **The relative timing effect is too small to matter.** It is smaller than the size/value
  drag. Monetising it would need a long-short or factor-neutral construction, which is
  not a "simple rule" and was not pre-registered.

## What was run (design as pre-registered)
- **Events:** row-level OpenInsider purchases (≥ $10k, non-amended), 2016-01-04 … 2026-12-02.
  - 49,222 filing-events in the liquid universe (close ≥ $5, 20d median $-vol ≥ $1M,
    both measured before acceptance).
  - 29,477 events in liquid-strict ($10 / $5M).
- **Entry:** next regular-session open after EDGAR acceptance.
- **Exit:** close of entry day + H.
- **Costs:** 10 bps + size-dependent half-spread proxy (2–50 bps) each way. The
  sensitivity at ×2 costs and the −30% distress delisting haircut change nothing.
  Early terminations are ≤ 1.2% of trades.
- **Book:** 2.5% slots, ≤ 40 positions, one per ticker, gross ≤ 100%, cash at 0%.
  - Books ran mostly full: 9–40 average positions (the low end is H4 −30%, the rarest
    signal).
  - 817–4,319 executed trades per config in-sample.
- **Inference:**
  - Newey–West (10 lags) α vs SPY total return. α vs IWM total return (stooq, dividend-adjusted, IS only).
  - Deflated Sharpe on the hedged series with N = 1,652 trials and σ_SR = 0.28.
  - 100 P-A and 100 P-B placebo draws per config.
- **Capacity:** at $100k the median position is 0.01–0.12% of 20d ADV, so criterion C6
  passes trivially. Capacity is never the constraint; the absence of alpha is.

### Data and point-in-time notes
- **H2:**
  - **Source:** SEC DERA Form 3/4/5 data sets, 2013Q1–2026Q1. 2026Q2+ is not yet published (HTTP 404).
  - **Why 2026Q2+ doesn't matter:** classification uses only calendar years Y−1…Y−3, so the missing quarters have no effect.
  - **Inputs and counts:** 2.07M open-market P/S owner-transactions, filed strictly before the signal date. In the liquid universe: 7,168 opportunistic, 5,795 routine, 36,259 unclassified (no 3-year history).
  - **Interpretation:** "routine" follows CMP at the insider level. An insider is routine if some calendar month has a trade in each of Y−1, Y−2 and Y−3.
- **H3:** ΔOwn is taken from the Form 4 row as OpenInsider computes it. "New" and ">999%" are treated as +∞.
- **H5:**
  - **Shares source:** XBRL `dei:EntityCommonStockSharesOutstanding`, with `us-gaap:CommonStockSharesOutstanding` as fallback. Facts must be FILED before the acceptance date and have a period end within 400 days. 4,127 issuer CIKs.
  - **Split adjustment:** Alpaca raw/adjusted ratio.
  - **Threshold:** the trailing 252-day median of liquid-universe events (median ≈ $1.55B).
  - **Known noise:**
    - Multi-class issuers (e.g. Ford) have no non-dimensional fact, so they are missing.
    - About 0.3% of events have implausible share counts (e.g. 100 shares), which get classified "small".
    - OpenInsider occasionally has ticker errors (e.g. an "F" row that is First Commonwealth). The price guard does not catch these when prices are similar.
    - None of this can turn α t ≈ 0 into a pass.
- **Survivorship:** OpenInsider and Alpaca both include delisted names. 2.2% of ≥ $5 insider-price events lack Alpaca bars.
- **Adjustment-artifact guard:** drops trades with a > 0.4 adjusted log-move while the raw move is < 0.1 (real splits are kept).
- **Benchmarks:** SPY total-return Sharpe on the IS days is 0.90–0.94. A long-only book with raw SR ≥ 0.8 would still mostly be beta, which is why criteria C1/C2/C4 are benchmark-relative.

### Deviations, fixes and post-hoc additions (all disclosed)
1. **Added after seeing outcomes (diagnostic only):** the "P-A post" column, which uses only post-event dates (+22…+250 td). It was added after a 5-draw smoke test of H1-officer-63 showed the P-A placebo far below zero. It is not a gate.
2. **No bug fixes were needed** after the first outcome. The final run equals the preliminary run, except that H5 was added once the XBRL fetch completed. The fixed RNG seed reproduces H1–H4 exactly.
3. **No parameters, universes, criteria or hypotheses were changed.** K = 32 as declared.
4. **The `trades` column of `hypotheses_by_year.csv` is mislabelled.** It counts candidate signals entering in that year, not executed trades.

## 10b5-1 (descriptive only, not a hypothesis)
Liquid H1-officer purchases filed 2023-04 … 2026-03 that are in the SEC data sets, held 63 days:

| group | n | mean net-excess | median |
|---|---|---|---|
| flagged 10b5-1 | 100 | −744 bps | −955 bps |
| not flagged | 2,562 | −64 bps | −277 bps |

Plan-based purchases look worse, consistent with their being uninformative. n is small, and nothing is built on it.

## Could the live daemon's log evaluate these rules?
The live `events` table stores accession, issuer, owner key, roles/title, acceptance time, transaction date, shares, average price, value and the 10b5-1 flag.

| H | evaluable from the live log? |
|---|---|
| H1, H4 | Yes. Roles come from the log. The 60-day dip, liquidity and next-open entry come from daily bars. |
| H5 | Yes, offline: the log plus the XBRL companyconcept API (filed-date point-in-time). |
| H2 | No. Needs the owner's 3-year P/S history; the daemon sees purchases only, and only going forward. Needs the SEC data sets (quarterly lag). |
| H3, H6 | No. ΔOwn needs `sharesOwnedFollowingTransaction`, which the parser does not store. |

Moot: no rule qualifies.

## Tables

*P-A post = diagnostic added after outcomes (not a gate). Hedged = daily return − Σwβ·SPY (pre-trade 120d β, shrunk). α in %/yr; sub-period α vs SPY.

### Main table — liquid universe (IS 2016-01 … 2026-05-22)

| config | signals | trades | SR net | SR SPY | SR hedged | CAGR % | MaxDD % | α SPY %/yr | t(α) NW | α IWM %/yr | t(α IWM) | DSR | ev n | ev net-ex bps | ev t_cl | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_officer_h63 | 11053 | 1619 | 0.51 | 0.94 | -0.24 | 10.1 | -53 | -5.9 | -1.21 | -1.0 | -0.34 | 0.00 | 5822 | -32 | -0.44 | FAIL |
| H1_officer_h126 | 11053 | 840 | 0.43 | 0.94 | -0.51 | 8.0 | -50 | -8.0 | -1.65 | -3.1 | -1.01 | 0.00 | 4936 | -99 | -0.53 | FAIL |
| H1_all_h63 | 46344 | 1640 | 0.57 | 0.94 | -0.20 | 11.7 | -47 | -4.3 | -0.92 | 0.6 | 0.18 | 0.00 | 16024 | -24 | -0.32 | FAIL |
| H1_all_h126 | 46344 | 840 | 0.52 | 0.94 | -0.39 | 9.8 | -48 | -5.8 | -1.37 | -0.9 | -0.38 | 0.00 | 12614 | -100 | -0.58 | FAIL |
| H2_opp_h21 | 6782 | 3269 | 0.36 | 0.93 | 0.14 | 5.3 | -46 | -7.4 | -1.75 | -3.2 | -1.06 | 0.00 | 4044 | -66 | -1.28 | FAIL |
| H2_opp_h63 | 6782 | 1593 | 0.47 | 0.93 | -0.09 | 8.8 | -48 | -6.6 | -1.43 | -1.7 | -0.60 | 0.00 | 3402 | -47 | -0.66 | FAIL |
| H3_down10_h21 | 18054 | 4319 | 0.45 | 0.93 | -0.13 | 8.1 | -47 | -7.0 | -1.57 | -2.2 | -0.77 | 0.00 | 11549 | -16 | -0.32 | FAIL |
| H3_down10_h63 | 18054 | 1640 | 0.59 | 0.93 | -0.15 | 12.2 | -49 | -3.7 | -0.79 | 1.2 | 0.39 | 0.00 | 9935 | 15 | 0.19 | FAIL |
| H3_down25_h21 | 11056 | 3928 | 0.48 | 0.93 | -0.11 | 8.7 | -43 | -5.7 | -1.45 | -1.1 | -0.43 | 0.00 | 7904 | -22 | -0.43 | FAIL |
| H3_down25_h63 | 11056 | 1619 | 0.56 | 0.93 | -0.04 | 11.3 | -43 | -4.3 | -1.00 | 0.5 | 0.17 | 0.00 | 7021 | -13 | -0.17 | FAIL |
| H4_dip20_h21 | 11668 | 2868 | 0.24 | 0.90 | -0.30 | 2.8 | -51 | -10.4 | -2.01 | -5.6 | -1.37 | 0.00 | 4927 | -38 | -0.36 | FAIL |
| H4_dip20_h63 | 11668 | 1468 | 0.18 | 0.90 | -0.46 | 1.0 | -58 | -14.5 | -2.45 | -9.1 | -2.32 | 0.00 | 4281 | -15 | -0.10 | FAIL |
| H4_dip30_h21 | 6556 | 1798 | 0.23 | 0.90 | -0.02 | 2.5 | -57 | -8.7 | -1.52 | -4.4 | -0.91 | 0.00 | 2728 | 24 | 0.17 | FAIL |
| H4_dip30_h63 | 6556 | 1168 | 0.19 | 0.90 | -0.39 | 1.2 | -62 | -13.3 | -1.99 | -8.0 | -1.55 | 0.00 | 2435 | 234 | 0.91 | FAIL |
| H5_small_h63 | 19697 | 1623 | 0.59 | 0.93 | 0.07 | 14.2 | -50 | -0.4 | -0.07 | 3.2 | 0.68 | 0.00 | 6987 | 9 | 0.08 | FAIL |
| H6_combo_h63 | 2927 | 1415 | 0.36 | 0.93 | -0.47 | 5.9 | -47 | -9.3 | -2.08 | -4.3 | -1.46 | 0.00 | 1960 | -19 | -0.21 | FAIL |

#### Sub-periods, placebo, capacity — liquid

| config | α 16-20 % | α 21-23 % | α 24-26 % | SR hedged | P-A med | P-A p95 | P-A post p95* | P-B med | P-B p95 | pos % ADV | SR cost×2 | t(α) cost×2 | SR delist−30% | early-end share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_officer_h63 | -4.1 | -0.7 | -15.2 | -0.24 | -0.89 | -0.60 | -0.47 | -0.19 | 0.24 | 0.033 | 0.45 | -1.54 | 0.51 | 0.006 |
| H1_officer_h126 | -5.3 | -3.9 | -18.9 | -0.51 | -0.90 | -0.50 | -0.39 | -0.32 | -0.13 | 0.036 | 0.40 | -1.82 | 0.43 | 0.012 |
| H1_all_h63 | -3.7 | -7.1 | -1.2 | -0.20 | -0.72 | -0.30 | -0.18 |  |  | 0.037 | 0.50 | -1.27 | 0.57 | 0.007 |
| H1_all_h126 | -4.1 | -6.1 | -9.1 | -0.39 | -0.78 | -0.42 | -0.30 |  |  | 0.028 | 0.48 | -1.56 | 0.52 | 0.012 |
| H2_opp_h21 | -8.6 | -2.0 | -10.8 | 0.14 | -0.78 | -0.41 | -0.29 | -0.07 | 0.22 | 0.024 | 0.20 | -2.50 | 0.36 | 0.002 |
| H2_opp_h63 | -4.9 | -6.5 | -9.4 | -0.09 | -0.68 | -0.21 | -0.09 | -0.23 | 0.13 | 0.029 | 0.41 | -1.76 | 0.47 | 0.008 |
| H3_down10_h21 | -5.1 | -9.2 | -6.8 | -0.13 | -1.01 | -0.73 | -0.58 | -0.19 | 0.12 | 0.026 | 0.27 | -2.50 | 0.45 | 0.002 |
| H3_down10_h63 | -0.4 | -7.4 | -4.3 | -0.15 | -0.84 | -0.51 | -0.22 | -0.16 | 0.10 | 0.029 | 0.52 | -1.12 | 0.59 | 0.006 |
| H3_down25_h21 | -2.2 | -9.6 | -7.1 | -0.11 | -0.96 | -0.64 | -0.64 | -0.13 | 0.24 | 0.022 | 0.32 | -2.38 | 0.48 | 0.003 |
| H3_down25_h63 | 2.2 | -11.7 | -7.3 | -0.04 | -0.84 | -0.50 | -0.37 | -0.13 | 0.21 | 0.026 | 0.50 | -1.34 | 0.56 | 0.006 |
| H4_dip20_h21 | -5.3 | -13.3 | -15.5 | -0.30 | -0.63 | -0.45 | 0.20 | -0.13 | 0.26 | 0.022 | 0.12 | -2.56 | 0.24 | 0.001 |
| H4_dip20_h63 | -5.2 | -24.1 | -19.8 | -0.46 | -0.82 | -0.66 | -0.02 | -0.08 | 0.21 | 0.023 | 0.13 | -2.70 | 0.18 | 0.004 |
| H4_dip30_h21 | -12.6 | -1.4 | -8.0 | -0.02 | -0.21 | -0.06 | 0.53 | -0.11 | 0.25 | 0.018 | 0.15 | -1.83 | 0.23 | 0.001 |
| H4_dip30_h63 | -6.9 | -22.3 | -13.3 | -0.39 | -0.51 | -0.33 | 0.27 | -0.15 | 0.28 | 0.020 | 0.15 | -2.16 | 0.19 | 0.003 |
| H5_small_h63 | 3.1 | -4.3 | -2.5 | 0.07 | -0.84 | -0.61 | -0.35 | -0.12 | 0.11 | 0.124 | 0.53 | -0.36 | 0.59 | 0.007 |
| H6_combo_h63 | -5.7 | -6.9 | -18.5 | -0.47 | -1.05 | -0.74 | -0.48 | -0.16 | 0.25 | 0.021 | 0.30 | -2.38 | 0.36 | 0.006 |

#### Criteria — liquid

| config | C1 SR≥0.8 & >SPY | C2 t≥2 | C3 ≥2/3 sub | C4 DSR≥0.9 | C5 placebo | C6 capacity | verdict |
|---|---|---|---|---|---|---|---|
| H1_officer_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H1_officer_h126 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H1_all_h63 | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| H1_all_h126 | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| H2_opp_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H2_opp_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down10_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down10_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down25_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down25_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip20_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip20_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip30_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip30_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H5_small_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H6_combo_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |

#### Hold-out (2026-05-23 … 2026-12-02, burned, descriptive) — liquid

| config | signals | trades | book ret % | SPY % | complete ev n | ev net-ex bps |
|---|---|---|---|---|---|---|
| H1_officer_h63 | 547 | 96 | 2.0 | -1.1 | 170 | -164 |
| H1_officer_h126 | 547 | 58 | 0.0 | -1.1 | 26 | -1376 |
| H1_all_h63 | 2161 | 120 | 6.3 | -1.1 | 487 | -22 |
| H1_all_h126 | 2161 | 80 | 3.7 | -1.1 | 94 | -42 |
| H2_opp_h21 | 301 | 164 | 0.5 | -1.1 | 138 | 19 |
| H2_opp_h63 | 301 | 90 | 2.8 | -1.1 | 92 | 39 |
| H3_down10_h21 | 792 | 227 | -3.1 | -1.1 | 381 | 4 |
| H3_down10_h63 | 792 | 103 | 2.8 | -1.1 | 267 | -115 |
| H3_down25_h21 | 496 | 200 | 5.0 | -1.1 | 250 | 108 |
| H3_down25_h63 | 496 | 91 | 9.0 | -1.1 | 181 | -203 |
| H4_dip20_h21 | 568 | 183 | 3.7 | -1.1 | 149 | 134 |
| H4_dip20_h63 | 568 | 91 | -2.2 | -1.1 | 99 | -365 |
| H4_dip30_h21 | 318 | 112 | 1.5 | -1.1 | 72 | 96 |
| H4_dip30_h63 | 318 | 85 | -7.7 | -1.1 | 51 | -350 |
| H5_small_h63 | 953 | 106 | 1.0 | -1.1 | 202 | -352 |
| H6_combo_h63 | 120 | 80 | -5.5 | -1.1 | 41 | -251 |

### Main table — strict universe (IS 2016-01 … 2026-05-22)

| config | signals | trades | SR net | SR SPY | SR hedged | CAGR % | MaxDD % | α SPY %/yr | t(α) NW | α IWM %/yr | t(α IWM) | DSR | ev n | ev net-ex bps | ev t_cl | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_officer_h63 | 6449 | 1599 | 0.46 | 0.93 | -0.40 | 8.7 | -53 | -7.5 | -1.68 | -2.1 | -0.74 | 0.00 | 3598 | -10 | -0.15 | FAIL |
| H1_officer_h126 | 6449 | 826 | 0.51 | 0.93 | -0.34 | 10.0 | -47 | -6.1 | -1.48 | -0.9 | -0.35 | 0.00 | 3074 | -89 | -0.61 | FAIL |
| H1_all_h63 | 27520 | 1640 | 0.51 | 0.93 | -0.33 | 9.9 | -51 | -6.1 | -1.43 | -0.6 | -0.20 | 0.00 | 10568 | -5 | -0.08 | FAIL |
| H1_all_h126 | 27520 | 840 | 0.57 | 0.93 | -0.28 | 11.3 | -49 | -4.9 | -1.22 | 0.5 | 0.19 | 0.00 | 8415 | -68 | -0.51 | FAIL |
| H2_opp_h21 | 4314 | 2435 | 0.36 | 0.93 | 0.20 | 4.9 | -46 | -6.1 | -1.51 | -2.2 | -0.66 | 0.01 | 2598 | -80 | -1.43 | FAIL |
| H2_opp_h63 | 4314 | 1537 | 0.64 | 0.93 | -0.20 | 12.4 | -42 | -3.1 | -0.82 | 2.0 | 0.82 | 0.00 | 2213 | -53 | -0.78 | FAIL |
| H3_down10_h21 | 11339 | 3929 | 0.46 | 0.93 | -0.10 | 8.1 | -47 | -6.6 | -1.64 | -1.6 | -0.56 | 0.00 | 7567 | -14 | -0.28 | FAIL |
| H3_down10_h63 | 11339 | 1621 | 0.67 | 0.93 | 0.19 | 15.8 | -50 | 0.5 | 0.09 | 5.3 | 1.25 | 0.01 | 6573 | 24 | 0.32 | FAIL |
| H3_down25_h21 | 7019 | 3432 | 0.52 | 0.93 | 0.00 | 8.9 | -44 | -4.7 | -1.24 | -0.0 | -0.00 | 0.00 | 5163 | -24 | -0.48 | FAIL |
| H3_down25_h63 | 7019 | 1606 | 0.52 | 0.93 | -0.19 | 9.9 | -48 | -6.0 | -1.55 | -0.7 | -0.29 | 0.00 | 4611 | -28 | -0.40 | FAIL |
| H4_dip20_h21 | 6620 | 2030 | 0.30 | 0.90 | -0.14 | 4.1 | -49 | -7.4 | -1.49 | -3.0 | -0.70 | 0.00 | 2951 | -24 | -0.23 | FAIL |
| H4_dip20_h63 | 6620 | 1296 | 0.33 | 0.90 | -0.31 | 5.4 | -52 | -9.6 | -1.70 | -4.1 | -0.97 | 0.00 | 2591 | 110 | 0.87 | FAIL |
| H4_dip30_h21 | 3394 | 1148 | 0.28 | 0.90 | 0.16 | 3.5 | -45 | -5.8 | -1.19 | -2.2 | -0.51 | 0.01 | 1509 | 69 | 0.49 | FAIL |
| H4_dip30_h63 | 3394 | 817 | 0.38 | 0.90 | 0.03 | 6.7 | -54 | -5.9 | -1.07 | -1.2 | -0.25 | 0.00 | 1351 | 422 | 1.66 | FAIL |
| H5_small_h63 | 6220 | 1552 | 0.63 | 0.93 | 0.04 | 15.3 | -46 | 0.1 | 0.02 | 4.2 | 0.93 | 0.00 | 2518 | 152 | 1.26 | FAIL |
| H6_combo_h63 | 1806 | 1137 | 0.47 | 0.93 | -0.21 | 8.0 | -46 | -6.0 | -1.52 | -1.0 | -0.34 | 0.00 | 1284 | 3 | 0.04 | FAIL |

#### Sub-periods, placebo, capacity — strict

| config | α 16-20 % | α 21-23 % | α 24-26 % | SR hedged | P-A med | P-A p95 | P-A post p95* | P-B med | P-B p95 | pos % ADV | SR cost×2 | t(α) cost×2 | SR delist−30% | early-end share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1_officer_h63 | -4.1 | -7.1 | -14.0 | -0.40 | -1.10 | -0.85 | -0.60 | -0.17 | 0.25 | 0.014 | 0.41 | -1.95 | 0.46 | 0.003 |
| H1_officer_h126 | -3.5 | -3.5 | -14.2 | -0.34 | -1.06 | -0.47 | -0.43 | -0.39 | 0.03 | 0.015 | 0.49 | -1.63 | 0.51 | 0.007 |
| H1_all_h63 | -6.3 | -3.9 | -6.6 | -0.33 | -0.84 | -0.52 | -0.33 |  |  | 0.013 | 0.46 | -1.73 | 0.51 | 0.005 |
| H1_all_h126 | -5.9 | -3.2 | -5.0 | -0.28 | -0.83 | -0.39 | -0.31 |  |  | 0.012 | 0.55 | -1.38 | 0.57 | 0.010 |
| H2_opp_h21 | -8.2 | 0.1 | -8.5 | 0.20 | -0.68 | -0.43 | -0.19 | -0.02 | 0.40 | 0.010 | 0.26 | -1.97 | 0.36 | 0.000 |
| H2_opp_h63 | -0.6 | -3.7 | -5.5 | -0.20 | -0.75 | -0.52 | -0.28 | -0.19 | 0.06 | 0.014 | 0.59 | -1.13 | 0.64 | 0.005 |
| H3_down10_h21 | -4.7 | -10.2 | -4.5 | -0.10 | -1.01 | -0.73 | -0.50 | -0.09 | 0.25 | 0.011 | 0.33 | -2.38 | 0.46 | 0.001 |
| H3_down10_h63 | -2.5 | 7.6 | -1.6 | 0.19 | -0.95 | -0.67 | -0.31 | -0.24 | 0.31 | 0.015 | 0.63 | -0.14 | 0.67 | 0.004 |
| H3_down25_h21 | -5.7 | -2.9 | -3.5 | 0.00 | -0.97 | -0.66 | -0.47 | -0.05 | 0.29 | 0.010 | 0.40 | -1.92 | 0.52 | 0.001 |
| H3_down25_h63 | -3.6 | -12.2 | -2.6 | -0.19 | -0.94 | -0.66 | -0.41 | -0.18 | 0.27 | 0.010 | 0.47 | -1.85 | 0.52 | 0.004 |
| H4_dip20_h21 | -9.4 | -2.1 | -8.3 | -0.14 | -0.42 | -0.24 | 0.43 | -0.06 | 0.29 | 0.009 | 0.22 | -1.81 | 0.30 | 0.000 |
| H4_dip20_h63 | -3.6 | -11.3 | -18.2 | -0.31 | -0.77 | -0.62 | 0.10 | -0.18 | 0.06 | 0.012 | 0.29 | -1.88 | 0.33 | 0.003 |
| H4_dip30_h21 | -10.1 | 2.1 | -5.2 | 0.16 | -0.08 | 0.08 | 0.49 | 0.03 | 0.38 | 0.009 | 0.23 | -1.38 | 0.28 | 0.001 |
| H4_dip30_h63 | -2.3 | -7.5 | -9.2 | 0.03 | -0.35 | -0.22 | 0.32 | -0.21 | 0.10 | 0.011 | 0.36 | -1.19 | 0.38 | 0.003 |
| H5_small_h63 | 1.2 | 5.3 | -9.7 | 0.04 | -1.20 | -0.89 | -0.56 | -0.19 | 0.25 | 0.057 | 0.59 | -0.19 | 0.63 | 0.004 |
| H6_combo_h63 | -6.2 | -1.5 | -9.5 | -0.21 | -1.01 | -0.75 | -0.38 | -0.18 | 0.24 | 0.010 | 0.43 | -1.73 | 0.47 | 0.002 |

#### Criteria — strict

| config | C1 SR≥0.8 & >SPY | C2 t≥2 | C3 ≥2/3 sub | C4 DSR≥0.9 | C5 placebo | C6 capacity | verdict |
|---|---|---|---|---|---|---|---|
| H1_officer_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H1_officer_h126 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H1_all_h63 | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| H1_all_h126 | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| H2_opp_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H2_opp_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down10_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down10_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down25_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H3_down25_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip20_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip20_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip30_h21 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H4_dip30_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| H5_small_h63 | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | FAIL |
| H6_combo_h63 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |

#### Hold-out (2026-05-23 … 2026-12-02, burned, descriptive) — strict

| config | signals | trades | book ret % | SPY % | complete ev n | ev net-ex bps |
|---|---|---|---|---|---|---|
| H1_officer_h63 | 362 | 90 | 5.8 | -1.1 | 121 | 162 |
| H1_officer_h126 | 362 | 53 | -0.8 | -1.1 | 17 | -1490 |
| H1_all_h63 | 1445 | 111 | 7.6 | -1.1 | 344 | 155 |
| H1_all_h126 | 1445 | 80 | 3.1 | -1.1 | 57 | -91 |
| H2_opp_h21 | 205 | 131 | 1.2 | -1.1 | 93 | 93 |
| H2_opp_h63 | 205 | 85 | 11.8 | -1.1 | 64 | 702 |
| H3_down10_h21 | 539 | 207 | 3.0 | -1.1 | 266 | 133 |
| H3_down10_h63 | 539 | 95 | 11.7 | -1.1 | 191 | 128 |
| H3_down25_h21 | 339 | 179 | 6.3 | -1.1 | 180 | 185 |
| H3_down25_h63 | 339 | 88 | 13.1 | -1.1 | 131 | 49 |
| H4_dip20_h21 | 375 | 139 | 3.5 | -1.1 | 100 | 242 |
| H4_dip20_h63 | 375 | 86 | 0.0 | -1.1 | 66 | -86 |
| H4_dip30_h21 | 203 | 85 | 4.6 | -1.1 | 45 | 238 |
| H4_dip30_h63 | 203 | 68 | -2.3 | -1.1 | 30 | -145 |
| H5_small_h63 | 380 | 86 | 8.4 | -1.1 | 85 | -52 |
| H6_combo_h63 | 83 | 69 | 3.5 | -1.1 | 29 | 451 |

