# Skeptic review: liquid CEO/CFO, immediately fillable, TP/SL 5%/5d (2026-12-03)

## Verdict: SURVIVES, but in a narrower form (RTH-only, CEO/CFO, latency ≤ 5 min). Pre-market fails. AH is weak and can't be traded on IEX.

I reproduced the reported numbers exactly: IS Sharpe d1_pskip 1.425, d5_pskip 1.400, d1_skip 1.594, d5_skip 1.601.

## 1. Look-ahead audit: clean
- `pskip` gate: it uses $vol of bars in [start-5, start), and all of those bars end at or before decision time. The only extra condition is ">0 volume in the fill window", which is benign. `skip` uses the fill window's own $vol, which is mild look-ahead. The claim holds without it.
- Daily bars are **RTH-only**: daily high equals the RTH-minute high in 98.7% of cases and the all-session high in only 72% (374 sym-days checked). Pre-market fills therefore use the entry-day RTH bar, which is after the fill. RTH fills use only minutes after the fill window, and the remainder takes SL first. AH fills skip the entry day. Fills are conservative throughout.
- Liquidity uses daily bars strictly before the acceptance date. The role comes from the filing's own title. Dedupe is point-in-time (PIT).
- Survivorship: 1.2-3.9% of CEO/CFO filings with insider price ≥ $10 have no Alpaca bars. The rate is flat by year, so the impact is small.

## Evidence table (d1_pskip unless noted; IS x1)
| test | result |
|---|---|
| event net-excess | +60 bps, t_cl 5.2, hit 58%, n=1333 |
| sub-periods SR | 1.24 / 1.57 / 1.60 |
| per year ex-bps | 2016 -8, every other year +34..+146 |
| block bootstrap SR 95% CI (21-day blocks) | 0.81-2.08 |
| costs x2 / x3 | SR 1.03 / 0.64 (all sessions); RTH-fill 1.20 / 0.96 |
| top-10 trades / top-5 tickers / top-10 weeks share of P&L | 9% / 12% / 35% |
| ex-2020; ex top 1% trades | SR 1.52; 1.29 (+55 bps) |
| HO rank among 380 configs | 3rd (d1_pskip), 10th (d5_pskip). IS→HO Spearman over all configs is 0.04, and tpsl configs were favoured in a falling HO market (SPY -59 bps per 5d) |
| **placebo**: same tickers, 200 random dates ±10-250 td, same exit | SR mean -0.24 (95th pct 0.22), ex -33 bps. P(placebo ≥ claim) = 0 |
| shifted -20 / +60 td | SR -1.14 / +0.15 |
| same events, entered at next-day open | +7.5 bps, SR 0.39 → **the edge sits between fill and the next open** |
| tpsl vs h5, same events | gross 94 vs 98 bps. SD 429 vs 838 bps → Sharpe gain comes from truncation |

## 2. Session split (d1_pskip IS)
| session | n | ex bps | t_cl | SR | P&L share | HO n / bps / SR |
|---|---|---|---|---|---|---|
| pre | 54 | -41 | -0.8 | -0.18 | -2% | 22 / -78 / -0.89 |
| rth | 908 | +69 | 5.2 | 1.41 | 76% | 35 / +173 / 2.62 |
| ah | 371 | +52 | 2.5 | 0.90 | 26% | 56 / +187 / 2.78 |

**RTH-fill-only, d1_pskip:** n=889, +71 bps, t 5.3, SR 1.45 (hedged 1.70), MaxDD -8%. Sub-periods 1.44 / 1.23 / 1.82. HO n=34, +165 bps, SR 2.39. Under x3 costs SR is 0.96.

**RTH, no volume gate, d5** (deployable on IEX; in RTH the gate passes about 95% of events): n=895, +64 bps (SD 373), t 4.8, SR 1.23, sub-periods 1.21 / 1.01 / 1.64. HO: n=35, +177 bps, SR 2.59. By delay, SR is d2 1.38, d5 1.23, d10 1.05.

## 3. Neighbourhood: a plateau, not a knife-edge (IS SR, HO SR)
- Delay, pskip: d1 1.42 (2.54), d5 1.40 (1.86), d15 1.18 (2.54), d30 0.97 (2.14). The decay is monotonic, so speed matters.
- Exits:
  - Brackets: ±3 1.76, ±4 1.74, ±5 1.42, ±7 1.16, +7/-4 1.42.
  - Hold: 3d 1.53, 10d 1.34, fixed h5 0.80.
- Universe: ADV $10M 1.38, px $20 1.32. Relaxed thresholds ($3M ADV or $5 price) give 1.44, but only 86-88% have minute coverage, so this is only partly testable.
- Role: **CEO-only 1.54 (HO 2.33)**; **CFO-only 0.93 (HO -0.34, n=29)**.

## 6. Sizing (IS x1, gross ≤ 100%)
| | slot 10% | 15% | 20% |
|---|---|---|---|
| all sessions CAGR/vol/MDD/SR | 9.4%/6.5%/-8.6%/1.43 | 13.2%/9.0%/-10.5%/1.43 | 17.0%/10.8%/-10.5%/1.51 |
| RTH-fill | 7.3%/4.9%/-8.1%/1.45 | 10.7%/7.1%/-10.5%/1.48 | 13.3%/8.8%/-10.8%/1.46 |

Average positions are 1.6 (all sessions) and 1.1 (RTH), with a maximum of 10. Trade rate is 10.7 per month (all) and 7.1 per month (RTH).

## Remaining risks
1. The config was picked post hoc. This is mitigated by the plateau, the placebo, DSR 0.93-0.98 and a sign-consistent HO.
2. The edge is intraday and decays with latency. Live entry has to happen within about 5 min of EDGAR acceptance.
3. Stops are modelled as filling exactly at -5%. 25 bps of slippage on the 23% of trades that stop out costs about 6 bps per trade.
4. HO is only about 35 RTH trades, in an unusual down market.

## Frozen pre-registration (forward paper test, starts 2026-12-04)
- **Universe:**
  - Non-amended Form 4 open-market purchases of at least $10k. The filer title must match the CEO/CFO regex (`src/research/events.py`).
  - Issuer last raw close ≥ $10 and 20d median $vol ≥ $5M, both computed from bars before the acceptance date.
  - Issuer dedupe: 5 trading days. Any qualifying filing blocks the window, whether or not it was filled.
- **Session:** EDGAR acceptance between 09:30 and 15:49 ET (12:49 on early-close days). Pre-market and AH filings are excluded.
- **Entry:** at acceptance +5 min, using a marketable limit (ask + 10 bps). Cancel if unfilled by +10 min. No volume gate.
- **Exit:**
  - Bracket from the fill price: TP limit +5%, stop -5%.
  - If neither is hit, sell market-on-close on the 5th trading day after the entry day.
- **Sizing:** 10% of equity per position, gross ≤ 100%, skip the trade if there is no room.
- **Costs assumed:** 7 bps one-way. Track implementation shortfall against the 5-min VWAP. Halt if the median shortfall exceeds 15 bps after 30 trades.
- **Expectation (IS):**
  - Per trade: net excess +64 bps (SD 373, median +119), raw net +72 bps (SD 425), hit 59%.
  - Rate: about 7.2 trades per month.
  - Portfolio: SR about 1.2, CAGR about 6%, MaxDD about -11%.
- **Stop rule:**
  - Looks at N = 40 / 80 / 120 / 160 / 200 trades. Stop if the mean net excess falls below 35 - 1.2816·373/√N bps, i.e. -41 / -18 / -9 / -3 / +1 bps.
  - **Pass** if the rule survives to N=200 and t ≥ 1.645.
  - Bootstrap operating characteristics: under μ=0, P(stop) is 65% and P(false pass) is 5.1%. Under μ=35 bps, P(wrongly stopped) is 23.5% and P(pass) is 36%. At the IS mean, P(pass) is 76%.
  - N=200 takes about 28 months. The early looks are mainly protection against implementation failure.

## Scripts and outputs
- s0_dailybar_check.py — daily bars RTH-only check
- common.py — shared loaders and stats
- s2_claim.py → s2_claim_out.txt — reproduction, sessions, concentration, HO rank, bootstrap, sizing
- s3_engine.py → neigh_trades.parquet — neighbourhood re-simulation
- s4_placebo.py → s4_placebo_out.txt, placebo_draws.csv
- s5_misc.py → s5_misc_out.txt — survivorship, timing, tpsl vs h5, years, roles
- s6_neighbourhood.py → s6_neighbourhood_out.txt, neighbourhood.csv
- s7_rth_nogate.py → s7_rth_nogate_out.txt — deployable RTH variant and stop-rule simulation
