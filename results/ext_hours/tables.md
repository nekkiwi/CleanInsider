# Extended-hours limit orders on out-of-RTH Form 4 purchases: tables

Pre-registration: `docs/PREREG_EXT_HOURS.md` (commit 68957d2). Code: `scripts/research/ext_hours/` (build_events -> simulate -> analyze). Returns are per trade, net of costs, in excess of SPY total return; means are fill-weighted (weight = filled fraction of the target shares). t_cl clusters by non-overlapping 5-trading-day blocks of S1; CIs = block bootstrap over S1 calendar weeks (10,000 draws, seed 20261204). bps unless noted.

## Verdict (§8, mechanical): **NO-GO**

| group | G1 | G2 | G3 | G4 | G5 | G6 | all |
|---|---|---|---|---|---|---|---|
| AH | pass | FAIL | FAIL | FAIL | pass | FAIL | fail |
| PRE | pass | FAIL | FAIL | pass | FAIL | pass | fail |

Holm (primary family, one-sided): larger t_cl needs >= 1.96, the other >= 1.645. t_cl AH = 1.37, PRE = 0.76 -> pass AH = False, PRE = False.

- **AH**: G1 N_filled 1125, any-fill 41.3%; G2 mean +22.5, t_cl 1.37; G3 delta +5.1 (90% CI -11.7 .. +21.7); G4 x1 +22.5, x2 +10.5; G5 positive sub-periods 3/3, HO veto False; G6 k=25 +45.4, k=100 -10.4.
- **PRE**: G1 N_filled 228, any-fill 31.8%; G2 mean +30.3, t_cl 0.76; G3 delta +4.7 (90% CI -36.7 .. +46.2); G4 x1 +30.3, x2 +18.3; G5 positive sub-periods 2/3, HO veto True; G6 k=25 +37.0, k=100 +9.3.

## Primary configs (k = 50 bps, N = 60 min, L = 2 min, $10k), IS

| group | N_sig | any-fill | notional fill | N_filled | mean | median | hit | raw net | t_cl | 95% CI | trades/yr | delta vs NO (90% CI) | NO on same events | x2 costs | +25bp stress |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AH | 2724 | 41.3% | 21.4% | 1125 | +22.5 | +42.8 | 52.6% | +53.3 | 1.37 | -9.1 .. +54.9 | 108.4 | +5.1 (-11.7 .. +21.7) | +17.4 | +10.5 | -2.5 |
| PRE | 717 | 31.8% | 17.7% | 228 | +30.3 | +90.5 | 55.2% | +41.4 | 0.76 | -47.0 .. +107.3 | 22.0 | +4.7 (-36.7 .. +46.2) | +25.6 | +18.3 | +5.3 |

Sub-periods (IS) and hold-out:

| group | 2016-2020 | 2021-2023 | 2024-2026 | HO mean | HO t_cl | HO N_filled / N_sig | HO any-fill | HO delta vs NO |
|---|---|---|---|---|---|---|---|---|
| AH | +6.5 (t 0.23, n 422) | +33.4 (t 1.45, n 368) | +27.0 (t 0.83, n 335) | +107.1 | 2.52 | 91 / 148 | 61.5% | +86.6 |
| PRE | +38.8 (t 0.53, n 79) | +68.0 (t 1.16, n 77) | -15.0 (t -0.20, n 72) | -102.2 | -1.05 | 25 / 49 | 51.0% | -22.5 |

## Next-open counterfactual (NO), all signals

| group | period | n | mean | median | hit | t_cl | 95% CI |
|---|---|---|---|---|---|---|---|
| AH | IS | 2724 | -3.3 | +5.7 | 50.2% | -0.27 | -25.7 .. +17.1 |
| AH | HO | 148 | +6.5 | +35.7 | 50.7% | 0.24 | -45.6 .. +58.1 |
| PRE | IS | 717 | +26.9 | +118.8 | 55.1% | 1.43 | -7.6 .. +61.6 |
| PRE | HO | 49 | +3.6 | -8.5 | 49.0% | 0.07 | -122.1 .. +129.8 |

## Fall-through (FALL, descriptive): ext fill + remainder at S1 open

| group | k | N | N_sig | mean per signal | t_cl |
|---|---|---|---|---|---|
| AH | 0 | 10 | 2724 | -1.3 | -0.10 |
| AH | 0 | 60 | 2724 | +0.2 | 0.02 |
| AH | 0 | end | 2724 | +0.8 | 0.07 |
| AH | 25 | 10 | 2724 | -0.3 | -0.03 |
| AH | 25 | 60 | 2724 | +1.4 | 0.12 |
| AH | 25 | end | 2724 | +1.8 | 0.15 |
| AH | 50 | 10 | 2724 | -1.8 | -0.15 |
| AH | 50 | 60 | 2724 | -2.2 | -0.18 |
| AH | 50 | end | 2724 | -2.1 | -0.18 |
| AH | 100 | 10 | 2724 | -8.1 | -0.69 |
| AH | 100 | 60 | 2724 | -11.2 | -0.97 |
| AH | 100 | end | 2724 | -13.2 | -1.15 |
| PRE | 0 | 10 | 717 | +27.8 | 1.47 |
| PRE | 0 | 60 | 717 | +28.0 | 1.43 |
| PRE | 0 | end | 717 | +28.8 | 1.44 |
| PRE | 25 | 10 | 717 | +27.3 | 1.44 |
| PRE | 25 | 60 | 717 | +28.1 | 1.44 |
| PRE | 25 | end | 717 | +29.9 | 1.49 |
| PRE | 50 | 10 | 717 | +27.3 | 1.44 |
| PRE | 50 | 60 | 717 | +27.8 | 1.41 |
| PRE | 50 | end | 717 | +26.2 | 1.30 |
| PRE | 100 | 10 | 717 | +23.2 | 1.22 |
| PRE | 100 | 60 | 717 | +20.4 | 1.02 |
| PRE | 100 | end | 717 | +16.9 | 0.83 |

## Full grid (K = 24), IS, costs x1 (secondary family)

| group | k | N | N_sig | any-fill | notional fill | N_filled | mean | t_cl | 95% CI | delta vs NO | delta 90% lo | x2 | p (1-sided) | Holm p (24) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AH | 0 | 10 | 2724 | 13.9% | 7.0% | 379 | +56.2 | 2.27 | +4.9 .. +105.8 | +28.6 | -1.1 | +44.2 | 0.012 | 0.223 |
| AH | 0 | 60 | 2724 | 20.6% | 11.5% | 562 | +53.4 | 2.71 | +13.6 .. +93.6 | +29.9 | +8.9 | +41.4 | 0.003 | 0.078 |
| AH | 0 | end | 2724 | 24.1% | 14.0% | 656 | +46.0 | 2.45 | +9.0 .. +83.4 | +28.9 | +9.9 | +34.0 | 0.007 | 0.145 |
| AH | 25 | 10 | 2724 | 24.4% | 11.7% | 666 | +49.6 | 2.56 | +9.3 .. +88.5 | +25.2 | +3.2 | +37.6 | 0.005 | 0.111 |
| AH | 25 | 60 | 2724 | 34.1% | 18.7% | 929 | +45.4 | 2.79 | +13.4 .. +77.9 | +24.7 | +8.5 | +33.4 | 0.003 | 0.063 |
| AH | 25 | end | 2724 | 38.1% | 22.0% | 1037 | +43.0 | 2.68 | +11.0 .. +74.8 | +22.7 | +7.0 | +31.0 | 0.004 | 0.081 |
| AH | 50 | 10 | 2724 | 30.7% | 13.7% | 837 | +30.8 | 1.63 | -7.7 .. +68.3 | +10.9 | -9.1 | +18.8 | 0.052 | 0.928 |
| AH | 50 | 60 | 2724 | 41.3% | 21.4% | 1125 | +22.5 | 1.37 | -9.1 .. +54.9 | +5.1 | -11.7 | +10.5 | 0.085 | 1.000 |
| AH | 50 | end | 2724 | 45.8% | 25.1% | 1247 | +20.6 | 1.30 | -9.7 .. +51.8 | +4.6 | -11.0 | +8.6 | 0.097 | 1.000 |
| AH | 100 | 10 | 2724 | 36.2% | 16.4% | 986 | -9.6 | -0.54 | -43.1 .. +25.2 | -29.4 | -47.8 | -21.6 | 0.706 | 1.000 |
| AH | 100 | 60 | 2724 | 48.3% | 25.4% | 1317 | -10.4 | -0.70 | -40.6 .. +18.6 | -31.1 | -46.8 | -22.4 | 0.757 | 1.000 |
| AH | 100 | end | 2724 | 52.8% | 29.4% | 1439 | -12.7 | -0.87 | -41.5 .. +15.7 | -33.9 | -49.6 | -24.7 | 0.808 | 1.000 |
| PRE | 0 | 10 | 717 | 10.7% | 5.4% | 77 | +73.3 | 1.21 | -54.4 .. +190.9 | +15.4 | -32.0 | +61.3 | 0.112 | 1.000 |
| PRE | 0 | 60 | 717 | 19.0% | 11.1% | 136 | +23.4 | 0.49 | -71.0 .. +119.8 | +9.5 | -43.4 | +11.4 | 0.312 | 1.000 |
| PRE | 0 | end | 717 | 30.4% | 19.2% | 218 | +12.3 | 0.34 | -59.4 .. +84.2 | +9.6 | -28.9 | +0.3 | 0.366 | 1.000 |
| PRE | 25 | 10 | 717 | 16.9% | 7.9% | 121 | +55.0 | 1.06 | -50.5 .. +156.4 | +4.9 | -30.6 | +43.0 | 0.144 | 1.000 |
| PRE | 25 | 60 | 717 | 28.2% | 15.7% | 202 | +37.0 | 0.91 | -46.0 .. +119.2 | +7.7 | -34.9 | +25.0 | 0.183 | 1.000 |
| PRE | 25 | end | 717 | 41.7% | 26.8% | 299 | +42.6 | 1.36 | -21.8 .. +106.1 | +11.1 | -21.7 | +30.6 | 0.087 | 1.000 |
| PRE | 50 | 10 | 717 | 19.8% | 9.0% | 142 | +49.3 | 1.02 | -46.4 .. +143.5 | +4.3 | -30.2 | +37.3 | 0.155 | 1.000 |
| PRE | 50 | 60 | 717 | 31.8% | 17.7% | 228 | +30.3 | 0.76 | -47.0 .. +107.3 | +4.7 | -36.7 | +18.3 | 0.224 | 1.000 |
| PRE | 50 | end | 717 | 47.6% | 29.7% | 341 | +27.3 | 0.88 | -35.1 .. +88.2 | -2.3 | -36.9 | +15.3 | 0.188 | 1.000 |
| PRE | 100 | 10 | 717 | 25.7% | 11.0% | 184 | +3.5 | 0.08 | -87.6 .. +95.0 | -33.9 | -71.7 | -8.5 | 0.469 | 1.000 |
| PRE | 100 | 60 | 717 | 40.4% | 21.1% | 290 | +9.3 | 0.26 | -62.4 .. +82.2 | -30.9 | -71.2 | -2.7 | 0.397 | 1.000 |
| PRE | 100 | end | 717 | 58.0% | 35.2% | 416 | +4.7 | 0.17 | -50.5 .. +60.5 | -28.3 | -58.3 | -7.3 | 0.433 | 1.000 |

Grid hold-out (descriptive):

| group | k | N | N_sig | any-fill | N_filled | mean | t_cl |
|---|---|---|---|---|---|---|---|
| AH | 0 | 10 | 148 | 33.1% | 49 | +144.2 | 2.04 |
| AH | 0 | 60 | 148 | 48.0% | 71 | +143.4 | 2.62 |
| AH | 0 | end | 148 | 49.3% | 73 | +136.1 | 2.52 |
| AH | 25 | 10 | 148 | 45.3% | 67 | +145.6 | 2.90 |
| AH | 25 | 60 | 148 | 56.8% | 84 | +129.6 | 2.60 |
| AH | 25 | end | 148 | 59.5% | 88 | +132.3 | 2.71 |
| AH | 50 | 10 | 148 | 48.6% | 72 | +114.6 | 2.28 |
| AH | 50 | 60 | 148 | 61.5% | 91 | +107.1 | 2.52 |
| AH | 50 | end | 148 | 64.9% | 96 | +108.8 | 2.65 |
| AH | 100 | 10 | 148 | 54.7% | 81 | +42.4 | 0.73 |
| AH | 100 | 60 | 148 | 70.9% | 105 | +36.8 | 0.74 |
| AH | 100 | end | 148 | 74.3% | 110 | +41.7 | 0.87 |
| PRE | 0 | 10 | 49 | 28.6% | 14 | -208.2 | -2.09 |
| PRE | 0 | 60 | 49 | 34.7% | 17 | -166.1 | -1.75 |
| PRE | 0 | end | 49 | 44.9% | 22 | -102.3 | -1.18 |
| PRE | 25 | 10 | 49 | 36.7% | 18 | -149.2 | -1.29 |
| PRE | 25 | 60 | 49 | 49.0% | 24 | -88.4 | -0.89 |
| PRE | 25 | end | 49 | 55.1% | 27 | -43.4 | -0.56 |
| PRE | 50 | 10 | 49 | 36.7% | 18 | -153.0 | -1.32 |
| PRE | 50 | 60 | 49 | 51.0% | 25 | -102.2 | -1.05 |
| PRE | 50 | end | 49 | 63.3% | 31 | -73.3 | -1.04 |
| PRE | 100 | 10 | 49 | 40.8% | 20 | -143.8 | -1.48 |
| PRE | 100 | 60 | 49 | 55.1% | 27 | -132.2 | -1.56 |
| PRE | 100 | end | 49 | 67.3% | 33 | -126.5 | -1.77 |

## PRE subgroups (primary config)

| subgroup | period | N_sig | any-fill | notional fill | N_filled | mean | t_cl | delta vs NO | NO (all signals) | NO t_cl |
|---|---|---|---|---|---|---|---|---|---|---|
| premarket | IS | 477 | 39.2% | 23.1% | 187 | +41.3 | 0.97 | +5.6 | +51.9 | 2.65 |
| premarket | HO | 38 | 55.3% | 45.4% | 21 | -64.1 | -0.55 | -59.1 | +59.5 | 0.98 |
| overnight | IS | 240 | 17.1% | 6.8% | 41 | -44.1 | -0.54 | -1.6 | -22.6 | -0.67 |
| overnight | HO | 11 | 36.4% | 21.8% | 4 | -376.9 | -2.55 | +241.1 | -189.3 | -1.48 |

## Sensitivities (primary config, IS, descriptive)

| group | variant | N_sig | any-fill | notional fill | N_filled | mean | t_cl | 95% CI | delta vs NO |
|---|---|---|---|---|---|---|---|---|---|
| AH | primary L=2 $10k | 2724 | 41.3% | 21.4% | 1125 | +22.5 | 1.37 | -9.1 .. +54.9 | +5.1 |
| AH | L=5 | 2724 | 42.1% | 21.4% | 1147 | +20.1 | 1.22 | -12.1 .. +52.7 | -4.5 |
| AH | $50k notional | 2724 | 41.3% | 11.1% | 1125 | +28.2 | 1.34 | -12.3 .. +69.4 | -5.4 |
| AH | primary, costs x2 | 2724 | 41.3% | 21.4% | 1125 | +10.5 | 0.64 | -21.1 .. +42.9 | +7.1 |
| AH | primary, +25 bps ext entry stress | 2724 | 41.3% | 21.4% | 1125 | -2.5 | -0.15 | -34.1 .. +29.9 | -19.9 |
| PRE | primary L=2 $10k | 717 | 31.8% | 17.7% | 228 | +30.3 | 0.76 | -47.0 .. +107.3 | +4.7 |
| PRE | L=5 | 717 | 33.3% | 18.4% | 239 | +29.5 | 0.77 | -42.8 .. +101.7 | +9.3 |
| PRE | $50k notional | 717 | 31.8% | 8.7% | 228 | +8.3 | 0.16 | -92.2 .. +110.6 | +3.6 |
| PRE | primary, costs x2 | 717 | 31.8% | 17.7% | 228 | +18.3 | 0.46 | -59.0 .. +95.3 | +6.7 |
| PRE | primary, +25 bps ext entry stress | 717 | 31.8% | 17.7% | 228 | +5.3 | 0.13 | -72.0 .. +82.3 | -20.3 |

## RTH reference (descriptive): variant A's RTH events, k = 25, N = 10, L = 2

| period | N_sig | any-fill | notional fill | N_filled | mean | median | t_cl | 95% CI |
|---|---|---|---|---|---|---|---|---|
| IS | 950 | 94.2% | 91.2% | 895 | +39.9 | +69.7 | 3.16 | +13.8 .. +65.7 |
| HO | 36 | 100.0% | 96.1% | 36 | +127.6 | +173.5 | 1.93 | +0.6 .. +277.3 |

Variant A's pre-registered expectation: +64 bps net excess per trade.

## Fill-rate breakdown (share of signals, IS)

filled = full target; partial = some shares (volume cap / cancel); no_bars = no print in the order window; ran_away = prints but none below the limit; cap_zero = trade-through only in bars with < 10 shares; target_zero = limit > notional.

| group | k | N | filled | no_bars | partial | ran_away |
|---|---|---|---|---|---|---|
| AH | 0 | end | 9.5% | 39.8% | 14.6% | 36.1% |
| AH | 0 | 10 | 4.7% | 58.3% | 9.2% | 27.8% |
| AH | 0 | 60 | 7.8% | 44.8% | 12.8% | 34.6% |
| AH | 25 | end | 15.2% | 39.8% | 22.8% | 22.1% |
| AH | 25 | 10 | 7.3% | 58.3% | 17.2% | 17.3% |
| AH | 25 | 60 | 12.3% | 44.8% | 21.8% | 21.1% |
| AH | 50 | end | 16.9% | 39.8% | 28.9% | 14.4% |
| AH | 50 | 10 | 8.1% | 58.3% | 22.6% | 11.0% |
| AH | 50 | 60 | 13.8% | 44.8% | 27.5% | 13.9% |
| AH | 100 | end | 20.0% | 39.8% | 32.8% | 7.4% |
| AH | 100 | 10 | 9.8% | 58.3% | 26.4% | 5.5% |
| AH | 100 | 60 | 16.5% | 44.8% | 31.8% | 6.9% |
| PRE | 0 | end | 13.8% | 27.1% | 16.6% | 42.5% |
| PRE | 0 | 10 | 3.2% | 68.1% | 7.5% | 21.2% |
| PRE | 0 | 60 | 7.3% | 50.3% | 11.7% | 30.7% |
| PRE | 25 | end | 18.8% | 27.1% | 22.9% | 31.2% |
| PRE | 25 | 10 | 4.6% | 68.1% | 12.3% | 15.1% |
| PRE | 25 | 60 | 10.0% | 50.3% | 18.1% | 21.5% |
| PRE | 50 | end | 20.4% | 27.1% | 27.2% | 25.4% |
| PRE | 50 | 10 | 5.0% | 68.1% | 14.8% | 12.1% |
| PRE | 50 | 60 | 11.4% | 50.3% | 20.4% | 17.9% |
| PRE | 100 | end | 24.1% | 27.1% | 33.9% | 14.9% |
| PRE | 100 | 10 | 6.1% | 68.1% | 19.5% | 6.3% |
| PRE | 100 | 60 | 13.5% | 50.3% | 26.9% | 9.2% |

## Exit reasons (primary config, filled trades)

| period | exit_reason | AH | PRE |
|---|---|---|---|
| HO | sl | 28 | 10 |
| HO | sl_gap | 1 | 3 |
| HO | time | 17 | 3 |
| HO | tp | 37 | 9 |
| HO | tp_gap | 8 | 0 |
| IS | sl | 267 | 70 |
| IS | sl_gap | 43 | 11 |
| IS | time | 365 | 45 |
| IS | tp | 398 | 97 |
| IS | tp_gap | 52 | 5 |

Delisted / early-ended trades (prices end before the time exit; exit at the last available close), filled trades by group x config:  (none). Filled orders without a fill-day factor (not evaluable): 0.

Reference price source (primary config, share of signals):

| group | sub | ref_src | share |
|---|---|---|---|
| AH | ah | bar | 100.0% |
| PRE | overnight | bar | 98.4% |
| PRE | overnight | fallback | 1.6% |
| PRE | premarket | fallback | 51.3% |
| PRE | premarket | bar | 48.7% |

## Event funnel

| step | n | ah | rth | premarket | overnight | excl_close_gap | excl_pre_gap |
|---|---|---|---|---|---|---|---|
| r_liquid_ceocfo | 5941 | 0 | 0 | 0 | 0 | 0 | 0 |
| classified | 5941 | 3622 | 1216 | 703 | 318 | 52 | 30 |
| excluded windows dropped | 5859 | 3622 | 1216 | 703 | 318 | 0 | 0 |
| price guard [0.5, 2] | 5765 | 3577 | 1186 | 689 | 313 | 0 | 0 |
| issuer cooldown 5 td | 4656 | 2893 | 991 | 518 | 254 | 0 | 0 |
| daily bars available | 4656 | 2893 | 991 | 518 | 254 | 0 | 0 |
| factor guard (dropped) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no IS/HO period (exit past window) | 32 | 21 | 5 | 3 | 3 | 0 | 0 |
| factor guard + period kept | 4624 | 2872 | 986 | 515 | 251 | 0 | 0 |
| with SIP minute bars (signals) | 4624 | 2872 | 986 | 515 | 251 | 0 | 0 |

Events (after guards, in a period) without any SIP minute bars for the symbol: 0 ({}); missing minute file: 0.

## Deviations / fixes

- None to the pre-registered procedure. Implementation choices where the
  pre-registration is silent (fixed before any return was computed):
  - TP on days after S1: an open >= TP also exits at TP (no gap credit), as on S1.
  - Period membership uses the *scheduled* time-exit day (S1 + 5), the latest
    possible exit, so every config and NO share one event set per period.
  - The factor-jump guard is evaluated per event on [order day, S1 + 5] and drops
    the event from every config and from NO alike.
  - Reference search: the minute store starts at 04:00 ET of the acceptance date, so
    for pre-market / [00:00, 04:00) / non-trading-day events the prior evening's
    after-hours prints are not available; the reference then falls back to the last
    raw daily close (= the last RTH close), as specified.
  - SPY entry for ext fills = SPY close of the last minute bar ending at or before the
    start of the first fill bar (fallback: the last SPY daily close before the fill);
    SPY exit = adjusted close of the trade's exit day (for delisted trades the
    scheduled exit day, as backtest_v2.fixed_exit).
  - Limits are not rounded to the $0.01 tick (effect < 1 bp at >= $10 prices).
  - Events with no SIP minute bars at all for the symbol in the store window are
    excluded (data gap; counted in the funnel), as the latency study.
  - RTH reference: OCO armed on the fill day's remaining RTH minute bars after the
    bar completing the fill (SL wins ties), then daily bars; time exit close F + 5.
