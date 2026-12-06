# Idle-cash sleeve study: report

Pre-registration: `docs/PREREG_IDLE_CASH.md` (commit 4e8cf5c, made before any sleeve return
was computed). Full tables and deviations: [`tables.md`](tables.md). Red team:
`redteam_findings.csv`. Code: `src/research/` (point-in-time XBRL loader, sleeves,
combined-account simulator) and its tests.

## Question

Variant A holds about 1.5 positions at 10 % each, so about 85 % of the account is idle.
Which simple, documented sleeve should hold that capital? The test is whether the combined
account (A + sleeve) beats A + T-bill, measured by Sharpe ratio and maximum drawdown, with
no A signal left unfunded.

## Verdicts

| Sleeve | Verdict | Why |
|---|---|---|
| S1: T-bill ETF (BIL, then SGOV) | **GO** | Sharpe 0.82 → 1.13 vs A + cash, with no extra drawdown |
| S2a: trend-following, Faber 10-month SMA | NO-GO | ΔSharpe vs A + T-bill: −0.007 in-sample (p 0.53), −0.16 in the holdout |
| S2b: 12-month absolute momentum | NO-GO | ΔSharpe −0.063 in-sample (p 0.64), −0.17 in the holdout |
| S3a: stock factor sleeve (momentum + quality) | INCONCLUSIVE | Fails the feasibility gate: 593 names have both signals, 700 were needed. Its numbers are also poor (ΔSharpe −0.17 in-sample, −0.79 in the holdout). |
| S3b: factor ETFs (MTUM + QUAL) | NO-GO | Fails the drawdown gate: the long-history proxy fell 33 % in 2007–09 |

## Combined account

Funding rule F-b, 60 % risky sleeve, Sharpe in excess of 3-month T-bills, 2016-02 to 2026-12.

| Config | CAGR | Sharpe | MaxDD | Holdout Sharpe | Unfunded A signals |
|---|---|---|---|---|---|
| A + cash | 6.5 % | 0.82 | −10.8 % | 0.79 | 0 |
| **A + T-bill** | **8.2 %** | **1.13** | **−10.9 %** | **1.60** | **0** |
| A + S2a | 10.3 % | 1.11 | −12.1 % | 1.44 | 0 |
| A + S2b | 10.1 % | 1.07 | −14.0 % | 1.43 | 1 |
| A + S3a | 13.8 % | 0.82 | −22.5 % | 0.81 | 1 |
| A + S3b | 15.4 % | 1.04 | −19.6 % | 1.17 | 1 |
| A + SPY (benchmark) | 15.6 % | 1.10 | −20.6 % | 1.30 | 1 |
| A + 60/40 (benchmark) | 12.1 % | 1.11 | −15.3 % | 1.33 | 1 |

Standalone over the same period: SPY earned 15.0 % CAGR (Sharpe 0.74, MaxDD −33.7 %), and
60/40 earned 9.4 % (Sharpe 0.69, MaxDD −21.2 %). The A-only account reproduces A's
published statistics exactly. All rows were recomputed from the saved daily NAVs.

**Reading the table.** The risky sleeves add return but not risk-adjusted return. They
raise CAGR by moving the account toward market exposure, while Sharpe stays flat or falls
and drawdown doubles. T-bills improve Sharpe at no cost to drawdown.

## Funding rule

- Keep a **10 % cash buffer** (one A slot) and put the rest in SGOV.
- When more than one A signal fires on the same day, sell SGOV at the market to fund the
  extra entries.
- This needs a margin-type account. In a cash account, settlement would risk good-faith
  violations: about 100 signals under T+2 and 2–3 under T+1.
- A pure cash buffer does not work. At 40 % it leaves 20 % of signals unfunded, and at
  70 % about 2.8 %.

## Long-history stress (60 % sleeve + 40 % T-bill)

| Sleeve | 2000–02 | 2007–09 |
|---|---|---|
| S2a, trend SMA | +13.1 % | +1.3 % (MaxDD 9 %) |
| S2b, absolute momentum | +9.7 % | +3.1 % |
| Factor proxy (Ken French) | −24.8 % | −31.4 % |
| SPY | −28.2 % | −36.1 % |
| 60/40 | −9.6 % | −19.5 % |

Trend-following protects well in crashes, but it did not improve Sharpe from 2016 to 2026.
It is insurance, not return.

## Red team

There were 19 findings: no bugs and no verdict changes. Every risky sleeve still has a
holdout ΔSharpe below 0 in each of these checks:
- at a 75 % sleeve weight;
- at double costs;
- under margin funding;
- with 2020 or 2022 removed.

## Caveats

- **S1's GO is relative to cash at 0 %.** Two signals were cut by A's own 100 % gross cap.
  They are excluded from the "unfunded" count because they also fall short with A + cash.
- **Alpaca's adjusted prices are unreliable here.** They failed the validation against
  Yahoo for 6 of 7 ETFs, because of dividend errors and bad March-2020 closes. The sleeves
  use Yahoo prices, which Stooq confirms.
- **One regime.** The test period was a US bull market, and T-bill yields were high after 2022.
- **Live change needed.** Turning the sweep on means changing `config/live.yaml`. The
  `cash_sweep` section is documented there as cash management outside the pre-registered
  rule. Check it against A's gross-exposure handling before enabling.
