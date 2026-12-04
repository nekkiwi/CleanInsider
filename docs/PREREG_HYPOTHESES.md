# Pre-registration: literature-based insider-purchase rules at longer horizons

Written and committed 2026-12-04 **before any return of any rule below was computed**.
The git commit that adds this file is the proof of order. Only outcome-free facts were
inspected beforehand: schemas, event counts per universe, data availability (SEC
data-set URLs, XBRL API, benchmark files). Implementation: `scripts/research/hypotheses.py`.
Report: `results/hypotheses.md`.

Context: about 1,620 configurations were tried before this study (`results/latency_dsr.json`:
1,470 latency configs, plus ML and skeptic variants). At horizons of 21 trading days or
less, next-open entry earns a net Sharpe of about 0.5–0.6. This study asks whether simple,
literature-motivated rules with **longer holds** produce a signal worth logging.
It does not propose live trading.

## 1. Common design (fixed for every hypothesis)

**Events.** Row-level OpenInsider purchases (`data/raw/openinsider_rows.parquet`: code P,
value ≥ $10k), aggregated to filings with `src.research.events.build_filings` (one record
per accession × insider). Amended filings (flag `A`) never trigger.
- Signal time is the EDGAR acceptance timestamp (ET). Every feature uses only data with
  timestamps at or before acceptance. Daily-bar features use bars strictly before the
  acceptance calendar date.

**Universes**, computed from Alpaca SIP daily bars strictly before the acceptance date:
- **liquid (primary):** last raw close ≥ $5 and 20-day median close×volume ≥ $1M
  (≥ 15 valid sessions).
- **liquid-strict (secondary):** close ≥ $10 and median $-vol ≥ $5M, the same as variant A.
- **Data guards** (applied to every config and every placebo alike):
  1. Drop the event if the prior raw close / insider purchase price is outside [0.5, 2].
     This catches ticker/entity mismatches and uses only point-in-time data.
  2. Drop a trade if any day in the hold has an adjusted daily log-return with
     |·| > 0.4 while the raw log-return has |·| < 0.1. That pattern is an adjustment
     artifact. Real splits move raw prices, so they are kept. The latency study's
     factor-jump guard would drop real splits, which matter at 6-month horizons.

**Entry.** The first regular-session open strictly after acceptance, at the raw daily open
from Alpaca SIP, converted to total-return units with that day's adjustment factor.

**Exit.** The close of entry day + H trading days (H = 21, 63 or 126), on the
split+dividend adjusted series, so returns are total returns.

**Costs.** Charged one-way at entry and exit: 10 bps + a half-spread proxy that depends
on size, `hs_bps = clip(30 / sqrt(adv20 / $1M), 2, 50)`. That gives 30 bps at $1M ADV,
13 bps at $5M, 6 bps at $25M and 2 bps at ≥ $225M.
- At a $100k book a position is ≤ 0.25% of ADV in this universe, so market impact is
  treated as negligible.
- Sensitivity: all costs ×2 (reported, not a gate).

**Delisting / survivorship.** OpenInsider includes delisted issuers, and Alpaca serves
delisted symbols.
- If prices end before the scheduled exit, the position is held at its last available
  close. Cash is released only at the scheduled exit day, which is conservative.
- Primary assumption: proceeds = last close. This is right for cash mergers and
  optimistic for failures.
- Pre-declared sensitivity: a −30% delisting return (Shumway 1997) on early terminations
  whose last raw close is < $5 (distress proxy).
- Also reported: the share of trades that end early.

**Portfolio** (primary performance object; capital-constrained, not averaged CARs):
- Start at $100k. Each new position gets 2.5% of the previous close's equity, with a
  maximum of 40 positions and gross ≤ 100%. No leverage.
- One position per ticker at a time. Signals for a ticker already held are ignored.
- If the book is full, the signal is skipped. Same-day signals are processed in
  acceptance order.
- Positions are marked to market daily on the adjusted close. Cash earns 0.
- The hedged series is daily return − Σ wᵢβᵢ·SPY return, with βᵢ = the 120-day beta at
  entry, shrunk 50% to 1 (`DailyPanel.beta_before`).

**Event-level stats** (secondary):
- Net excess = net stock total return − SPY total return over the same open→close
  window.
- Issuer dedupe: after a counted event, the next event for that ticker counts only once
  the previous hold has ended.
- t-stats cluster by non-overlapping blocks of entry days equal to H.

**Periods.**
- In-sample (IS): acceptance 2016-01-04 … 2026-05-22.
  - The IS portfolio uses IS events, with daily returns through 2026-05-22. Positions
    still open on that date are marked to market.
  - IS event-level stats use only events whose exit is ≤ 2026-05-22.
- Hold-out (HO): acceptance 2026-05-23 … 2026-12-02, already burned by earlier studies.
  It is reported separately as its own portfolio, marked to market through 2026-12-02.
  It is not a gate, and its long holds are mostly incomplete.
- Sub-periods (IS): 2016-01-04…2020-12-31, 2021-01-01…2023-12-31,
  2024-01-01…2026-05-22.

**Benchmarks.**
- SPY total return (Alpaca adjusted series).
- IWM and IWN total return (stooq adjusted files under `data/stooq_database`; stooq is
  verified dividend-adjusted against Alpaca SPY). They cover IS only and are reported
  as secondary alpha regressions.

**Metrics** (per config):
- Portfolio net CAGR, vol, Sharpe (raw), hedged Sharpe, MaxDD, average positions.
- α vs SPY from daily OLS `r = α + β·SPY + ε`, with Newey–West t (10 lags). Also α vs IWM
  (IS).
- Event-level n, mean/median net excess, t_cl, hit rate.
- Deflated Sharpe probability (Bailey–López de Prado, `backtest_v2.deflated_sharpe`),
  computed on the **hedged** daily series. A long-only book's raw Sharpe is mostly
  market beta: SPY's own Sharpe would "pass".
  - N = 1,620 + K, where K = the number of configs in this study (32 → N = 1,652).
  - Trial-Sharpe dispersion σ = 0.28 annualised (the latency registry,
    `results/latency_dsr.json`).
  - Skew and kurtosis come from the series.
- Capacity: the median position (at the $100k book's sizing) as a % of 20-day median
  $-vol.

## 2. Hypotheses (exactly these; K = 16 configs per universe × 2 universes = 32)

**Role sets** (via `src/common/insider_roles.py`; COO is a local regex,
`(?<![a-z])coo(?![a-z])|chief operating`):
- *officer* = CEO or CFO or President (not Vice President) or COO, from the filer's title.
- *all* = any insider.

**H2–H6 use the *all* role set**, as in Cohen–Malloy–Pomorski and the broader
literature. The features are the hypothesis.

| id | rule | parameters (pre-declared) | configs |
|---|---|---|---|
| H1 | long-horizon base | role ∈ {officer, all} × H ∈ {63, 126} | 4 |
| H2 | opportunistic (CMP 2012) | H ∈ {21, 63} | 2 |
| H3 | conviction ΔOwn | ΔOwn ≥ {10%, 25%} × H ∈ {21, 63} | 4 |
| H4 | dip-buying | prior 60-td total return ≤ {−20%, −30%} × H ∈ {21, 63} | 4 |
| H5 | small size | market cap < trailing median of the liquid universe, H = 63 | 1 |
| H6 | combination | opportunistic AND (ΔOwn ≥ 10% OR dip ≤ −20%), H = 63 | 1 |

**H2 — routine vs opportunistic.** The insider is identified by reporting-owner CIK across
all issuers.
- Source: the SEC DERA insider-transactions data sets (Form 3/4/5 quarterly, 2013Q1+),
  open-market codes P and S. Only filings with FILING_DATE strictly before the signal's
  acceptance date count.
- For a signal in calendar year Y:
  - The insider has **history** if they traded (P or S) in each of Y−1, Y−2 and Y−3.
  - **Routine** = history, and a trade in the same calendar month in each of Y−1, Y−2
    and Y−3.
  - **Opportunistic** = history and not routine.
  - Without history the insider is unclassified (excluded).
- Fallback, declared now: if the SEC data sets cannot be obtained for 2013–2026, use
  OpenInsider purchase history only (≥ $10k, acceptance < signal), and say so.

**H3 — ΔOwn.**
- Defined as OpenInsider's ΔOwn on the filing: shares bought / holdings before the
  trade, as a %, the maximum over the filing's rows. It comes from the Form 4 itself,
  so it is point-in-time.
- "New" (no prior holdings) and ">999%" count as +∞ and pass both thresholds.
- Missing values are excluded.

**H4 — dip.** The total-return close at the last session before the acceptance date ÷
the close 60 sessions earlier, − 1. Both prices must exist.

**H5 — size**, made point-in-time as follows:
- Shares = the latest XBRL `dei:EntityCommonStockSharesOutstanding` for the issuer CIK.
  If dei is missing, use `us-gaap:CommonStockSharesOutstanding`. Fetched via the SEC
  companyconcept API.
  - The fact's **FILED date must be strictly before the acceptance date**, and its
    period end must be within 400 days of the signal.
  - Shares are split-adjusted to the signal date using the Alpaca raw/adjusted close
    ratio, rounded to a split ratio when it moves > 20%.
- Market cap = shares × last raw close before the acceptance date.
- The threshold is the median market cap of all liquid-universe events (any role)
  accepted in the previous 252 trading days. It is cross-sectional and point-in-time.
- **Drop rule (declared now):** if fewer than 70% of liquid-universe events get a
  point-in-time market cap, H5 is dropped, not run. Current fundamentals are never used.

**H6** is the only combination, declared now.

**10b5-1** (not a hypothesis): for 2023-04+ filings, the data-set flag AFF10B5ONE
(if present) is used to report descriptively the share of flagged purchases and their
event-level net excess for H1-officer-63. Nothing more is done with it.

## 3. Placebos (per config, 100 draws each, same portfolio engine)

- **P-A, insider-free dates on the same stock.** For each selected event:
  - Draw an entry day uniformly within ±250 trading days of the real entry, excluding
    ±21 trading days around any purchase filing for that ticker.
  - The draw must pass the same universe filter and data guards, and for H4 the same
    dip condition, evaluated at the placebo date.
  - The placebo must lie in IS and its exit must be ≤ 2026-05-22.
  - This tests whether the insider purchase matters beyond stock and timing-in-sample.
- **P-B, label shuffle** (H1-officer and H2–H6): draw an equal-size random subset of
  the same universe's *all-insider* events. This tests whether the feature/label adds
  anything over the base.
- Statistic: hedged Sharpe of the IS portfolio. **"Clearly worse"** = the real config's
  value exceeds the 95th percentile of the placebo draws.

## 4. Success criteria (declared now; all must hold, in the liquid universe; IS)

1. Raw net portfolio Sharpe ≥ 0.8 **and** above SPY total-return Sharpe on the same days.
2. α vs SPY Newey–West t ≥ 2.0.
3. α > 0 in at least 2 of the 3 sub-periods.
4. Deflated Sharpe probability (hedged series, N = 1,652) ≥ 0.9.
5. Placebo: above the 95th percentile of P-A, and of P-B where applicable.
6. Capacity: median position ≤ 5% of 20-day median $-vol at the $100k book.

**Verdict per config:**
- **PASS**: all six criteria hold.
- **LOG-WORTHY**: criteria 2, 3 and 5 hold. The signal is real but too weak or
  deflation-limited, so it is worth only a free paper-only forward log.
- **FAIL**: otherwise.

Liquid-strict results are reported for every config but cannot rescue a liquid FAIL.
HO is descriptive only. Nothing here can lead to live trading. A PASS would at most
justify a new, separate pre-registration of a forward paper log.

## 5. Not allowed after this commit

- Changing thresholds, holds, role sets, costs, universes, sizing, guards or criteria.
- Adding hypotheses or combinations.
- Picking the "best" universe or hold.

Bugs may be fixed. Every fix is listed in the report with its effect.
