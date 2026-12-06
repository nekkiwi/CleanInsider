# Pre-registration: Schedule 13D filings as an intraday, latency-sensitive signal

Written and committed 2026-12-04 **before any return, price move or intraday reaction
around any 13D filing was computed or looked at**. The git commit that adds this file is
the proof of order. Only outcome-free facts were inspected beforehand: index counts per
year and form type, parse-success rates, PIT-ticker coverage, liquidity pass counts and a
preliminary event count / session mix on a 410-filing dry run (final outcome-free counts
follow in `results/13d/event_counts.md`).
Implementation: `src/research/events_13d.py` (events, committed before this file),
`scripts/research/13d/` (returns). Report: `results/13d/report.md`.

Context: about 1,652 configurations were tried on insider purchases before this study
(`docs/PREREG_HYPOTHESES.md`). This study is a new event type and reuses v2's machinery
unchanged. It does not propose live trading.

## 1. Events (fixed; code `src/research/events_13d.py`, `build_events_13d.py`)

- **Source.** EDGAR quarterly `master.idx`, form types `SC 13D`, `SC 13D/A`, `SCHEDULE 13D`,
  `SCHEDULE 13D/A` (13G excluded). The full submission is parsed; filings whose header
  form type is not one of these four (e.g. combined `SC TO-T/A`) are dropped.
- **Signal time** = header `ACCEPTANCE-DATETIME` (America/New_York, to the second).
  Assumed public at acceptance (the EDGAR atom feed shows filings ~30–60 s later).
- **Subject** = header SUBJECT COMPANY (never the filer). **Ticker** = `TickerPIT.ticker_at
  (subject_cik, acceptance date)`: last Form 3/4/5 or OpenInsider ticker for that CIK seen
  strictly before the acceptance date within 730 days, None on ticker reuse. No ticker →
  excluded.
- **Liquid** (= v2 variant A): last raw close ≥ $10 and 20-session median $-vol ≥ $5M
  (≥ 15 valid sessions), Alpaca SIP daily bars strictly before the acceptance date.
- **Candidate screen** (before fetching, outcome-free): initial 13Ds whose index CIK has a
  PIT ticker passing a loose $5 / $2M filter the day before `date_filed`; amendments the
  same, plus a non-subject index name on the activist list (any tier).
- **Streams.** Initial = `SC 13D` / `SCHEDULE 13D`. Amendment = the `/A` forms.
- **Issuer dedupe** (per stream): the first event per ticker is kept; later events of the
  ticker within 5 trading days of a kept event are dropped. Same-day duplicates → the
  earliest acceptance.
- **Window.** Acceptance 2016-01-04 … 2026-11-24 (day-5 exits complete by 2026-12-03).
- **Split by time:** train = acceptance < 2022-01-01; **holdout** = 2022-01-01 … 2026-11-24.
  Nothing is fitted on train; the split tests stability. The holdout spans the Feb 2024
  5-business-day deadline and the Dec 2024 structured-XML form change.
- **Session** (exchange calendar): pre 04:00–09:30, rth 09:30–close, ah close–20:00,
  night = otherwise or non-trading day.

## 2. Filters (fixed before any return; all point-in-time from the filing itself)

- **activist_primary:** a FILED BY / group-member name matches the curated list in
  `src/research/activists_13d.py`, tier `primary` (31 names, each with a documented
  campaign ≤ 2015; post-2015 activists excluded by construction).
- **purpose_kw:** Item 4 matches any of: `strategic alternative`;
  `\bnominat(e|es|ed|ion|ions)\b`; `proxy (contest|fight|solicitation)|solicit\w* (of )?
  proxies`; `board representation|board seats?`; `(sale|sell) (of )?the (company|issuer)`;
  `(letter|presentation) to the (board|company|issuer)|(delivered|sent) (a|the) letter`.
  (The `nominat` pattern was word-bounded on 2026-12-04, before this file, after a
  dry run showed "denominated" / "Nominating Committee" matches; no return was seen.)
- **stake_ge10:** max cover-page row 13 percent of class ≥ 10.0 (missing → False).
- **amendment:** the amendment stream.

## 3. Hypotheses (exactly these; the gated family has K_g = 6)

All require ticker, liquid, dedupe within their stream.

| id | population | expectation |
|---|---|---|
| F0 | all initial 13Ds | base effect |
| F1 | F0 ∧ activist_primary | known activist > base |
| F2 | F0 ∧ purpose_kw | stated campaign > base |
| F3 | F0 ∧ stake_ge10 | larger stake > base |
| F4 | amendment ∧ activist_primary ∧ Item 4 present ∧ purpose_kw | escalation by a known activist |
| F5 | F1 ∧ purpose_kw | activist with campaign language |

**Primary config (one per hypothesis): entry `d5_pskip`, exit OCO ±5 % / 5 days.**

- **Entry** (`src/research/backtest_v2.compute_entry`, unchanged): VWAP of 1-min SIP bars
  starting in [ceil(t+5 min), +5 min), only inside 04:00–20:00 on a trading day, gate
  `prior` = ≥ $100k traded in the 5 minutes before the window (known at decision time),
  window needs some volume. **Unfilled → no trade** (no fall-through). Night filings are
  therefore unfilled. This is the analogue of v2's "limit at ask + slippage, cancel if
  not filled within minutes".
- **Exit** `backtest_v2.tpsl_exit(tp=+0.05, sl=−0.05, max_days=5)`: conservative daily-bar
  OCO from the fill (SL wins same-bar ties, gaps fill at the open, intraday remainder of
  the entry day from RTH minute bars), else the close of entry day + 5 sessions.
- **Costs** (`backtest_v2`): one-way 7 bps for RTH fills, 25 bps for extended-hours
  fills, at entry and exit. Sensitivity ×2 (gate G4) and ×3 (reported).
- **Data guards:** drop a trade if the adjusted/raw factor jumps inside the hold while the
  raw price does not (adjustment artefact, as in the latency study). Delisting → last
  available close.

**Primary metric:** event-level mean **net excess return** = net trade return − SPY total
return over the same entry→exit interval (same convention as
`scripts/research/run_latency_study.py`). t-stats `t_cl` cluster by non-overlapping
5-trading-day blocks of entry days.

## 4. Reported for every hypothesis (not gates unless listed in §6)

- N events, N filled, **fill rate** at d5 (filled / events), by session.
- Gross and net mean / median, SD, hit rate, `t_cl`; train, holdout, full.
- Block-bootstrap 95 % CI of the full-sample and holdout mean net excess (weekly blocks of
  entry dates, 10,000 draws, seed 13).
- **Reaction path (descriptive):** from p0 = close of the last 1-min bar starting before
  acceptance on that day (04:00–20:00; else the prior regular close) to acceptance +1, 5,
  10, 30, 60 min, same-day close, next open, closes of days 1–5; raw and minus SPY; split
  rth / ah / pre / night. Mean, median, N.
- Portfolio (`backtest_v2.simulate_portfolio`, 10 % slot, gross ≤ 100 %): CAGR, vol,
  Sharpe, hedged Sharpe, MaxDD, average positions, trades per month.
- Capacity: median 5-min window $-vol at the fill vs the position size ($10k at a $100k
  book; also $100k).
- By year; by session; RTH-only fills (the only part tradeable on Alpaca's IEX feed live).

## 5. Exploratory grid (reported with the count, never gated)

Entries {d1_pskip, d5_pskip, d5_skip, next_open} × exits {OCO ±5/5d, ±3/5d, ±8/5d, +10/−5
5d, fixed close day 5, fixed close day 1} × F0–F5 = **144 configs**. For the grid: Holm
over all 144 on holdout one-sided p, and the Deflated Sharpe probability of the best
grid portfolio with N = 1,652 + 144 + 6 trials and σ_trial = 0.28 (latency registry).

## 6. Gates (declared now)

For a gated hypothesis H (primary config):

- **G1 train:** mean net excess > 0 and `t_cl` ≥ 2.0.
- **G2 holdout:** mean net excess > 0 and **Holm-adjusted** one-sided p < 0.05 across the
  6 gated hypotheses (family-wise α = 0.05).
- **G3 power:** ≥ 40 filled holdout trades.
- **G4 robustness:** full-sample block-bootstrap 95 % CI of mean net excess > 0, and full
  mean net excess > 0 at ×2 costs.
- **G5 placebo:** full-sample mean net excess above the 95th percentile of 20 placebo
  draws. Placebo = the same subject ticker at the same ET time of day on a uniformly drawn
  trading day within ±250 sessions, excluding ±21 sessions around any 13D (index) on that
  subject CIK, passing the same liquidity filter, same entry/exit/cost machinery.
- **G6 fill:** fill rate ≥ 40 % of H's events.

**Verdict:**
- **GO** (worth a separate pre-registered shadow/paper variant): some H passes G1–G6.
- **INCONCLUSIVE (needs more data / X):** no H passes, but some H passes G1, has a
  positive holdout mean and fails only G2 and/or G3 (power), or only G6.
- **NO-GO:** otherwise.

The grid, the reaction path, RTH-only and sub-splits can explain a verdict, never upgrade
it. A GO would justify only a new, separate pre-registration of a forward paper/shadow
variant with live EDGAR 13D detection.

## 7. Not allowed after this commit

- Changing filters, keyword lists, activist tiers, thresholds, entry/exit, costs, split,
  dedupe, gates; adding hypotheses or combinations; picking a "best" config as primary.

Bugs may be fixed (parsing, timestamps, data). Every fix is listed in the report with its
effect on N and on the primary numbers.
