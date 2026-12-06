# Pre-registration: selected 8-K events as intraday, latency-sensitive signals

Written and committed 2026-12-04 **before any return, price path or bar-based statistic
of any 8-K event was computed**. The git commit that adds this file is the proof of
order. Only outcome-free facts were inspected beforehand: the repo's existing
infrastructure, cache schemas and the EDGAR data formats. Implementation:
`scripts/research/8k/`, reusable code in `src/research/`. Report: `results/8k/report.md`.

Context: about 1,650 configurations were tried on Form 4 signals before this study
(`results/latency_dsr.json`, `docs/PREREG_HYPOTHESES.md`). This study asks whether two
8-K event types, **board buyback authorisations** and **CEO/CFO departures**, give a
tradeable edge when entered minutes after EDGAR acceptance. It does not propose live
trading. A GO would at most justify a separate pre-registered forward paper test.

## 1. Order of work (enforced)

1. This file is committed.
2. Outcome-free data work: 8-K index with acceptance timestamps and item codes,
   issuer→ticker mapping, filing bodies, daily/minute bars (fetched, not analysed).
3. Classifiers are built **from filing text only**. No price, return or bar statistic
   may be looked at while building them. They are frozen in a commit titled
   `8k: freeze classifiers` before step 4.
4. Precision check: after the freeze, a random sample (seed 8) of positives per class
   is hand-checked by a reviewer who sees text only. Results go into the report.
5. Return analysis, run once over the fixed configuration list in §5. IS and HO are
   computed by the same script run; nothing is re-selected after seeing HO.
6. Red-team review, then the report.

Bugs may be fixed at any step. Every fix after step 5 is listed in the report with its
effect on the numbers.

## 2. Events

**Filings.** Form `8-K` only (8-K/A never triggers), EDGAR acceptance
2016-01-04 … 2026-11-24 (so every 5-day exit completes before the bar data end).
- **Signal time** = EDGAR acceptance datetime, to the second, America/New_York. Source:
  the EDGAR submissions data (`acceptanceDateTime`). Its time zone convention is
  verified against the filing header `ACCEPTANCE-DATETIME` on ≥ 20 filings before use;
  if the two disagree the header wins. A date-only timestamp is never used (the v1
  flooring bug, `docs/REBUILD_PLAN.md`).
- **Items** = EDGAR's item list for the filing.
- **Global exclusions** (any class): the filing also carries Item 1.03 (bankruptcy),
  2.01 (completed acquisition/disposition), 3.01 (delisting), or 5.01 (change in
  control); or the issuer has no point-in-time ticker (below).

**Issuer → ticker, point-in-time.** The ticker is the `ISSUERTRADINGSYMBOL` of the same
issuer CIK on the latest Form 3/4/5 filed on or before the 8-K date (within 2 years);
fallback the earliest one filed after it (within 1 year); last fallback the SEC's
current ticker map. Source: the SEC insider-transaction data sets (Form 3/4/5 filings,
any transaction code, as available). The fallback tier is recorded and its share
reported. Data guards: the event is dropped if the ticker has no Alpaca daily bars on
the prior session, or if the same ticker maps to ≥ 2 issuer CIKs within ±1 year of
the event (symbol re-use that cannot be resolved).

**Universes** (daily SIP bars strictly before the acceptance date, as v2):
- **liquid-strict (primary):** last raw close ≥ $10 and 20-session median
  close×volume ≥ $5M (≥ 15 valid sessions). Same as live variant A.
- **liquid (secondary, reported, cannot rescue a primary FAIL):** close ≥ $5 and
  median $-vol ≥ $1M.

**Sessions** by acceptance time (exchange calendar, half days included):
- **RTH (primary):** 09:30:00 – 15:49:59 ET (12:49:59 on early-close days), as v2.
- pre-market 04:00 – 09:29, after-hours 15:50 – 20:00, overnight otherwise.
  Non-RTH events are **descriptive only** (reaction paths, extended-hours fill rates).
  A strong non-RTH effect can only yield INCONCLUSIVE (needs an extended-hours study).

**Cooldown.** Per class and issuer, an event within 5 trading days after a counted
event of the same class is dropped (first event counts, filled or not).

## 3. Classifiers (rule-based, deterministic, text only)

Text = the primary 8-K document and every EX-99.x exhibit of the filing, HTML stripped.
Exact regexes live in code and are frozen at step 3. Unit tests in `tests/research/`.

### 3.1 Departures (D) — filing carries Item 5.02

Work on the Item 5.02 section of the primary document (from the "Item 5.02" heading to
the next item heading; whole document if no heading is found), plus EX-99 press releases.
- **Role:** the departing person is the CEO or CFO: "chief executive officer",
  "chief financial officer", "principal executive/financial officer", "CEO", "CFO"
  (the regexes of `src/common/insider_roles.py` plus the "principal …" phrases).
- **Departure:** a sentence links such a role (as the person's current role) to a
  departure term: resign, retire, step down, depart, leave, terminate, separate,
  cease to serve, will not continue, removed, passed away / death. Negations are
  excluded ("will continue to serve as Chief Executive Officer", "remains CEO"); so is
  dropping a *different* title (e.g. the CEO gives up "President" or "Chairman").
- Filings with only appointments (appoint, name, elect, promote, hire) of a CEO/CFO and
  no departure → class **appointment** (descriptive only, not traded).
- Departure of an *interim* CEO/CFO → class **interim exit** (descriptive only).
- **Abrupt vs planned** (precedence top-down, first match wins):
  1. **abrupt** if any of: termination / removal / "for cause" / "without cause";
     death or health; an *interim* or *acting* successor is named; "effective
     immediately" (or an effective date ≤ 7 calendar days after acceptance) with no
     non-interim successor named; "to pursue other opportunities" / "personal reasons"
     / "family reasons" with no successor named.
  2. **planned** if any of: retirement; a non-interim successor is named in the
     filing; a stated effective date > 30 calendar days after acceptance; the officer
     stays on in a transition/advisory role through a stated period; "succession plan".
  3. otherwise **unclear** (descriptive only).
- If the filing also carries Item 2.02, or the text has ≥ 3 earnings markers (§3.3),
  the event goes to **D-with-earnings** (descriptive only, not traded).

### 3.2 Buyback authorisations (B) — any 8-K item (in practice 8.01, 7.01, 2.02)

- **Positive** if one sentence (or a heading plus its first sentence) states that the
  board/directors **authorized/approved/declared** a **share repurchase/buyback**
  program or an increase of one, with a size ($ amount, share count, or % of shares).
- **Excluded:** reports of repurchases already executed with no new authorisation;
  mentions of "remaining under the existing authorization" only; tender offers (Dutch
  auction or fixed price); repurchases of notes, debentures, bonds, warrants or
  preferred stock; accelerated share repurchase (ASR) agreements executed under an
  existing authorisation without a new or increased one; odd-lot programs.
- **New vs increase:** "increase", "additional", "expand", "replenish", "add" next to
  the authorisation → increase; else new (descriptive split, not separate hypotheses).
- **Size %** = authorised $ ÷ market cap at the prior close; share-count sizes use
  shares × prior raw close; "% of outstanding shares" is used directly. Market cap =
  latest XBRL `dei:EntityCommonStockSharesOutstanding` (fallback
  `us-gaap:CommonStockSharesOutstanding`) fact **filed strictly before** the
  acceptance date × prior raw close. No PIT shares → size unknown.

### 3.3 Earnings confound

An event is **with earnings** if the filing carries Item 2.02, or its text has ≥ 3 of
these markers: "quarter ended", "three months ended", "fiscal year ended", "net
income", "net loss", "earnings per share", "diluted EPS", "per diluted share",
"revenue(s) of", "results of operations", "financial results". Otherwise
**standalone**. For B1/B2 and the traded D classes, standalone events are additionally
dropped if the same issuer filed an 8-K with Item 2.02 from 2 trading days before
acceptance through the scheduled time exit (day 5). This uses the actual later filing
as a proxy for a published earnings calendar, which is known in advance in practice;
it is disclosed, and B1-E1 is also reported without this rule (sensitivity, not a gate).

### 3.4 Precision gate (step 4)

Random positives (seed 8, all years, primary universe, any session), read by a
reviewer who sees text only:
- **D:** 60 events labelled CEO/CFO departure; plus 40 abrupt and 40 planned.
  Departure precision ≥ 85 % and abrupt/planned label precision ≥ 75 % each.
- **B:** 60 positives. Precision ≥ 85 % for "a new or increased authorisation is
  announced in this filing"; standalone/with-earnings label ≥ 90 %; size within ±10 %
  of the hand value where a size is stated (reported, not a gate).
- A class that fails its gate gets **INCONCLUSIVE (needs a better classifier)**; its
  return results are still reported as descriptive.
- Recall is estimated descriptively on 40 random Item 5.02 filings and 40 random
  8.01/7.01 filings that mention "repurchase".

## 4. Execution model (common to all configs)

- **Entry:** VWAP of 1-minute SIP bars starting in [ceil(t_acc + 5 min), +5 min) — the
  v2 `d5` window. This assumes detection (atom feed ~30–60 s, plus fetching and parsing
  the body and EX-99) within 5 minutes; d1/d2/d15/d30 are reported as latency
  sensitivity, not as configs.
- **Fill gate (decision-time clean, `pskip`):** ≥ $100k traded in the 5 minutes before
  the window start and > 0 volume in the window; otherwise no trade. **Fill rate** =
  share of eligible RTH events that pass; also reported with ≥ $100k inside the window.
- **Costs** one-way: RTH 7 bps (`backtest_v2.RTH_COST`); ×2 sensitivity. Shorts pay in
  addition 1 bp per calendar day held (borrow, ≈ 3.7 %/yr, conservative for this
  universe) and, if the entry-window price is ≤ 90 % of the prior close (SSR in force),
  10 bps extra entry cost. The share of SSR-affected short trades is reported. Locates
  are assumed available (liquid-strict universe); this is a stated caveat.
- **Exits** (prices as `backtest_v2`: raw entry converted to adjusted units, total
  returns, conservative daily-bar bracket fills: stop wins ties, gaps fill at the open;
  short brackets are the exact mirror):
  - **E1 (primary, v2 parity):** bracket TP +5 % / SL −5 % from the fill (short: TP
    −5 % / SL +5 %), else close of the 5th trading day after entry.
  - **E2:** bracket ±3 %, else close of day 5.
  - **E3:** close of the entry day.
  - **E4:** close of entry day + 1.
  - **E5:** close of entry day + 5 (no bracket).
- **Metric per trade:** net excess return = net stock return (sign-adjusted for shorts)
  − (sign-adjusted) SPY total return over the same entry-to-exit window, SPY entered at
  its own VWAP in the same minute window (as `run_latency_study.py`).

## 5. Hypotheses and configurations (exactly these: K = 7 × 5 = 35)

All on liquid-strict, RTH acceptances, standalone (§3.3) unless stated.

| id | events | side | prior expectation |
|---|---|---|---|
| B1 | buyback authorisation, any size | long | positive (announcement return) |
| B2 | buyback authorisation, size ≥ 5 % of market cap | long | larger than B1 |
| B3 | buyback authorisation **with earnings** (§3.3, no window exclusion) | long | confounded control |
| D1 | CEO/CFO departure, abrupt | short | negative |
| D2 | CEO/CFO departure, abrupt | long | reversal of an overreaction |
| D3 | CEO/CFO departure, planned | long | ≈ 0 |
| D4 | CEO/CFO departure, planned | short | ≈ 0 |

Each × exits E1–E5. B2 ⊂ B1 by construction; both are counted in K.

## 6. Time split and statistics

- **In-sample (IS):** acceptance 2016-01-04 … 2022-12-31.
  Sub-periods 2016-01-04 … 2018-12-31, 2019-01-01 … 2020-12-31, 2021-01-01 … 2022-12-31.
- **Hold-out (HO):** acceptance 2023-01-01 … 2026-11-24. Never seen by any 8-K study.
- **Event statistic:** mean net excess per trade; t-stat with standard errors
  clustered by entry calendar week (`backtest_v2.event_stats`); one-sided p (normal).
- **Bootstrap:** 95 % CI of the IS mean from 5,000 resamples of entry weeks (seed 8).
- **Portfolio** (secondary): `backtest_v2.simulate_portfolio`, 10 % slot, gross ≤ 100 %,
  one position per ticker; net Sharpe, hedged Sharpe, MaxDD, average positions.
- **Family-wise correction:** Holm–Bonferroni at α = 0.05 over all K = 35 IS one-sided
  p-values. Deflated Sharpe probability (N = 1,652 + 35, σ = 0.28) is reported for the
  portfolio of any surviving config but is not a gate.
- Also reported for every config: N (IS/HO), gross and net mean, median, hit rate, SD,
  fill rate, the share of trades hitting each bracket side.

**Descriptive (not gated):** abnormal reaction paths (stock − SPY, from the last trade
price before acceptance) at +1/5/10/30/60 min, the close, the next open, and days 1–5,
by class and session; the share of events accepted in RTH per class; the share of
filings whose EX-99 is posted in the same accession (body fetch needed at detection).

## 7. Verdict rules (per event type: Buybacks = B1–B3, Departures = D1–D4)

A **config passes** if all hold:
1. IS mean net excess > 0 and survives Holm (§6).
2. IS bootstrap 95 % CI excludes 0.
3. IS mean net > 0 in ≥ 2 of 3 IS sub-periods.
4. IS mean net > 0 at ×2 costs.
5. HO: same config, mean net > 0 with one-sided t ≥ 1.645 (N_HO ≥ 25).
6. Fill rate ≥ 70 % of eligible RTH events.
7. N_IS ≥ 50 trades.
8. The class passed its precision gate (§3.4). B3 can never yield GO on its own (it is
   the confound control); it is reported.

**Verdicts:**
- **GO:** at least one config of the type passes. GO means "write a forward paper
  pre-registration", nothing more. A short-side GO also states borrow/locate risk.
- **NO-GO:** no config passes, the class passed its precision gate, and the primary
  E1 configs have N_IS ≥ 100 (enough power to see a ≈ 50 bps effect).
- **INCONCLUSIVE (needs X):** otherwise — classifier gate failed, too few events, IS
  passes but HO has N < 25 or fails, or only a non-RTH effect is seen.

## 8. Not allowed after this commit

- Changing hypotheses, sides, exits, costs, universes, sessions, the time split, the
  entry window, the fill gate, the gates or the correction.
- Adding configs, picking the "best" exit, or changing classifier rules after any
  return has been computed (classifier code is frozen at step 3).
