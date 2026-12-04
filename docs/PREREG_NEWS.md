# Pre-registration: news as a filter on the insider signal, and a headline drift

Written and committed 2026-12-04 **before any return of any rule below was computed**.
The git commit that adds this file is the proof of order. Implementation:
`scripts/research/news/run_news_test.py`. Report: `results/news/report.md`.

## 0. What was inspected beforehand (outcome-free only)

- Source survey and timestamp anatomy: `results/news/sources.md`.
- **Unsigned** timestamp spot-checks against SIP minute bars (absolute moves around
  the stamp, no sentiment, no insider-event returns): `results/news/alpaca_spot_*.csv`,
  `sec8k_spotcheck_*.csv`, `benzinga_spot_*.csv`. Result: Benzinga stamps are real
  publication minutes (absolute-move peak 1–3 min before the stamp, none after);
  Alpaca/fiscal.ai stamps are 30-min batches hours late; 8-K acceptance follows the
  wire release (fine for 24–72 h windows, not a minute clock).
- Counts only: share of liquid CEO/CFO events with prior news
  (`sec8k_prior_news_counts.csv`, `benzinga_sizing_prior_news.csv`) and the size of
  the headline-drift universe per lexicon class (`benzinga_sizing_drift_v1.csv`).
- Lexicon v0 -> v1 changes were driven by per-pattern hit counts and example titles
  only (`src/research/news/lexicon.py` docstring).
- Already burned by earlier studies (not by this one): the pooled return of liquid
  CEO/CFO events (`results/latency_study.md`, about +30 bps net excess at d5, t ~ 1).
  The split by prior news has never been computed.

Context: about 1,650 configurations were tried before this study
(`results/latency_dsr.json` and `docs/PREREG_HYPOTHESES.md`). This study adds K = 7.

## 1. Data sources (fixed)

| id | source | span used | timestamp | role |
|---|---|---|---|---|
| S1 | SEC EDGAR 8-K (original forms only, not 8-K/A, not 6-K), issuer matched through the Form 4 accession (`src/research/news/sec_8k.py`) | 2016-01-04 .. 2026-11-24 | acceptance, to the second, UTC verified on 105k accessions | H1a, H1b |
| S2 | Benzinga headlines (Kaggle "Massive Stock News Analysis DB", HF mirror; `src/research/news/benzinga.py`) | 2016-01-01 .. 2020-06-10 | publication minute, ET | H1c, H2 |

Rejected for testing: Alpaca News (fiscal.ai feed starts 2026-04-29 and is batched
every 30 minutes, hours after the news), FNSPID (date-only after 2015), GDELT (no
tickers, crawl time). Alpaca/fiscal.ai prior-72h is reported descriptively for the
2026-05-01..2026-11-24 events only, outside the family.

## 2. H1 — prior company news as a filter on the insider signal

**Events and trades.** Exactly the latency study's liquid CEO/CFO rule
(`events.r_liquid_ceocfo`, issuer dedupe and data guards as there) and its trades in
`data/research/trades_long.parquet`: entry `d5_fall` (VWAP of 1-min bars in
[t+5, t+10) min after acceptance with a $100k window, else the next RTH open), exit
`h5` (close of the 5th trading day), costs x1 (RTH 7 bps / extended 25 bps one-way,
the trade's own `c_in`/`c_out`). Outcome = net excess = gross - c_in - c_out - SPY
return over the same window (the latency study's definition). Event set, minute
coverage filter (`minute_coverage.parquet`), issuer dedupe (`rule_events`) and the
factor-jump guard are taken from `scripts/research/run_latency_study.py`
`stage_analyze`; as a sanity check the implementation first reproduces the already
published pooled number for this rule/entry/exit (burned, not a test).

**News flag D** (strictly before the Form 4 acceptance; same-minute stamps excluded):
- H1a: >= 1 original 8-K of the issuer accepted in (acceptance - 72 h, acceptance).
- H1b: the same with 24 h.
- H1c: >= 1 non-roundup Benzinga headline on the ticker in (acceptance - 72 h,
  acceptance). Only events with acceptance >= the ticker's first Benzinga headline +
  72 h and <= 2020-06-10 are used (others are "not covered" and dropped).

**Statistic.** Difference in mean net excess, D=1 minus D=0. OLS of net excess on
[1, D] with standard errors clustered by non-overlapping blocks of 5 entry trading
days; t from that; plus a 95% block-bootstrap CI (10,000 resamples of the same
blocks, seed 20261204). Two-sided (a news-driven dip could help or hurt).

**Split.** H1a/H1b: discovery = acceptance 2016-01-04 .. 2020-12-31; holdout =
2021-01-01 .. 2026-11-24 (exits complete by 2026-12-02). H1c: discovery =
2016-01-04 .. 2018-12-31; holdout = 2019-01-01 .. 2020-06-10. Nothing is fitted on
discovery; it is a consistency check.

## 3. H2 — standalone headline drift (Benzinga, lexicon v1)

**Universe** (`scripts/research/news/size_benzinga.py`, frozen; 30,242 headlines):
single-ticker, non-roundup headlines published 09:30–15:30 ET on a trading day;
ticker present in the daily bar store; first headline of the ticker that day; no
headline on the ticker in the prior 60 min; ticker liquid (raw close >= $10 and 20-day
median $-vol >= $5M, both strictly before that day); not a move recap
(`lexicon.is_move_recap`). Score = `lexicon.headline_score` (v1). One trade per
ticker-day.

**Trade.** t = published minute. Entry = VWAP of 1-min SIP bars in [t+5, t+10) min,
converted to total-return units with that day's adjustment factor; skip if the window
has no bar or < $100k traded (as the latency study). Costs RTH 7 bps one-way at entry
and exit. Short trades: same costs, zero borrow fee (stated optimism).
Outcome = side x (stock total return - SPY total return over the same window) - costs.

| id | side / class | exit |
|---|---|---|
| H2a (primary) | long score > 0 | close of entry day + 5 trading days |
| H2b | short score < 0 | close of entry day + 5 trading days |
| H2c | long score > 0 | same-day close |
| H2d | short score < 0 | same-day close |

**Statistic.** Mean net outcome per trade; t clustered by non-overlapping blocks of 5
entry trading days; 95% block-bootstrap CI as in H1. One-sided in the predicted
direction for the p-value; the report also shows two-sided.

**Split.** Discovery = 2016-01-01 .. 2018-12-31; holdout = 2019-01-01 .. 2020-06-10.

## 4. Family-wise control and decision

- Family = {H1a, H1b, H1c, H2a, H2b, H2c, H2d} (K = 7), Holm–Bonferroni at
  alpha = 0.05 on the **holdout** p-values.
- A hypothesis **passes** only if all hold:
  1. Holm-adjusted holdout p < 0.05;
  2. same sign in discovery;
  3. economic size: H1 |difference| >= 50 bps; H2 mean net >= +25 bps per trade;
  4. H2 only: mean net still > 0 at costs x2.
- **GO** if any hypothesis passes: it may become a shadow/paper variant or a feature
  of the insider rule, but only through a new pre-registration with fresh
  out-of-sample data (no live change from this study).
- **INCONCLUSIVE** if none passes but a primary (H1a or H2a) has the predicted or
  a consistent sign in both periods with holdout |t| >= 1.5; state what data would
  settle it.
- **NO-GO** otherwise.

## 5. Reported regardless (not gates)

N per cell, gross and net means, medians, hit rates, per-year means, costs x2,
session split for H1 (pre / rth / ah), H1 by Item 2.02 vs other 8-K, H2 by headline
type (analyst action vs other), the share of H2 trades skipped for liquidity, and
the Alpaca/fiscal.ai descriptive split. Deflated Sharpe is not used (event-level test,
no portfolio is proposed).

## 6. Known limitations, declared in advance

- Benzinga rows are capped at ~3,335 per ticker in the source, so heavily covered
  names enter late or never (AAPL from 2020-03, MSFT absent). H2 is therefore tilted
  to mid caps; H1c uses coverage start to avoid false "no news".
- H2's universe uses only tickers in the daily bar store, i.e. issuers with at least
  one insider purchase 2016–2026. That is a selection on a (mild) future attribute.
- The H2 holdout contains the 2020 crash (2020-02..04).
- The unsigned spot-checks used minute bars that overlap some H2 entry windows; they
  carry no sign information.
- Benzinga headlines are copyrighted: research use only; no text is committed.
