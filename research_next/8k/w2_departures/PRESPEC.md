# Pre-specification (written 2026-12-04 before any returns were computed)

Primary hypothesis (one test, decided before looking at prices):

- Universe: 8-K Item 5.02 filings classified as a CEO or CFO departure of type
  `abrupt_resignation` or `termination`, liquid (raw close >= $10 on the last session
  before the acceptance date, 20-session median $-volume >= $5M), ticker dedupe 7 days.
- Entry: first tradable point after EDGAR acceptance that daily bars can represent:
  PRE filings -> same-day open; RTH filings -> next open (MOC same day as secondary);
  AH / non-trading-day filings -> next open.
- Exit: close of the 5th session counting the entry session as day 1.
- Metric: abnormal return = stock - SPY (split-adjusted price returns, no dividends).
- Expected sign: negative (short / avoid). Test: cluster-robust t (blocks of 5 entry
  sessions) on the in-sample period (accepted 2018-01-01 .. 2024-12-31); the hold-out
  (accepted >= 2025-01-01) is reported once, never tuned on.
- Costs: 10 bps per side + half-spread proxy by $-volume tier; 2x and 3x stress.
  Short-side net excludes borrow fees (qualitative note only).

Everything else (other types, roles, flags, sessions, windows, the non-liquid universe)
is exploratory and is counted in `configs_tried.csv`.
