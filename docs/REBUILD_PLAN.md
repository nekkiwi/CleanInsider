# CleanInsider v2 — Event-Driven Rebuild Plan (2026-12)

## Why (audit findings, 2026-12-03)

1. **Timing is the edge, and v1 discards it.** OpenInsider's "Filing Date" is the SEC
   acceptance datetime (ET, verified to the second against EDGAR), but
   `scrape_openinsider.py` floors it to a date. v1 then trades the *next day*. The
   filing-day-close → next-open gap averages **+112 bps** on quality events and explains the
   whole drop from Sharpe ~4.7 (filing-close, partly look-ahead) to ~0.7 (next-open).
2. **The ML layer adds nothing.** Labels are measured from filing-day close; the model learns
   the uncapturable overnight gap. On pooled OOS, the simple rule (liquid + CEO/CFO +
   cluster>=2) alone equals rule+model.
3. **Backtest optimism.** Same-bar TP/SL ties credit TP; stops fill at the stop through gaps;
   price-only SPX vs dividend-adjusted stocks; no purge/embargo; the "pooled OOS" picked the
   filters (selection bias, ~30+ configs tried). Deflated Sharpe of the v1 claim ≈ 0.4–0.6.
4. **Live bot unsafe.** Reconcile/exits never scheduled; ledger not persisted; same ticker
   re-bought daily for up to 7 days; stale insider-price limits as GTC; three matrix legs race
   one account; failures exit 0 silently; cron likely auto-disabled since ~July.

## Data facts (verified)

- Purchase filing times: pre-market 7%, **regular hours 29%**, 16:00–20:00 60%, after 20:00 5%.
- EDGAR Form 4 atom feed sees filings ~30–50 s after acceptance; OpenInsider lags 1–4 min.
- Alpaca SIP minute bars (incl. 04:00–20:00) from 2016-01; delisted names served.
  Free plan: SIP history only older than 15 min (real-time = IEX feed).
- Extended hours: limit orders only, no brackets.

## Phases

### R — Decisive research (gate)
- R1 Re-scrape OpenInsider **row-level** with full timestamps + accession (2009→now).
- R2 Alpaca bar store (SIP minute + daily, cached on disk).
- R3 Honest backtester v2: conservative fills (SL wins ties, gaps fill at open), total-return
  SPY benchmark, beta-hedged and unhedged P&L, purge/embargo, fixed config (no re-selection).
- R4 **Latency curve**: net alpha + portfolio Sharpe vs entry delay (acceptance +1/5/15/30/60
  min, next open, next close), split by session (RTH / AH / pre-market), liquid universe,
  rule-only first, then retrained model with labels at the real entry price.
- R5 Fresh OOS: 2026-05→2026-12 events never seen by any decision.

**Gate:** deploy event-driven only if realistic-latency edge holds after costs + deflation
(target: net Sharpe ≥ 1.0 2016–2026, positive in most years, R5 not negative). Otherwise fall
back to the rule-only next-open sleeve (small) or shelve.

### P — Production v2 (needed under either outcome)
- P1 EDGAR real-time Form 4 ingester (atom poll 10–15 s, XML parse, dedupe by accession).
- P2 Signal engine: rule (+ optional model), features from Alpaca data only.
- P3 Execution: idempotent `client_order_id` = accession; RTH marketable limit + bracket;
  AH extended-hours limit, OCO attached at open; DAY TIF, cancel stale orders.
- P4 Position manager: exchange calendar time-exits, fill read-back, persisted kill switch,
  daily-loss limit, max positions, single global exposure cap.
- P5 State in SQLite on an always-on host; alerting; daily report; paper first.

### D — Deploy
Always-on host (polling needs a daemon, not a daily cron), paper trading ≥ 4–8 weeks,
live-vs-backtest slippage tracking, then decide on real capital.
