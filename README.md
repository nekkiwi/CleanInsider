# CleanInsider

[![CI](https://github.com/nekkiwi/CleanInsider/actions/workflows/ci.yaml/badge.svg)](https://github.com/nekkiwi/CleanInsider/actions/workflows/ci.yaml)

Event-driven paper-trading system that buys CEO/CFO open-market purchases (SEC Form 4)
minutes after EDGAR acceptance. A frozen, pre-registered forward test is running now.

## Overview

When a CEO or CFO buys their own company's stock on the open market, the stock tends to go
up afterwards. The open question is **who earns that move**. OpenInsider's "filing date" is
the EDGAR acceptance time, accurate to the second. A daily pipeline that rounds it down to a
date and trades the next morning has already missed most of the edge.

The backtest shows this on one event set: liquid CEO/CFO purchases from all sessions that
could be filled at once, exited at ±5% or after 5 days. Entered one minute after
acceptance, they earn +60 bps per trade in net excess over SPY. Entered at the next open,
the same events earn +7.5 bps (Sharpe 0.39). The edge sits between the filing and the next
open.

CleanInsider is therefore a daemon, not a model. It watches the EDGAR Form 4 feed, applies a
simple frozen rule and trades on Alpaca within minutes of acceptance. Each trade exits
through an OCO bracket or on a 5-day time exit. It runs paper-only, and the rule, parameters
and stop rule are pinned by tests for the length of the forward test.

## How it works

```mermaid
flowchart LR
    A[EDGAR Form 4<br/>atom feed, 15 s poll] --> B[Form 4 XML parser<br/>code-P purchases]
    B --> C{Pre-registered rule<br/>role, size, universe,<br/>session, cooldown}
    C -- signal --> D[Alpaca execution<br/>marketable limit, ask + 10 bps]
    D --> E[OCO +5% / -5%<br/>or 5th-day time exit]
    C -- skip, with reason --> F[(SQLite store)]
    D --> F
    E --> F
    F --> G[Control plane<br/>kill switch, flatten, lease]
    F --> H[Alerts and daily report<br/>forward-test tracker]
```

- **Ingestion** (`src/live/edgar_feed.py`, `form4.py`): polls the EDGAR atom feed (Form 4
  usually shows up 30–50 s after acceptance), parses the XML and dedupes by accession.
- **Signal** (`src/live/signal.py`): applies the frozen rule. The CEO/CFO regex lives in
  `src/common/insider_roles.py` and is shared with the research code.
- **Execution** (`execution.py`, `position_manager.py`, `broker.py`): sends a marketable
  limit order, cancels it if still unfilled at acceptance + 10 min, places an OCO from the
  actual fill price, and runs calendar-aware time exits. Client order ids are deterministic
  and order rows are written before submission, so every task is idempotent.
- **State and control** (`store.py`, `control.py`, `state_sync.py`): SQLite (WAL) state,
  plus a separate control plane for the kill switch, flatten requests and the single-instance
  lease.
- **Hosting**: an always-on host (Docker, VPS or Windows) or GitHub Actions. In Actions mode,
  three weekday sessions cover 06:00–20:00 ET. State persists as an encrypted snapshot on an
  orphan branch. A session that ends cleanly dispatches its successor (self-chaining), so a
  late cron does not leave a gap, and `workflow_dispatch` can start a session by hand or from
  an external scheduler.

## The rule (frozen 2026-12-03)

Full specification: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md). It is implemented
in [config/live.yaml](config/live.yaml) and pinned by `tests/live/test_prereg.py`.

| Component | Parameter |
|---|---|
| Filing | Original (non-amended) Form 4 with at least one open-market purchase (code `P`), total value ≥ $10,000 |
| Filer | Reporting owner's officer title matches CEO or CFO |
| Universe | Last raw daily close ≥ $10 and 20-day median close × volume ≥ $5M, both computed before the acceptance date |
| Session | EDGAR acceptance 09:30–15:49 ET (12:49 on early closes). Pre-market and after-hours filings are ignored |
| Cooldown | 5 trading days per issuer. Any qualifying filing starts it, whether or not it was traded |
| Entry | On detection: marketable limit at ask + 10 bps (cap 50 bps), cancelled at acceptance + 10 min |
| Exit | OCO from the fill: take-profit +5%, stop-loss −5%. Otherwise sell near the close on the 5th trading day |
| Sizing | 10% of equity per name, gross ≤ 100%, no leverage, at most 10 positions |
| Not used | Cluster requirement, 10b5-1 exclusion, any model |

## Evidence

All figures are in-sample, 2016-01-04 to 2026-05-22, unless marked otherwise. Returns are
net excess over SPY across the same holding window, after costs: 7 bps per side in regular
hours and 25 bps in extended hours.

"Frozen rule" is the deployed rule: RTH filings, entry 5 minutes after acceptance, no volume
gate. "Fillable set" is the broader all-session candidate set from the overview, entered
1 minute after acceptance and limited to filings that could be filled at once.

| Test | Result | Source |
|---|---|---|
| Data | 183,035 row-level purchase filings (2009–2026). Acceptance times match EDGAR to the second (8/8 spot-check) | [latency_study.md](results/latency_study.md) |
| Original pre-registered rule (liquid + CEO/CFO + cluster ≥ 2) | **Failed**: Sharpe 0.51, deflated-Sharpe probability 0.09, hold-out −24 bps (n = 110) | [latency_verdict.md](results/latency_verdict.md) |
| Frozen rule | n = 895, +64 bps per trade (SD 373, median +119), t 4.8, hit rate 59%, portfolio Sharpe 1.23, CAGR ≈ 6%, MaxDD ≈ −11%, about 7.2 trades per month | [skeptic_report.md](results/skeptic_report.md) |
| Frozen rule, sub-periods 2016–20 / 2021–23 / 2024–26 | Sharpe 1.21 / 1.01 / 1.64 | same |
| Frozen rule, entry 2 / 5 / 10 min after acceptance | Sharpe 1.38 / 1.23 / 1.05 | same |
| Frozen rule, hold-out (2026-05-23 to 2026-12-02) | n = 35, +177 bps, Sharpe 2.59. Descriptive only: small sample in a falling market | same |
| Fillable set vs the same events entered at the next open | +60 bps (t 5.2, n = 1,333) vs +7.5 bps (Sharpe 0.39) | same |
| Fillable set, placebo (same tickers, 200 random dates) | Mean Sharpe −0.24, 95th percentile 0.22. No draw matches the real result | same |
| Selection | Picked post hoc from 1,470 configs; deflated-Sharpe probability 0.93–0.98; the neighbouring configs form a plateau, not a single sharp peak | same |
| ML challenger (LR, LightGBM, TabPFN-3.5) | No config met the pre-registered bar. Best: TabPFN as a filter, out-of-sample Sharpe 1.196 vs the rule's 1.192, and its shuffled-label placebo scored higher (median 1.29) | [tabpfn_challenger.md](results/ml/tabpfn_challenger.md) |
| TP × SL grid (147 configs) | +4/−2 has the highest Sharpe (1.89, vs 1.51 for ±4 and 1.23 for ±5), but selection-adjusted tests do not reject (SPA_c p = 0.15). The gain comes from lower variance, not a higher mean | [tpsl_grid.md](results/tpsl_grid.md) |

**What did not work:**

The following figures are for the fillable set unless noted:

- Pre-market filings lost money (−41 bps, n = 54).
- After-hours filings carry an edge, but most of it shows up before the next open. Only
  about 23% of the original rule's after-hours events trade enough volume to fill ($100k
  in the first 5 minutes), and Alpaca cannot attach brackets in extended hours.
- CFO-only trades were weak (IS Sharpe 0.93; hold-out −0.34, n = 29).
- A cluster requirement added nothing (latency study).
- At 3× costs, the Sharpe of the RTH-fill subset drops to 0.96.

## Forward test

The forward test is what turns the post-hoc selection into evidence. It started on
2026-12-03, the day the pre-registration was frozen, on an Alpaca paper account. It has a
pre-registered stop rule:

- **Implementation check:** after 30 trades, halt if the median entry shortfall against the
  5-minute VWAP after acceptance + 5 min exceeds 15 bps, or if fewer than 70% of signals fill.
- **Sequential edge test** on mean net excess per closed trade, checked at N = 40 / 80 / 120
  / 160 / 200: stop if the mean is below −41 / −18 / −9 / −3 / +1 bps. The rule passes at
  N = 200 if t ≥ 1.645.
- N = 200 takes about 28 months. The early checks mostly catch implementation failures.

**Shadow variants.** Two bracket variants are evaluated as shadows of variant A. They place
no orders. Each closed A trade is replayed from A's actual fill on historical SIP 1-minute
bars, using a conservative fill model:

- **B**: take-profit +4%, stop-loss −4% ([docs/PREREGISTRATION_B.md](docs/PREREGISTRATION_B.md)).
- **C**: take-profit +4%, stop-loss −3% ([docs/PREREGISTRATION_C.md](docs/PREREGISTRATION_C.md)).

Each shadow variant has its own sequential stop rule. The paired tests B − A and C − A form
one family (Bonferroni α = 0.025 each, O'Brien–Fleming looks at N = 100 / 200). A
calibration run at A's own ±5% flags the shadow results as unreliable if its fill bias
exceeds 15 bps. The backtests expect no separation on mean return.

**Reading progress.** The daily alert reports N, the mean, SD and t of net excess, the fill
rate, the entry shortfall, and one line for the shadow variants. On a decrypted state
snapshot, the operator runs:

```bash
python run_live.py prereg-report [--trades]          # forward-test stats and stop status
python run_live.py shadow-report [--variants B,C]    # shadow variants and paired tests
```

## Repository layout

| Path | Contents |
|---|---|
| `run_live.py` | CLI entry point for the live daemon |
| `src/live/` | Daemon: EDGAR feed, Form 4 parser, signal rule, Alpaca execution and exits, SQLite store, control plane, state sync and encryption, alerts, pre-registration tracker, shadow evaluator |
| `src/research/` | Research: OpenInsider row scraper, point-in-time events, Alpaca SIP bar store, backtester v2, live/research parity replay, ML challenger (`ml/`) |
| `src/common/` | Logic shared by research and live (CEO/CFO role regexes) |
| `scripts/research/` | Research pipeline: bar store, events, latency study, TP/SL grid, ML challenger, expectation scripts |
| `scripts/` | Operational tools: `healthcheck.py`, `control_watchdog.py`, `live_smoke.py` (read-only paper smoke test) |
| `config/` | `live.yaml` (variant A, frozen), `live_b.yaml` (dormant live variant B) |
| `docs/` | Pre-registrations (A, B, C), rebuild plan and audit |
| `results/` | Research reports and summary tables |
| `deploy/README_LIVE.md` | Operator guide |
| `dashboard/`, `src/live/dashboard.py` | Private Cloudflare dashboard (Pages app + snapshot feed); setup in `deploy/README_DASHBOARD.md` |
| `requirements/` | `live.txt` (pinned daemon runtime), `live-dev.txt` (test and lint tooling), `legacy.txt` (research and legacy v1), `research.txt` (TabPFN / torch, GPU only) |
| `tests/live/`, `tests/research/` | Daemon and research tests (offline, with fakes and fixtures) |
| `legacy/` | Legacy v1 entry points and scripts. Its library code is in `src/alpaca/`, `src/scrapers/`, `src/preprocess*`, `src/training*`, `src/scrape_*.py` and `src/config.py`, its models in `deploy/model_*`, and its tests are the top-level `tests/test_*.py`. See [legacy/README.md](legacy/README.md) and [Research history](#research-history) |

## Quick start

Requires Python 3.11+ (CI runs 3.11, the Docker image 3.12). Run everything from the repo
root.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements/live.txt -r requirements/live-dev.txt   # daemon + test tooling
pip install -r requirements/legacy.txt                   # research and legacy code (needed for the full test suite)
```

Secrets come from the environment or a git-ignored `.env`. They never go in YAML.

```dotenv
ALPACA_API_KEY=<paper key id>
ALPACA_SECRET_KEY=<paper secret>
SEC_USER_AGENT=<AppName> <contact e-mail>    # required by SEC
# NTFY_TOPIC=<long random topic>             # optional alerts
```

```bash
pytest tests -q -m "not slow and not integration"   # CI suite (offline, no credentials)
ruff check . && black --check .

python scripts/live_smoke.py --symbol AAPL          # read-only check of keys, data and EDGAR
python run_live.py run --config config/live.yaml    # daemon (paper)
python run_live.py status                           # positions, kill switch, heartbeat
python run_live.py prereg-report                    # forward-test statistics
python run_live.py replay --from 2026-11-01 --to 2026-12-01   # dry replay, no orders
python run_live.py reset-kill-switch --by <handle>
python run_live.py flatten --yes-i-really-mean-it   # emergency exit via control plane
```

The research pipeline (`scripts/research/`) needs the git-ignored `data/` directory, which
it builds from OpenInsider and the Alpaca API. `python -m src.research.live_parity`
replays research events through the live signal code.

## Deployment

See [deploy/README_LIVE.md](deploy/README_LIVE.md). It covers:

- Docker on a VPS (recommended), with a host-cron watchdog.
- Local Windows with Task Scheduler.
- GitHub Actions mode, paper only. Workflows: `live_daemon.yaml`, which runs three cron
  sessions a day with self-chaining and accepts `workflow_dispatch` for manual or external
  starts, and `live_watchdog.yaml`, which raises a coverage-gap alert if no daemon holds
  the lease.

Private dashboard: the daemon pushes a read-only status snapshot to Cloudflare Workers KV.
A Cloudflare Pages app behind Cloudflare Access displays it, and its API also checks the
Access token itself. Setup: [deploy/README_DASHBOARD.md](deploy/README_DASHBOARD.md).

## Safety

- **Paper by default.** Live trading needs both `paper: false` in the config and
  `LIVE_TRADING_CONFIRMED=yes` in the environment. GitHub Actions mode always forces paper.
- **Kill switch.** It persists across restarts and trips on the daily-loss limit (3%), the
  maximum drawdown (15%), a pre-registered stop or an operator `flatten`. Resetting it is an
  explicit, attributed action.
- **Circuit breakers** on SEC and Alpaca errors, a spread guard on IEX quotes, and caps on
  orders per day, positions and gross exposure.
- **Public-repo hardening.**
  - The state snapshot is sealed with AES-256-GCM, and the daemon refuses to start without
    the key.
  - The control branch carries only reason codes.
  - Actions job logs are coarse static templates.
  - Full logs are uploaded only as encrypted artifacts.
  - Alerts redact dollar amounts and quantities.

## Limitations and risks

- **Small sample, post-hoc selection.** The configuration was chosen after the fact. The
  clean hold-out has 35 trades, and the forward test needs about 28 months to reach N = 200.
- **Quotes.** The Alpaca free plan provides real-time IEX quotes only. SIP data is available
  only once it is at least 15 minutes old. Entries price off IEX, so fills can differ from
  the SIP-based backtest.
- **Execution assumptions.**
  - The backtest assumes 7 bps per side and stops filled at exactly −5%. 25 bps of stop
    slippage would cost about 6 bps per trade.
  - The edge decays with latency.
  - GitHub Actions has 1–2 minute handoff gaps and shared IPs for SEC requests.
- **Capacity.** The rule holds about one position on average and trades about 7 times a
  month. It suits a small sleeve, not a portfolio.
- **Regime risk.** The edge is estimated on 2016–2026. Data coverage drops in 2024–26 for
  reasons not yet verified, and the CFO subset is weak.
- **Licensing.** TabPFN weights used in research carry a non-commercial licence. They are
  not part of the live system.

## Research history

The first version (v1, still in the repository but no longer used for live trading) was a
daily ML pipeline:

- OpenInsider, SEC fundamentals, technical and macro features.
- Walk-forward LightGBM ensembles trained on take-profit, stop-loss and horizon labels.
- A scheduled job that traded on Alpaca the day after the filing.

An audit in December 2026 ([docs/REBUILD_PLAN.md](docs/REBUILD_PLAN.md)) found three
problems:

- v1 rounded the acceptance timestamp down to a date and so traded after the overnight gap
  that holds most of the edge.
- The model added nothing over a simple rule.
- The backtest was optimistic: same-bar ties were credited to the take-profit, stops filled
  at the stop level even through gaps, and there was no purge.

v2 replaced it with the event-driven daemon and an honest backtester. The v1 code is kept
for reference only. Its tests still run in CI.

## Disclaimer

This is research software, provided for educational purposes. It is not investment advice
and makes no claim of future performance. It trades a paper account by default. Using it
with real money is entirely at your own risk. No license is granted; all rights reserved.
