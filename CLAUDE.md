# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

CleanInsider trades **insider open-market purchases (SEC Form 4) intraday, right after
EDGAR acceptance**. v2 (built on `rebuild/event-driven`, now `main`) replaced the v1 ML pipeline after an
audit (`docs/REBUILD_PLAN.md`): the edge sits between the filing and the next open, so v2
is an event-driven daemon with a simple pre-registered rule, no model.

Current state: a **frozen forward paper test** (`docs/PREREGISTRATION.md`, 2026-12-03):
liquid ($10 raw close, $5M median $-vol), CEO/CFO filer, ≥ $10k purchase, EDGAR acceptance
09:30–15:49 ET, enter on detection (limit ask + 10 bps, cancel at acceptance + 10 min),
OCO ±5 % from the fill, time exit on the 5th trading day, 10 % per name. Evidence:
`results/latency_study.md`, `results/skeptic_report.md`. **Do not change the rule,
parameters or stop rule while the test runs** — `tests/live/test_prereg.py` pins
`config/live.yaml`; any change means a new pre-registration.

## Layout

| Path | What |
|---|---|
| `src/live/` | v2 live daemon (`run_live.py`): EDGAR atom poller → Form 4 XML parser → signal rule → Alpaca execution/OCO/time exits, SQLite store, control plane (kill switch / flatten / lease), notifications, pre-registered tracker (`prereg.py`) |
| `src/research/` | v2 research: OpenInsider row scraper, point-in-time events (`events.py`), Alpaca SIP bar store (`bars.py`, `market.py`), honest backtester (`backtest_v2.py`), live/research parity replay (`live_parity.py`), ML challenger (`ml/`) |
| `src/live/latency.py`, `coverage.py`, `fill_audit.py` | data-quality monitoring, never read by the trading path: detection lag per filing, missed-filing audit vs the SEC daily index (outside RTH), paper fills vs historical SIP; daily summary, dashboard card 10, `run_live.py monitoring-report` / `monitoring-run` (`deploy/README_LIVE.md`) |
| `src/live/shadow.py` | shadow variants B/C replayed on A's realised fills (conservative minute-bar OCO model + calibration vs A); `run_live.py shadow-report`, one guarded line in A's daily summary (`docs/PREREGISTRATION_B.md`, `_C.md`) |
| `src/common/` | logic shared by research and live (`insider_roles.py`: the CEO/CFO regexes) — never fork it |
| `scripts/research/` | research pipeline scripts (`build_bar_store.py`, `build_events.py`, `run_latency_study.py`, `tpsl_grid.py`, `ml/`, expectation scripts, source-parity fixture fetch) |
| `scripts/` | ops tools: `healthcheck.py`, `control_watchdog.py`, `live_smoke.py` (read-only paper smoke test) |
| `config/` | `live.yaml` (variant A, frozen; schema + defaults in `src/live/config.py`; unknown keys rejected), `live_b.yaml` (dormant live variant B) |
| `deploy/README_LIVE.md` | operator guide: VPS/Docker, Windows, GitHub Actions mode, control plane, monitoring |
| `dashboard/`, `src/live/dashboard.py` | private web dashboard: daemon pushes a read-only snapshot (no bar fetches, no secrets, background thread) to Cloudflare Workers KV; Pages app behind Cloudflare Access + own JWT check; deploy `dashboard_deploy.yaml`; setup `deploy/README_DASHBOARD.md` |
| `docs/` | `REBUILD_PLAN.md` (why v2, phases), `PREREGISTRATION.md` (frozen spec), `PREREGISTRATION_B.md` / `_C.md` (shadow variants) |
| `results/` | v2 evidence: `latency_study.md`, `latency_verdict.md`, `skeptic_report.md`, `ml/tabpfn_challenger.md`, `tpsl_grid.md` (+ CSV tables) |
| `requirements/` | `live.txt` (pinned daemon runtime: Docker + live workflows), `live-dev.txt` (pinned test/lint tooling), `legacy.txt` (v1 + research; CI installs all three), `research.txt` (torch/TabPFN, GPU only). `tests/test_repo_layout.py` checks every path the workflows / Dockerfile reference |
| legacy v1 | entry points in `legacy/` (`scrape_data.py`, `train_walk_forward.py`, `run_inference.py`, `run_backtest.py`, `run_reconcile.py`, `run_robustness.py`, `evaluate_strategies.py`) and `legacy/scripts/` (`prepare_deploy.py`, `upload_models_to_drive.py`, `check_data_freshness.py`); library code `src/alpaca/`, `src/scrapers/`, `src/preprocess*`, `src/training*`, `src/scrape_*.py`, `src/config.py`; `docs/DATA_REFRESH.md`, `deploy/model_*`, top-level `tests/test_*.py` — kept for reference (tests still run in CI), **not** the live system. Never put v1 entry points back in the root |

## Commands (Windows, PowerShell, repo root; `.venv` is Python 3.13)

```powershell
.venv\Scripts\python.exe -m pytest tests -q -m "not slow and not integration"   # CI suite
.venv\Scripts\python.exe -m pytest tests/live/test_replay_parity.py -m slow     # needs data/
ruff check <files>; black <files>          # line length 88 (pyproject.toml)
pip install -r requirements/legacy.txt -r requirements/live.txt -r requirements/live-dev.txt   # as CI

python run_live.py run --config config/live.yaml          # daemon (paper by default)
python run_live.py status | prereg-report | reset-kill-switch --by <name> | flatten --yes-i-really-mean-it
python -m src.research.live_parity [--basis vwap]          # live vs research event parity
python legacy/<script>.py --help                           # v1 entry points (sys.path shim to repo root)
```

Always run from the repo root so `src` resolves (tests add the root to `sys.path`).

## Conventions & cautions

- Paper by default; live needs `paper: false` AND env `LIVE_TRADING_CONFIRMED=yes`.
  GitHub Actions mode forces paper.
- Secrets come from env / `.env` (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `NTFY_TOPIC`,
  `SEC_USER_AGENT`, …). `.env` and `service_account.json` hold live credentials: never
  read, print or commit them.
- The GitHub repo is PUBLIC. `live-state` is AES-GCM encrypted with `STATE_ENCRYPTION_KEY` (`src/live/state_crypto.py`; git backend fails closed without it), `live-control` holds reason codes only, the Actions console is coarse (`src/live/logging_setup.py`; log messages must stay static %-templates), logs ship only sealed, and ntfy alerts redact amounts (`alerts.redact_amounts`). See deploy/README_LIVE.md "Public repo".
- SEC: descriptive User-Agent with contact e-mail, ≤ 10 req/s. Alpaca free plan: real-time
  is IEX only; SIP history only for data ≥ 15 min old (daily bars, monitoring).
- Research data and bar caches live under `data/` (git-ignored); `.gitignore` also ignores
  `*.json` / `*.csv` globally.
- Timestamps: tz-aware; EDGAR acceptance is America/New_York; the store keeps UTC ISO.
  Use the exchange calendar (`src/live/market_calendar.py`) for sessions and half days.
- Every daemon task is idempotent (deterministic client order ids, write-ahead order rows);
  keep it that way when adding broker calls.
