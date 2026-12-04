# Legacy v1 pipeline

This directory holds the entry points of **v1**, the first version of CleanInsider: a daily
machine-learning pipeline. v1 has been **superseded for live trading** by the v2
event-driven daemon (`run_live.py`, `src/live/`). It stays in the repository for reference
and reproducibility, and its tests still run in CI.

## What v1 did

1. **Scrape and build features** (`scrape_data.py`): OpenInsider purchases, SEC
   fundamentals, technical indicators and macro series, plus walk-forward preprocessing
   and take-profit / stop-loss / horizon targets.
2. **Train** (`train_walk_forward.py`): walk-forward LightGBM classifier and regressor
   ensembles. `evaluate_strategies.py`, `run_backtest.py` and `run_robustness.py` select,
   backtest and stress-test the strategies.
3. **Trade** (`run_inference.py`, `run_reconcile.py`): a scheduled daily job that scored
   new filings, sized positions and traded on Alpaca, with a Google Drive position ledger.
   `scripts/` holds the deploy and data helpers.

The December 2026 audit ([docs/REBUILD_PLAN.md](../docs/REBUILD_PLAN.md)) explains why v1
was replaced. In short, it rounded the EDGAR acceptance time down to a date and traded the
next day, which is after most of the edge has gone. Its model also added nothing over a
simple rule.

## Layout

| Path | Role |
|---|---|
| `legacy/*.py` | v1 entry points (this directory) |
| `legacy/scripts/` | `prepare_deploy.py`, `upload_models_to_drive.py`, `check_data_freshness.py` |
| `src/alpaca/`, `src/scrapers/`, `src/preprocess*`, `src/training*`, `src/scrape_*.py`, `src/config.py` | v1 library code |
| `deploy/model_*` | v1 model artifacts |
| `docs/DATA_REFRESH.md` | v1 data-refresh runbook |
| `tests/test_*.py` (top level) | v1 tests |
| `requirements/legacy.txt` | v1 dependencies (also covers `src/research`) |

## Running

Run every command from the **repo root**. Each script puts the repo root on `sys.path`, so
`src` resolves.

```bash
pip install -r requirements/legacy.txt
python legacy/scrape_data.py --help
python legacy/train_walk_forward.py --help
python legacy/run_inference.py --no-trade        # live scrape + predict, no orders
python legacy/scripts/check_data_freshness.py
```

The pipeline expects the git-ignored `data/` directory. The trading scripts need Alpaca
and Google Drive credentials from `.env`.
