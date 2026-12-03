import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # Add this at the top of config.py

# Force UTF-8 stdout/stderr so the pipeline's emoji log markers (✅/❌/🚀) don't
# crash with UnicodeEncodeError on Windows' default cp1252 console. config is the
# universal import for every pipeline process, so this applies everywhere.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # already UTF-8, or non-reconfigurable
        pass

# --- Base Directories ---
# Resolves the project's root directory dynamically
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# --- Output Data Paths ---
FEATURES_OUTPUT_PATH = DATA_DIR / "scrapers" / "features"
FEATURES_INFO_OUTPUT_PATH = FEATURES_OUTPUT_PATH / "info"
EDGAR_DOWNLOAD_PATH = DATA_DIR / "sec_database" / "parquet"
STOOQ_DATABASE_PATH = DATA_DIR / "stooq_database"

RAW_FEATURES_PATH = FEATURES_OUTPUT_PATH / "raw_features.parquet"
PREPROCESSED_FEATURES_PATH = FEATURES_OUTPUT_PATH / "preprocessed_features.parquet"
TARGETS_OUTPUT_PATH = DATA_DIR / "scrapers" / "targets"

MASTER_EVENT_LIST_PATH = DATA_DIR / "scrapers" / "targets" / "master_event_list.parquet"
MODELS_PATH = DATA_DIR / "models"

# --- Scraping Parameters ---
# User agent for making polite requests. SEC EDGAR requires a descriptive
# User-Agent with a contact email: set SEC_USER_AGENT in .env (the default is a
# placeholder -- no personal address in this public repo).
REQUESTS_HEADER = {
    "User-Agent": os.environ.get(
        "SEC_USER_AGENT", "CleanInsiderResearch research@example.com"
    )
}

# List of all output directories to be created by the pipeline
DIRECTORIES_TO_CREATE = [FEATURES_OUTPUT_PATH, FEATURES_INFO_OUTPUT_PATH]

# --- Alpaca Trading Configuration ---
# API keys are loaded from environment variables for security
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")

# Paper trading mode: True for paper, False for live
PAPER_MODE = os.environ.get("PAPER_MODE", "true").lower() == "true"

# Alpaca API endpoints
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_URL = "https://api.alpaca.markets"

# --- Google Drive Configuration ---
# Service account credentials JSON (base64 encoded in env for GitHub Actions)
GOOGLE_DRIVE_CREDENTIALS = os.environ.get("GOOGLE_DRIVE_CREDENTIALS", "")

# Folder IDs on Google Drive
GDRIVE_MODELS_FOLDER_ID = os.environ.get("GDRIVE_MODELS_FOLDER_ID", "")

# Google Sheets ID for logging (spreadsheet ID, not folder)
GDRIVE_LOG_SHEET_ID = os.environ.get(
    "GDRIVE_LOG_SHEET_ID", os.environ.get("GDRIVE_LOGS_FOLDER_ID", "")
)

# Drive file ID of the persistent position ledger parquet (Stage 5a). Empty on
# first run; run_inference creates the file and the id is then stored in the env
# so subsequent runs overwrite it in place via GoogleDriveClient.upload_or_update.
GDRIVE_LEDGER_FILE_ID = os.environ.get("GDRIVE_LEDGER_FILE_ID", "")

# --- Inference Configuration ---
# Best performing strategy configuration
DEFAULT_STRATEGY = ("1w", 0.05, -0.05)
DEFAULT_THRESHOLD_PCT = 2

# Ensemble configuration: all 5 folds x 5 seeds = 25 models
ENSEMBLE_FOLDS = [1, 2, 3, 4, 5]
ENSEMBLE_SEEDS = [42, 123, 2024, 456, 567]

# --- Strategy grid (single source of truth) ---
# (timepoint, take_profit, stop_loss). Used by both target generation
# (scrape_data.py) and training (train_walk_forward.py) so they never drift.
# This is the union of strategies previously trained and deployed.
STRATEGY_GRID = [
    ("1w", 0.05, -0.05),
    ("1w", 0.05, -0.10),
    ("1w", 0.10, -0.05),
    ("1w", 0.10, -0.10),
    ("1w", 0.15, -0.05),
    ("1w", 0.15, -0.10),
    ("2w", 0.05, -0.05),
    ("2w", 0.05, -0.10),
    ("2w", 0.10, -0.10),
    ("1m", 0.05, -0.05),
    ("1m", 0.05, -0.10),
    ("1m", 0.10, -0.10),
]

# Number of walk-forward validation folds (a held-out test set is added on top).
NUM_VALIDATION_FOLDS = 5
# Binary classification thresholds (percent alpha) to label/train against.
BINARY_THRESHOLDS_PCT = [2]
# Number of top features selected per fold during training.
TOP_N_FEATURES = 100

# Research-only: max training rows fed to TabPFN per (strategy, fold, seed).
# TabPFN is an in-context transformer whose memory/latency scale with the
# training context; it is also designed for modest table sizes. Seed-subsample
# training rows above this cap (val/test are never subsampled). LightGBM is
# unaffected. Tune down (e.g. 5000) if the GTX 1080 Ti (11 GB) OOMs.
TABPFN_MAX_ROWS = 1000000

# Feature-ablation hook: comma-separated column-name prefixes to EXCLUDE from
# the feature matrix (in addition to Ticker/Filing Date/alpha_*).
# DEFAULT DROPS FUNDAMENTALS (FIN_/FE_): the yfinance fundamentals path leaks
# the future (same snapshot copied to every filing date for a ticker — proven
# 2026-05-27), and an ablation showed they add ~no edge (Sharpe 2.52->2.39).
# Dropping them here removes the leak at training time without a re-scrape.
# Override with the env var to re-enable once a point-in-time SEC source exists.
DROP_FEATURE_PREFIXES = tuple(
    p.strip()
    for p in os.getenv("DROP_FEATURE_PREFIXES", "FIN_,FE_").split(",")
    if p.strip()
)

# Net-of-cost target: train classifier/regressor on (gross alpha - round-trip
# Corwin-Schultz spread) and label net >= 0, dropping events with no spread.
# Aligns the objective with CAPTURABLE return so the model learns (via the
# spread feature) to avoid high-spread illiquid names instead of chasing gross
# alpha into untradeable micro-caps. Set to "false" to train on gross alpha.
NET_OF_COST_TARGET = os.getenv("NET_OF_COST_TARGET", "true").lower() == "true"

# --- Liquid-universe pivot (replaces Corwin-Schultz liquidity/cost) ---
# The insider-buy strategy lost money because the model traded illiquid micro-caps
# whose real spreads dwarfed the gross alpha. Corwin-Schultz proved to be a
# volatility-contaminated, UNRELIABLE liquidity proxy. Instead, define "liquid" by
# real dollar volume (ADV) + price and charge a realistic FLAT round-trip cost.
# At price>=$10 and ADV>=$5M the insider alpha is net-POSITIVE
# (16,181 events, gross ~+0.7-0.9%, net@20bps ~+0.5%, 55% net>0).
LIQUID_PRICE_MIN = 10.0  # $ minimum entry price (no sub-$10 names)
LIQUID_ADV_MIN = 5_000_000.0  # $ minimum 60-day median dollar volume (ADV)
# Realistic round-trip cost (20 bps) for genuinely liquid large/mid-caps. Flat,
# NOT Corwin-Schultz: once the universe is restricted to ADV>=$5M / price>=$10
# names, a single conservative flat cost is a better estimate of capturable
# trading cost than a volatility-contaminated per-name CS spread.
LIQUID_ROUND_TRIP_COST = 0.002  # 20 bps round-trip

# When True (default), training and backtesting restrict to the liquid universe
# (price>=LIQUID_PRICE_MIN and ADV>=LIQUID_ADV_MIN) and use the flat
# LIQUID_ROUND_TRIP_COST instead of Corwin-Schultz. Set LIQUID_UNIVERSE_ONLY=false
# to fall back to the legacy CS-based liquidity/cost behavior.
LIQUID_UNIVERSE_ONLY = os.getenv("LIQUID_UNIVERSE_ONLY", "true").lower() == "true"

# Point-in-time ADV component table: per (Ticker, Filing Date) 60-day rolling
# median dollar volume, taken asof the filing date. Produced by
# src/scrapers/feature_scraper/generate_adv.py.
ADV_COMPONENT_PATH = FEATURES_OUTPUT_PATH / "components" / "adv.parquet"

# --- LIVE validated-strategy gate ---
# When True (default), LIVE inference (run_inference.py) trades ONLY the
# validated config: the liquid universe (live Price>=LIQUID_PRICE_MIN and live
# ADV>=LIQUID_ADV_MIN) restricted to CEO/CFO insider buys (CEO==1 OR CFO==1).
# Research showed buy-everything micro-cap is uncapturable; this filtered config
# is the regime-robust ~0.78 net Sharpe at realistic next-day-open entry.
# Set LIVE_LIQUID_CEOCFO_FILTER=false to fall back to the legacy buy-everything
# live path (reversible / for A-B testing).
LIVE_LIQUID_CEOCFO_FILTER = (
    os.getenv("LIVE_LIQUID_CEOCFO_FILTER", "true").lower() == "true"
)

# Sleeve scale for the small live paper sleeve. The vol_target sizer already caps
# per-name risk (RISK_PER_TRADE_PCT=1.25%) and aggregate net exposure
# (TARGET_NET_EXPOSURE=50%); SLEEVE_SCALE multiplies the final dollar sizes so the
# whole book can be dialed down (e.g. 0.25 for a 25%-of-target sleeve) without
# touching the per-name risk math. Default 1.0 == no change.
SLEEVE_SCALE = float(os.getenv("SLEEVE_SCALE", "1.0"))


def strategy_target_combinations():
    """STRATEGY_GRID as the {time, tp, sl} dicts expected by target generation."""
    return [{"time": t, "tp": tp, "sl": sl} for (t, tp, sl) in STRATEGY_GRID]


# Preprocessing artifacts path
PREPROCESSING_ARTIFACTS_PATH = FEATURES_OUTPUT_PATH / "preprocessing"
COMMON_FEATURES_PATH = PREPROCESSING_ARTIFACTS_PATH / "common_features.json"

# --- Position Sizing & Risk Management ---
# Maximum position size as fraction of portfolio
MAX_POSITION_SIZE = 0.05  # 5% max per position

# Maximum total exposure as fraction of portfolio
MAX_TOTAL_EXPOSURE = 3.0  # 300% for paper trading (allows margin)

# Minimum position size in dollars
MIN_POSITION_DOLLARS = 100

# Maximum spread cost threshold (positions with higher costs are skipped)
MAX_SPREAD_COST = 0.03  # 300 bps (3%) - higher threshold for small caps

# Ensemble voting threshold (fraction of models that must agree)
ENSEMBLE_VOTE_THRESHOLD = 0.5  # Majority vote

# --- Volatility-targeted sizing (Stage 4) ---
# Sizing method: "vol_target" (ATR risk-budget) or "minmax" (legacy conviction
# fraction of MAX_POSITION_SIZE). vol_target is the default going forward;
# "minmax" preserves the original calculate_dollar_sizes behavior for parity.
SIZING_METHOD = os.environ.get("SIZING_METHOD", "vol_target")

# Fraction of portfolio risked per trade (loss at the stop). 1.25% per name.
RISK_PER_TRADE_PCT = 0.0125

# Target aggregate net long exposure as a fraction of portfolio value. The
# vol_target batch step scales all allocations down so that
# current_exposure + sum(new) does not exceed this.
TARGET_NET_EXPOSURE = 0.50  # 50% net long

# ATR (Average True Range) lookback in daily bars, and the stop multiple used to
# turn ATR into a per-share stop distance. stop_distance = ATR_STOP_MULT * ATR.
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5

# Max tolerated portfolio drawdown before de-risking (reserved for Stage 5 use).
MAX_PORTFOLIO_DD = 0.15

# Upper bound on the fractional-Kelly multiplier (reserved for Stage 5, when the
# realized-trade ledger exists). Kelly cap is a no-op pass-through until then.
KELLY_FRACTION_CAP = 0.5

# --- Logging Configuration ---
LOG_DIR = ROOT_DIR / "logs"
TRADE_LOG_PATH = LOG_DIR / "trades"
PERFORMANCE_LOG_PATH = LOG_DIR / "performance"

# --- Data Scraping Settings for Live Inference ---
LIVE_SCRAPE_WEEKS = 2  # Number of weeks to scrape for live inference

# OHLCV source preference. With a complete local Stooq DB present, prefer it
# (fast, offline, no rate limits) for the bulk historical scrape; fall back to
# yfinance for tickers missing locally. Live CI runs without the Stooq DB simply
# fall through to yfinance. Override with PREFER_LOCAL_OHLCV=false.
PREFER_LOCAL_OHLCV = os.environ.get("PREFER_LOCAL_OHLCV", "true").lower() == "true"

# Bulk-scrape speed switch. When true, OHLCV loading uses local Stooq ONLY (no
# yfinance fallback) — tickers missing from Stooq (mostly delisted) drop instantly
# instead of each incurring a ~15s yfinance timeout + rate-limit, which dominates a
# full scrape. Set OHLCV_LOCAL_ONLY=true for bulk scraping; leave false for live
# inference so the small recent-ticker set can still fall back to yfinance.
OHLCV_LOCAL_ONLY = os.environ.get("OHLCV_LOCAL_ONLY", "false").lower() == "true"
