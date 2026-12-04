# run_inference.py
"""
Main entry point for daily inference and trading.

This script:
1. Downloads latest models from Google Drive (if configured)
2. Scrapes recent insider trading data
3. Generates features for new events
4. Runs ensemble model predictions
5. Sizes positions based on predictions and risk limits
6. Executes trades via Alpaca API (if enabled)
7. Logs results to Google Drive

Usage:
    python legacy/run_inference.py                    # Full pipeline
    python legacy/run_inference.py --dry-run          # No actual trades
    python legacy/run_inference.py --no-trade         # Generate signals only
    python legacy/run_inference.py --download-models  # Just download models
"""

import argparse
import datetime
import sys
from pathlib import Path

import pandas as pd

# Repo root on sys.path so `src` resolves when run as `python legacy/<script>.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.alpaca.google_drive import GoogleDriveClient
from src.alpaca.inference import EnsemblePredictor
from src.alpaca.ledger_sync import download_ledger, upload_ledger
from src.alpaca.live_features import LiveFeatureGenerator
from src.alpaca.position_ledger import PositionLedger
from src.alpaca.position_sizer import PositionSizer
from src.alpaca.trading_client import AlpacaTradingClient


def strategy_to_str(strategy: tuple) -> str:
    """(timepoint, tp, sl) -> folder/key string, e.g. '1w_tp0p05_sl-0p05'.

    Mirrors the convention in config / inference / training_pipeline /
    prepare_deploy (kept in sync deliberately).
    """
    timepoint, tp, sl = strategy
    return (
        f"{timepoint}"
        f"_tp{str(tp).replace('.', 'p')}"
        f"_sl{str(sl).replace('.', 'p')}"
    )


# Business-day horizon per timepoint code (used to time-box bracket exits).
_HORIZON_DAYS = {"1w": 5, "2w": 10, "1m": 21}


def derive_strategy_from_model(model_id: str) -> tuple:
    """
    Derive strategy tuple from model ID.

    model_1w_tp5_sl5 -> ("1w", 0.05, -0.05)
    model_2w_tp5_sl5 -> ("2w", 0.05, -0.05)
    model_1m_tp5_sl5 -> ("1m", 0.05, -0.05)
    """
    # Map model names to strategies
    mappings = {
        "model_1w_tp5_sl5": ("1w", 0.05, -0.05),
        "model_2w_tp5_sl5": ("2w", 0.05, -0.05),
        "model_1m_tp5_sl5": ("1m", 0.05, -0.05),
        "model_1w_tp10_sl5": ("1w", 0.10, -0.05),
        "model_1w_tp10_sl10": ("1w", 0.10, -0.10),
    }

    if model_id in mappings:
        return mappings[model_id]

    # Default fallback
    return config.DEFAULT_STRATEGY


def apply_validated_strategy_filter(
    signals_df: pd.DataFrame,
    trading_client: AlpacaTradingClient,
) -> pd.DataFrame:
    """Restrict live signals to the VALIDATED strategy universe.

    The validated config (regime-robust ~0.78 net Sharpe at realistic next-day-
    open entry) trades only:

      1. LIQUID names: live Price >= config.LIQUID_PRICE_MIN AND live ADV
         (60-day median dollar volume from AlpacaTradingClient.get_adv) >=
         config.LIQUID_ADV_MIN. Missing ADV -> dropped (unknown liquidity is
         treated as untradeable).
      2. CEO/CFO insider buys only (CEO==1 OR CFO==1) -- the quality filter that
         lifted the realistic edge.

    Gated by config.LIVE_LIQUID_CEOCFO_FILTER (default True) so the legacy
    buy-everything path is still reachable for A-B testing. When the flag is off,
    the input frame is returned unchanged.

    Args:
        signals_df: Buy signals (must carry Ticker and Price; CEO/CFO columns are
            used when present).
        trading_client: AlpacaTradingClient providing get_adv() for live ADV.

    Returns:
        Filtered signals frame with an added ``adv`` column for the survivors.
    """
    if not getattr(config, "LIVE_LIQUID_CEOCFO_FILTER", True):
        print("[INFO] LIVE_LIQUID_CEOCFO_FILTER disabled -> legacy buy-everything path")
        return signals_df

    if signals_df.empty:
        return signals_df

    print("\n=== Validated-Strategy Filter (liquid + CEO/CFO) ===")
    df = signals_df.copy()
    n0 = len(df)

    # --- CEO/CFO gate -------------------------------------------------------
    if "CEO" in df.columns or "CFO" in df.columns:
        ceo = df["CEO"].fillna(0) if "CEO" in df.columns else 0
        cfo = df["CFO"].fillna(0) if "CFO" in df.columns else 0
        ceocfo_mask = (ceo == 1) | (cfo == 1)
        n_before = len(df)
        df = df[ceocfo_mask].copy()
        print(f"  CEO/CFO gate: kept {len(df)}/{n_before} (CEO==1 or CFO==1)")
    else:
        print(
            "  [WARN] CEO/CFO columns absent from signals -> CEO/CFO gate SKIPPED. "
            "Surface CEO/CFO from live_features (follow-up)."
        )

    if df.empty:
        print("  [INFO] No CEO/CFO buys remain")
        return df

    # --- Liquid gate: price -------------------------------------------------
    price_min = config.LIQUID_PRICE_MIN
    if "Price" in df.columns:
        n_before = len(df)
        df = df[df["Price"].fillna(0) >= price_min].copy()
        print(f"  Price gate (>= ${price_min:g}): kept {len(df)}/{n_before}")
    else:
        print("  [WARN] No Price column -> price gate SKIPPED")

    if df.empty:
        print("  [INFO] No names above the price floor")
        return df

    # --- Liquid gate: live ADV ---------------------------------------------
    adv_min = config.LIQUID_ADV_MIN
    tickers = df["Ticker"].tolist()
    adv_map = trading_client.get_adv(tickers)
    df["adv"] = df["Ticker"].map(adv_map)
    n_before = len(df)
    # NaN ADV (unknown liquidity) fails the comparison -> dropped.
    df = df[df["adv"] >= adv_min].copy()
    print(
        f"  ADV gate (>= ${adv_min:,.0f}): kept {len(df)}/{n_before} "
        f"(got live ADV for {len(adv_map)}/{len(tickers)})"
    )

    print(f"  Validated universe: {len(df)}/{n0} signals retained")
    return df


def download_models_from_drive(gdrive_client: GoogleDriveClient) -> bool:
    """Download models from Google Drive."""
    if not gdrive_client.is_connected():
        print("[WARN] Google Drive not connected, using local models")
        return False

    print("\n=== Downloading Models from Google Drive ===")
    strategy_str = f"{config.DEFAULT_STRATEGY[0]}_tp{str(config.DEFAULT_STRATEGY[1]).replace('.', 'p')}_sl{str(config.DEFAULT_STRATEGY[2]).replace('.', 'p')}"

    count = gdrive_client.download_models(strategy=strategy_str)
    return count > 0


def generate_signals(
    predictor: EnsemblePredictor,
    feature_generator: LiveFeatureGenerator,
    min_date: datetime.datetime = None,
) -> pd.DataFrame:
    """Generate trading signals from live data."""
    print("\n=== Generating Trading Signals ===")

    # Generate live features
    print("Step 1: Scraping and generating features...")
    features_df = feature_generator.generate_live_features(min_date=min_date)

    if features_df.empty:
        print("[INFO] No new events found")
        return pd.DataFrame()

    print(f"  Found {len(features_df)} potential events")

    # Filter to tradable stocks
    features_df = feature_generator.filter_to_tradable(features_df)

    if features_df.empty:
        print("[INFO] No tradable events after filtering")
        return pd.DataFrame()

    # Load models if not already loaded
    if not predictor.is_loaded:
        print("Step 2: Loading ensemble models...")
        predictor.load_models()

    # Preprocess features
    print("Step 3: Preprocessing features...")
    scaler, _, imputation_values, _ = predictor.load_preprocessing_artifacts()
    preprocessed_df = predictor.preprocess_features(
        features_df, scaler, imputation_values
    )

    # Merge back identifiers
    preprocessed_df["Ticker"] = features_df["Ticker"].values
    preprocessed_df["Filing Date"] = features_df["Filing Date"].values
    if "Price" in features_df.columns:
        preprocessed_df["Price"] = features_df["Price"].values

    # Generate predictions
    print("Step 4: Running ensemble predictions...")
    signals_df = predictor.get_buy_signals(
        preprocessed_df, min_confidence=config.ENSEMBLE_VOTE_THRESHOLD
    )

    print(f"  Generated {len(signals_df)} buy signals")

    # Carry identifier/quality columns (Price, CEO, CFO) from the scraped feature
    # table back onto the signals so the validated-strategy filter (liquid +
    # CEO/CFO) and sizing can see them. get_buy_signals drops everything but
    # Ticker/Filing Date.
    if not signals_df.empty:
        carry_cols = [c for c in ("Price", "CEO", "CFO") if c in features_df.columns]
        if carry_cols:
            merge_src = features_df[["Ticker", "Filing Date", *carry_cols]].copy()
            signals_df = signals_df.merge(
                merge_src, on=["Ticker", "Filing Date"], how="left"
            )

    return signals_df


def size_and_execute_trades(
    signals_df: pd.DataFrame,
    trading_client: AlpacaTradingClient,
    position_sizer: PositionSizer,
    dry_run: bool = False,
    strategy: tuple = None,
    ledger: PositionLedger = None,
) -> pd.DataFrame:
    """Size positions and submit BRACKET orders, writing a ledger row each.

    Each new entry is submitted as an OrderClass.BRACKET (limit entry + TP/SL
    legs) so the position has its own exits the moment it fills; the
    position-manager (run_reconcile.py) handles the time-based horizon exit and
    the portfolio kill-switch. A deterministic client_order_id keyed on
    (strategy_str, ticker, entry_date) makes re-runs idempotent — re-submitting
    the same day's signal UPSERTs the ledger row and Alpaca rejects a duplicate
    client_order_id, which is why this replaces the old skip-already-held check.
    """
    print("\n=== Position Sizing and Trade Execution ===")

    if signals_df.empty:
        print("[INFO] No signals to trade")
        return pd.DataFrame()

    # Get account info
    account = trading_client.get_account()
    if not account:
        print("[ERROR] Could not get account info")
        return pd.DataFrame()

    portfolio_value = account["portfolio_value"]
    print(f"  Portfolio value: ${portfolio_value:,.2f}")
    print(f"  Buying power: ${account['buying_power']:,.2f}")

    # Get current positions
    current_positions = trading_client.get_positions()
    current_exposure = sum(pos["market_value"] for pos in current_positions.values())
    print(f"  Current positions: {len(current_positions)}")
    print(f"  Current exposure: ${current_exposure:,.2f}")

    # Get live spreads from Alpaca for cost-adjusted sizing
    print("\nStep 1: Fetching live bid-ask spreads...")
    tickers = signals_df["Ticker"].tolist()
    spreads_dict = trading_client.get_spreads(tickers)
    spreads = pd.Series(spreads_dict)

    avg_spread_bps = spreads.mean() * 10000
    print(f"  Average spread: {avg_spread_bps:.1f} bps")

    # Also get latest prices if not in signals
    if "Price" not in signals_df.columns or signals_df["Price"].isna().any():
        prices_dict = trading_client.get_latest_prices(tickers)
        if prices_dict:
            signals_df["Price"] = signals_df["Ticker"].map(prices_dict)

    # Fetch ATR for volatility-targeted sizing. Missing symbols are simply
    # omitted; the sizer falls back to a pct stop tied to the strategy SL.
    if config.SIZING_METHOD == "vol_target":
        print("\nStep 1b: Fetching ATR (daily) for volatility-targeted sizing...")
        atr_map = trading_client.get_atr(tickers)
        signals_df["atr"] = signals_df["Ticker"].map(atr_map)
        print(f"  Got ATR for {len(atr_map)}/{len(tickers)} symbols")
        # Tie the pct-stop fallback to the strategy's bracket stop-loss.
        strat = strategy or config.DEFAULT_STRATEGY
        signals_df["strategy_sl"] = strat[2]

    # Size positions with spread haircut
    print("\nStep 2: Calculating position sizes (with spread haircut)...")
    sized_df = position_sizer.size_positions(
        signals_df,
        portfolio_value,
        {k: v["market_value"] for k, v in current_positions.items()},
        spreads=spreads,
    )

    if sized_df.empty:
        print("[INFO] No positions after sizing")
        return pd.DataFrame()

    # Small-sleeve scale: dial the whole book down for the live paper sleeve
    # without touching the per-name risk math. Default 1.0 == no change.
    sleeve_scale = getattr(config, "SLEEVE_SCALE", 1.0)
    if sleeve_scale != 1.0:
        sized_df["dollar_size"] = sized_df["dollar_size"] * sleeve_scale
        if "price" in sized_df.columns:
            safe_prices = sized_df["price"].replace(0, pd.NA)
            sized_df["shares"] = (
                (sized_df["dollar_size"] / safe_prices).fillna(0).astype(int)
            )
        # Re-drop anything that fell below the dollar minimum after scaling.
        sized_df = sized_df[
            sized_df["dollar_size"] >= position_sizer.min_position_dollars
        ].copy()
        print(f"  Applied SLEEVE_SCALE={sleeve_scale:g} -> {len(sized_df)} positions")

    if sized_df.empty:
        print("[INFO] No positions after sleeve scaling")
        return pd.DataFrame()

    print(f"  Sized {len(sized_df)} positions")
    print(f"  Total new investment: ${sized_df['dollar_size'].sum():,.2f}")

    # Print signal summary
    print("\n  Signals to trade:")
    for _, row in sized_df.head(10).iterrows():
        print(
            f"    {row['Ticker']}: {row['shares']} shares @ ${row.get('price', 0):.2f} = ${row['dollar_size']:.2f}"
        )

    if len(sized_df) > 10:
        print(f"    ... and {len(sized_df) - 10} more")

    # Execute trades
    if dry_run:
        print("\n[DRY RUN] Skipping trade execution")
        sized_df["order_status"] = "dry_run"
        return sized_df

    if not trading_client.is_connected():
        print("\n[WARN] Trading client not connected, skipping execution")
        sized_df["order_status"] = "not_connected"
        return sized_df

    print("\nStep 3: Submitting BRACKET orders (entry + TP/SL legs)...")
    strat = strategy or config.DEFAULT_STRATEGY
    timepoint, tp_pct, sl_pct = strat
    strategy_str = strategy_to_str(strat)
    horizon_days = _HORIZON_DAYS.get(timepoint, 5)
    entry_date = datetime.date.today()

    # Limit entry slightly below mid (0.1%) so it rests like the legacy buy path.
    limit_buffer = 0.001

    order_ids = {}
    order_statuses = {}
    submitted = 0

    for _, row in sized_df.iterrows():
        ticker = row["Ticker"]
        qty = int(row.get("shares", 0))
        ref_price = float(row.get("price", row.get("Price", 0)) or 0)

        if qty <= 0 or ref_price <= 0:
            order_statuses[ticker] = "skipped_no_price"
            continue

        entry_limit = ref_price * (1 - limit_buffer)
        # Bracket legs are anchored on the strategy TP/SL relative to the entry.
        # sl_pct is negative (e.g. -0.05); tp_pct positive (e.g. 0.05).
        tp_price = entry_limit * (1 + tp_pct)
        sl_price = entry_limit * (1 + sl_pct)

        client_order_id = PositionLedger.make_client_order_id(
            strategy_str, ticker, entry_date
        )

        result = trading_client.place_bracket_order(
            symbol=ticker,
            qty=qty,
            entry_limit_price=entry_limit,
            tp_price=tp_price,
            sl_price=sl_price,
            side="buy",
            client_order_id=client_order_id,
        )

        if not result:
            order_statuses[ticker] = "skipped_invalid_bracket"
            continue

        submitted += 1
        order_ids[ticker] = result["entry_order_id"]
        order_statuses[ticker] = "submitted"

        # One ledger row per submitted bracket (UPSERT on client_order_id).
        if ledger is not None:
            ledger.add_entry(
                ticker=ticker,
                strategy_str=strategy_str,
                horizon_days=horizon_days,
                entry_date=entry_date,
                entry_price=round(entry_limit, 2),
                qty=qty,
                tp_price=round(tp_price, 2),
                sl_price=round(sl_price, 2),
                entry_order_id=result["entry_order_id"],
                tp_leg_id=result["tp_leg_id"],
                sl_leg_id=result["sl_leg_id"],
            )

        print(
            f"  [BRACKET] {ticker}: {qty} @ ${entry_limit:.2f} "
            f"TP ${tp_price:.2f} / SL ${sl_price:.2f}"
        )

    sized_df["order_id"] = sized_df["Ticker"].map(order_ids)
    sized_df["order_status"] = sized_df["Ticker"].map(
        lambda t: order_statuses.get(t, "not_submitted")
    )

    print(f"\n  Submitted {submitted} bracket orders")

    return sized_df


def log_results(
    gdrive_client: GoogleDriveClient,
    trades_df: pd.DataFrame,
    account_info: dict,
    current_positions: dict = None,
    model_id: str = "default",
):
    """Log trade results to Google Sheets."""
    print(f"\n=== Logging Results (Model: {model_id}) ===")

    if not gdrive_client.is_connected():
        # Save locally instead
        local_log_path = (
            config.TRADE_LOG_PATH
            / f"trades_{model_id}_{datetime.date.today().isoformat()}.parquet"
        )
        local_log_path.parent.mkdir(parents=True, exist_ok=True)

        if not trades_df.empty:
            trades_df.to_parquet(local_log_path, index=False)
            print(f"  Saved trades locally to {local_log_path}")

        return

    # Log trades to Google Sheets with model ID
    if not trades_df.empty:
        gdrive_client.log_trades(trades_df, model_id=model_id)

    # Log performance to Google Sheets with model ID
    if account_info:
        metrics = {
            "portfolio_value": account_info.get("portfolio_value", 0),
            "equity": account_info.get("equity", 0),
            "cash": account_info.get("cash", 0),
            "num_trades": len(trades_df),
            "total_invested": (
                trades_df["dollar_size"].sum() if not trades_df.empty else 0
            ),
            "num_positions": len(current_positions) if current_positions else 0,
        }
        gdrive_client.log_performance(metrics, model_id=model_id)


def main():
    """Main entry point for inference pipeline."""
    parser = argparse.ArgumentParser(description="Run daily inference and trading")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate signals and size positions but don't execute trades",
    )
    parser.add_argument(
        "--no-trade",
        action="store_true",
        help="Only generate signals, don't size or trade",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Only download models from Google Drive",
    )
    parser.add_argument(
        "--days-back",
        type=int,
        default=7,
        help="Number of days to look back for insider events",
    )
    parser.add_argument(
        "--output", type=str, help="Output file for signals (JSON or Parquet)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="1w_tp0p05_sl-0p05",
        help="Model/strategy ID for logging (e.g., model_1w_tp5_sl5)",
    )

    args = parser.parse_args()

    # Derive model ID from strategy if not explicitly set
    model_id = args.model

    print("=" * 60)
    print("CleanInsider Daily Inference Pipeline")
    print(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: {'Paper' if config.PAPER_MODE else 'Live'} Trading")
    print(f"Model: {model_id}")
    print("=" * 60)

    # Initialize clients
    gdrive_client = GoogleDriveClient()
    trading_client = AlpacaTradingClient()

    # Download models only mode
    if args.download_models:
        success = download_models_from_drive(gdrive_client)
        sys.exit(0 if success else 1)

    # Download models if Google Drive is connected
    if gdrive_client.is_connected():
        download_models_from_drive(gdrive_client)

    # Derive strategy from model_id
    strategy = derive_strategy_from_model(model_id)
    print(f"Using strategy: {strategy}")

    # Initialize predictor and feature generator
    predictor = EnsemblePredictor(strategy=strategy)
    feature_generator = LiveFeatureGenerator()
    position_sizer = PositionSizer()

    # Load models
    try:
        num_models = predictor.load_models()
        if num_models == 0:
            print("[ERROR] No models loaded. Exiting.")
            sys.exit(1)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    # Generate signals
    min_date = datetime.datetime.now() - datetime.timedelta(days=args.days_back)
    signals_df = generate_signals(predictor, feature_generator, min_date)

    # Restrict to the VALIDATED strategy universe (liquid + CEO/CFO) so the live
    # book matches the backtest that produced the realistic net edge. Reversible
    # via config.LIVE_LIQUID_CEOCFO_FILTER. Entry timing: next-day-open -- CI runs
    # this post market open, sizing/execution happen the same session.
    if not signals_df.empty:
        signals_df = apply_validated_strategy_filter(signals_df, trading_client)

    # Save signals if requested
    if args.output and not signals_df.empty:
        output_path = Path(args.output)
        if output_path.suffix == ".json":
            signals_df.to_json(output_path, orient="records", indent=2)
        else:
            signals_df.to_parquet(output_path, index=False)
        print(f"\n  Saved signals to {output_path}")

    # Exit if no-trade mode
    if args.no_trade:
        print("\n[NO-TRADE MODE] Skipping position sizing and execution")
        if not signals_df.empty:
            print("\nTop signals:")
            print(signals_df.head(10).to_string())
        sys.exit(0)

    # Load the persistent position ledger (Drive-backed, local fallback) so each
    # submitted bracket gets a row for the exit-side reconcile (run_reconcile.py).
    ledger = download_ledger(gdrive_client)

    # Size and execute trades
    trades_df = size_and_execute_trades(
        signals_df,
        trading_client,
        position_sizer,
        dry_run=args.dry_run,
        strategy=strategy,
        ledger=ledger,
    )

    # Persist the ledger after live submission (skip on dry-run: no rows added).
    if not args.dry_run:
        upload_ledger(gdrive_client, ledger)

    # Log results to Google Sheets
    account = trading_client.get_account() or {}
    positions = trading_client.get_positions()
    log_results(gdrive_client, trades_df, account, positions, model_id=model_id)

    print("\n" + "=" * 60)
    print("Pipeline Complete")
    print("=" * 60)

    # Summary
    if not trades_df.empty:
        print("\nSummary:")
        print(f"  Signals generated: {len(signals_df)}")
        print(f"  Trades sized: {len(trades_df)}")
        submitted = trades_df[
            trades_df["order_status"].notna() & (trades_df["order_status"] != "dry_run")
        ]
        print(f"  Orders submitted: {len(submitted)}")


if __name__ == "__main__":
    main()
