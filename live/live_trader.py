"""
live/live_trader.py
===================
Main orchestrator for live NIFTY 50 paper trading (Yahoo Finance edition).

Data source: Yahoo Finance (^NSEI) — no credentials required.
Mode:        Paper trading only — no real orders placed.

Flow per minute:
  1. Wait until HH:MM:05 (5 sec after candle close)
  2. Fetch latest NIFTY candles from Yahoo Finance
  3. Update rolling buffer
  4. Build DQN observation
  5. Run inference -> position signal [-1, +1]
  6. Execute paper trade
  7. Log to CSV + console
  8. If time >= 15:15 -> square off and exit

Usage (from project root):
    python -X utf8 live/live_trader.py

Optional flags:
    --model-path output_data/fake_ppo_run_.../policy_net.pth
    --balance 10000
    --no-interpolation
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np

# Ensure project root is on path when running as a script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from live.config import (
    INITIAL_BALANCE, WINDOW_SIZE, BUFFER_SIZE,
    MODEL_PATH, PAPER_MODE, NIFTY_TICKER,
    MARKET_OPEN_H, MARKET_OPEN_M,
    MARKET_CLOSE_H, MARKET_CLOSE_M,
    SQUAREOFF_H, SQUAREOFF_M,
)
from live.data_feed import fetch_candles, LiveBuffer, wait_until_next_candle, test_connection
from live.observation_builder import ObservationBuilder
from live.inference_engine    import InferenceEngine
from live.position_manager    import PositionManager


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: str, session_date: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"live_session_{session_date}", "trader.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ---------------------------------------------------------------------------
# Market hours helpers
# ---------------------------------------------------------------------------

def is_market_open(now: datetime) -> bool:
    """Return True if now is within regular NSE trading hours."""
    open_mins  = MARKET_OPEN_H  * 60 + MARKET_OPEN_M   # 09:15 = 555
    close_mins = MARKET_CLOSE_H * 60 + MARKET_CLOSE_M  # 15:30 = 930
    now_mins   = now.hour * 60 + now.minute
    return open_mins <= now_mins < close_mins


def wait_for_market_open() -> None:
    """Block until market opens at 09:15."""
    while True:
        now = datetime.now()
        if is_market_open(now):
            return
        open_secs = (MARKET_OPEN_H * 3600 + MARKET_OPEN_M * 60) - \
                    (now.hour * 3600 + now.minute * 60 + now.second)
        if open_secs < 0:
            # Market already closed for today
            logging.getLogger(__name__).info(
                "Market is closed (current time %s). Run tomorrow at 09:00.",
                now.strftime("%H:%M:%S")
            )
            sys.exit(0)
        logging.getLogger(__name__).info(
            "Waiting for market open in %d min %d sec...",
            open_secs // 60, open_secs % 60
        )
        time.sleep(min(open_secs, 60))


# ---------------------------------------------------------------------------
# Main Trading Loop
# ---------------------------------------------------------------------------

def run_live_session(
    model_path:       str   = MODEL_PATH,
    initial_balance:  float = INITIAL_BALANCE,
    paper_mode:       bool  = PAPER_MODE,
    use_interpolation: bool = True,
) -> dict:
    """
    Run one full intraday paper-trading session.

    Returns:
        Session summary dict from PositionManager.summary()
    """
    session_date = datetime.now().strftime("%Y-%m-%d")
    log_dir      = "logs"
    setup_logging(log_dir, session_date)
    log = logging.getLogger(__name__)

    log.info("=" * 70)
    log.info("RL NIFTY PAPER TRADER (Yahoo Finance) -- Session %s", session_date)
    log.info("Ticker:  %s  |  Model: %s", NIFTY_TICKER, model_path)
    log.info("Balance: Rs %.2f | Paper: %s", initial_balance, paper_mode)
    log.info("=" * 70)

    # ----------------------------------------------------------------
    # 1. Verify Yahoo Finance connectivity
    # ----------------------------------------------------------------
    log.info("Testing Yahoo Finance connectivity (%s)...", NIFTY_TICKER)
    if not test_connection():
        log.error(
            "Cannot reach Yahoo Finance. Check your internet connection."
        )
        sys.exit(1)

    # ----------------------------------------------------------------
    # 2. Wait for market open
    # ----------------------------------------------------------------
    log.info("Checking market hours...")
    wait_for_market_open()

    # ----------------------------------------------------------------
    # 3. Initial buffer fill
    # ----------------------------------------------------------------
    log.info("Filling initial buffer with %d candles...", BUFFER_SIZE)
    live_buffer = LiveBuffer(maxlen=BUFFER_SIZE)
    try:
        initial_candles = fetch_candles(n_candles=BUFFER_SIZE)
        live_buffer.bulk_load(initial_candles)
    except RuntimeError as e:
        log.error("Failed to load initial candles: %s", e)
        sys.exit(1)

    if not live_buffer.is_ready():
        log.warning(
            "Buffer has only %d/%d candles — model may not be stable for first few steps.",
            len(live_buffer), BUFFER_SIZE
        )

    # ----------------------------------------------------------------
    # 4. Load model
    # ----------------------------------------------------------------
    log.info("Loading DQN model from %s ...", model_path)
    try:
        engine = InferenceEngine(
            model_path=model_path,
            input_dim=WINDOW_SIZE + 3,
            use_interpolation=use_interpolation,
        )
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)
    engine.reset()

    # ----------------------------------------------------------------
    # 5. Init observation builder and position manager
    # ----------------------------------------------------------------
    obs_builder = ObservationBuilder(
        initial_balance=initial_balance,
        window_size=WINDOW_SIZE,
    )
    pos_mgr = PositionManager(
        initial_balance=initial_balance,
        paper_mode=paper_mode,
        log_dir=log_dir,
        session_date=session_date,
    )

    log.info("All systems ready. Starting trading loop...")
    log.info("-" * 70)

    # ----------------------------------------------------------------
    # 6. Main minute loop
    # ----------------------------------------------------------------
    squaredoff = False

    while True:
        now = datetime.now()

        # --- Hard square-off check ---
        if pos_mgr.should_squareoff(now) and not squaredoff:
            candles = live_buffer.as_list()
            if candles:
                current_price = candles[-1]["close"]
                pos_mgr.squareoff(now, current_price)
            squaredoff = True
            log.info("Square-off complete. Waiting for market close...")

        # --- Exit after market close ---
        close_mins = MARKET_CLOSE_H * 60 + MARKET_CLOSE_M
        if now.hour * 60 + now.minute >= close_mins:
            log.info("Market closed. Session ending.")
            break

        # --- Skip trading after square-off but before market close ---
        if squaredoff:
            time.sleep(30)
            continue

        # --- Wait until next candle (top of next minute + 5 sec) ---
        wait_until_next_candle(offset_seconds=5)
        now = datetime.now()

        # --- Fetch latest candles ---
        try:
            new_candles = fetch_candles(n_candles=BUFFER_SIZE)
            live_buffer.bulk_load(new_candles)  # bulk_load deduplicates by design
        except RuntimeError as e:
            log.warning("Candle fetch failed: %s -- retrying next minute", e)
            continue

        if not live_buffer.is_ready():
            log.info("Buffer warming up (%d/%d)...", len(live_buffer), BUFFER_SIZE)
            continue

        candles       = live_buffer.as_list()
        current_price = candles[-1]["close"]
        timestamp     = candles[-1]["date"]

        # --- Build observation ---
        obs = obs_builder.build(
            candles=candles,
            shares_held=pos_mgr.shares_held,
            balance=pos_mgr.balance,
        )
        if obs is None:
            log.warning("Observation builder returned None — skipping step")
            continue

        # --- Infer position ---
        pos_value, action_bin, q_values = engine.predict(obs)

        # --- Execute (paper) trade ---
        pos_mgr.step(
            timestamp=timestamp,
            current_price=current_price,
            action_bin=action_bin,
            action_value=pos_value,
            q_values=q_values,
        )

    # ----------------------------------------------------------------
    # 7. Session complete
    # ----------------------------------------------------------------
    summary = pos_mgr.summary()
    log.info("=" * 70)
    log.info("SESSION COMPLETE")
    log.info("Final Net Worth:  ₹%.2f", summary["final_net_worth"])
    log.info("Return:           %+.2f%%", summary["return_pct"])
    log.info("Trades:           %d", summary["num_trades"])
    log.info("Max Drawdown:     %.2f%%", summary["max_drawdown_pct"])
    log.info("Signals log:      %s", summary["signals_log"])
    log.info("Trades log:       %s", summary["trades_log"])
    log.info("P&L log:          %s", summary["pnl_log"])
    log.info("=" * 70)
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Live NIFTY 50 Paper Trader using trained DQN agent"
    )
    parser.add_argument(
        "--model-path", type=str, default=MODEL_PATH,
        help="Path to policy_net.pth from training (default: from config.py)"
    )
    parser.add_argument(
        "--balance", type=float, default=INITIAL_BALANCE,
        help="Starting paper balance in ₹ (default: 10000)"
    )
    parser.add_argument(
        "--no-interpolation", action="store_true",
        help="Disable action interpolation (use raw DQN decisions each step)"
    )
    args = parser.parse_args()

    run_live_session(
        model_path=args.model_path,
        initial_balance=args.balance,
        paper_mode=True,   # Always paper until explicitly changed in config.py
        use_interpolation=not args.no_interpolation,
    )


if __name__ == "__main__":
    main()
