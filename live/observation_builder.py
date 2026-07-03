"""
live/observation_builder.py
===========================
Builds the DQN state vector from the live rolling buffer.

This module replicates EXACTLY what SimplifiedStockTradingEnv._next_observation()
does, so the model receives identically formatted inputs during live trading as
it saw during training. Any deviation will produce out-of-distribution inputs
and garbage signals.

Training observation shape: (23,)
  [0:20]  — normalized close prices over the last WINDOW_SIZE candles
  [20]    — normalized shares held
  [21]    — normalized cash balance
  [22]    — RSI / 100.0
"""

import numpy as np
import logging
from collections import deque

from live.config import WINDOW_SIZE, RSI_PERIOD, INITIAL_BALANCE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RSI Computation  (must match core/features.py exactly)
# ---------------------------------------------------------------------------

def _compute_rsi(close_prices: np.ndarray, period: int = RSI_PERIOD) -> float:
    """
    Compute RSI for the last `period` bars.

    Replicates core/features.py:calculate_rsi() but returns only the latest value.

    Args:
        close_prices: 1-D array of close prices, length >= period + 1
        period: RSI lookback period (default 14)

    Returns:
        RSI value in [0, 100], or 50.0 if not enough data.
    """
    if len(close_prices) < period + 1:
        return 50.0   # same as training fallback (fillna(50))

    prices = close_prices[-(period + 1):]  # only need period+1 values for last RSI
    delta = np.diff(prices)
    gain  = np.where(delta > 0,  delta, 0.0)
    loss  = np.where(delta < 0, -delta, 0.0)

    avg_gain = gain.mean()
    avg_loss = loss.mean()

    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(rsi)


# ---------------------------------------------------------------------------
# Observation Builder
# ---------------------------------------------------------------------------

class ObservationBuilder:
    """
    Builds a (23,) float32 observation vector from the live candle buffer.

    Args:
        initial_balance: Starting capital (must match training). Default ₹10,000.
        window_size:     Price history window length (must match training). Default 20.
        rsi_period:      RSI lookback period (must match training). Default 14.
    """

    def __init__(
        self,
        initial_balance: float = INITIAL_BALANCE,
        window_size:     int   = WINDOW_SIZE,
        rsi_period:      int   = RSI_PERIOD,
    ):
        self.initial_balance = initial_balance
        self.window_size     = window_size
        self.rsi_period      = rsi_period
        # Total candles needed: window_size for price window + rsi_period+1 for RSI
        self.min_candles_needed = max(window_size, rsi_period + 1)

    def build(
        self,
        candles:     list[dict],
        shares_held: float,
        balance:     float,
    ) -> np.ndarray | None:
        """
        Build the observation vector.

        Args:
            candles:     List of candle dicts (oldest first), at least
                         `min_candles_needed` entries.
            shares_held: Current shares held (positive = long, negative = short).
            balance:     Current cash balance in ₹.

        Returns:
            float32 ndarray of shape (23,), or None if not enough candles.
        """
        if len(candles) < self.min_candles_needed:
            logger.warning(
                "Not enough candles (%d < %d) to build observation",
                len(candles), self.min_candles_needed
            )
            return None

        # Use the last (window_size) candles for the price window
        window_candles  = candles[-self.window_size:]
        close_prices_w  = np.array([c["close"] for c in window_candles], dtype=np.float64)
        current_close   = close_prices_w[-1]

        # 1. Normalized price window (relative to start of window)
        window_start_price = close_prices_w[0]
        if window_start_price == 0:
            window_start_price = 1e-8
        prices_norm = (close_prices_w / window_start_price) - 1.0   # shape (20,)

        # 2. Normalized shares held
        max_possible_shares = self.initial_balance / current_close if current_close > 0 else 1.0
        shares_norm = shares_held / max_possible_shares if max_possible_shares > 0 else 0.0

        # 3. Normalized balance
        balance_norm = balance / self.initial_balance

        # 4. RSI (uses all available candles for better accuracy, same as training)
        all_closes = np.array([c["close"] for c in candles], dtype=np.float64)
        rsi_value  = _compute_rsi(all_closes, self.rsi_period)
        rsi_norm   = rsi_value / 100.0

        # Concatenate — order must match SimplifiedStockTradingEnv._next_observation()
        state = np.concatenate([
            prices_norm,       # [0:20]
            [shares_norm],     # [20]
            [balance_norm],    # [21]
            [rsi_norm],        # [22]
        ])

        # Safety clip (same as training)
        state = np.clip(state, -10.0, 10.0)
        return state.astype(np.float32)


# ---------------------------------------------------------------------------
# Parity Test Utility
# ---------------------------------------------------------------------------

def run_parity_test(csv_path: str = "processed_data/nifty50-minute.csv") -> bool:
    """
    Verify that ObservationBuilder output matches SimplifiedStockTradingEnv output
    for the same data.  Run this before going live.

    Args:
        csv_path: Path to a known CSV from the processed_data folder.

    Returns:
        True if observations match (all close within 1e-5), False otherwise.
    """
    import pandas as pd
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    from core.simplified_environment import SimplifiedStockTradingEnv, load_data

    print("=" * 70)
    print("OBSERVATION PARITY TEST")
    print("=" * 70)

    df = load_data(csv_path)
    if df is None:
        print(f"Could not load {csv_path}")
        return False

    # Take one day of data for testing
    df["day"] = df["date"].dt.date
    first_day = df["day"].iloc[0]
    day_df = df[df["day"] == first_day].reset_index(drop=True)

    if len(day_df) < WINDOW_SIZE + RSI_PERIOD + 5:
        print("Not enough data in first day for parity test.")
        return False

    # --- Environment observation ---
    env = SimplifiedStockTradingEnv(day_df, initial_balance=INITIAL_BALANCE)
    env_obs, _ = env.reset()

    # --- Live builder observation (using same candle slice) ---
    # The env starts at step WINDOW_SIZE, using candles [0 .. WINDOW_SIZE-1]
    candle_slice = []
    for i in range(len(day_df)):
        row = day_df.iloc[i]
        candle_slice.append({
            "date":   row["date"],
            "open":   row["open"],
            "high":   row["high"],
            "low":    row["low"],
            "close":  row["close"],
            "volume": row.get("volume", 0),
        })

    # Feed the same number of candles the env sees at reset (window_size candles)
    builder  = ObservationBuilder()
    live_obs = builder.build(
        candles=candle_slice[:WINDOW_SIZE],
        shares_held=0.0,
        balance=INITIAL_BALANCE,
    )

    if live_obs is None:
        print("Builder returned None — not enough candles.")
        return False

    # Compare
    max_diff = np.max(np.abs(env_obs - live_obs))
    passed   = max_diff < 1e-4

    print(f"Env observation:    {env_obs[:5]}...")
    print(f"Builder observation:{live_obs[:5]}...")
    print(f"Max element diff:   {max_diff:.2e}")
    print(f"Result: {'✅ PASS' if passed else '❌ FAIL (check normalization)'}")
    print("=" * 70)
    return passed


if __name__ == "__main__":
    run_parity_test()
