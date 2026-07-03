"""
live/config.py
==============
Central configuration for the live NIFTY 50 paper-trading system.

Data source: Yahoo Finance (^NSEI) — no credentials needed.
Broker:      Paper trading only — no real orders placed.
"""

import os

# ---------------------------------------------------------------------------
# Yahoo Finance — Data Source
# ---------------------------------------------------------------------------
NIFTY_TICKER = "^NSEI"          # NIFTY 50 index on Yahoo Finance
# Note: Yahoo Finance 1-min data is ~15 min delayed (fine for paper trading)

# ---------------------------------------------------------------------------
# Model Parameters  ← MUST match exactly what was used during training
# ---------------------------------------------------------------------------
INITIAL_BALANCE = 10_000.0      # ₹10,000 starting capital (same as training)
WINDOW_SIZE     = 20            # price history window (training default)
RSI_PERIOD      = 14            # RSI period (core/features.py)
BUFFER_SIZE     = WINDOW_SIZE + RSI_PERIOD + 10   # = 44 candles in memory

COMMISSION          = 0.0005    # 0.05% per trade (same as training env)
DECISION_INTERVAL   = 5         # re-evaluate position every N candles (same as training)
NUM_ACTIONS         = 21        # 21-bin action space (-1.0 to +1.0)

# ---------------------------------------------------------------------------
# Trading Mode
# ---------------------------------------------------------------------------
PAPER_MODE = True    # Always True — no real orders until you decide otherwise

# ---------------------------------------------------------------------------
# Model Checkpoint
# ---------------------------------------------------------------------------
# Path to the trained policy_net.pth saved by experiments/train_chronological.py
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "output_data/fake_ppo_run_2026-07-03_20-12-47/policy_net.pth"
)

# ---------------------------------------------------------------------------
# Market Hours (IST — Asia/Kolkata)
# ---------------------------------------------------------------------------
MARKET_OPEN_H,  MARKET_OPEN_M  = 9,  15   # 09:15 IST
MARKET_CLOSE_H, MARKET_CLOSE_M = 15, 30   # 15:30 IST
SQUAREOFF_H,    SQUAREOFF_M    = 15, 15   # 15:15 IST  ← hard square-off

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LIVE_LOG_DIR = "logs"           # all session logs written here
