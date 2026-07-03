"""
live/data_feed.py  (Yahoo Finance version)
==========================================
Fetches live NIFTY 50 1-minute candles from Yahoo Finance.

Why Yahoo Finance instead of AngelOne?
  - Zero setup — no API key, no KYC, no account
  - Data is ~15 min delayed (free tier) — fine for paper trading
  - Never requires authentication or TOTP
  - Ticker: ^NSEI  (NIFTY 50 index on NSE)

How it works:
  - Every minute, download today's full 1-min history for ^NSEI
  - Take the last N candles to fill the rolling buffer
  - The LiveBuffer deduplicates by timestamp, so re-fetching is safe

Parity with the AngelOne version:
  - Same LiveBuffer class and interface
  - Same wait_until_next_candle() helper
  - fetch_candles() now takes no auth argument — just call it directly
"""

import logging
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from live.config import NIFTY_TICKER, BUFFER_SIZE, WINDOW_SIZE, RSI_PERIOD

logger = logging.getLogger(__name__)

# Silence yfinance's own debug noise
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Candle Fetcher — Yahoo Finance
# ---------------------------------------------------------------------------

def fetch_candles(n_candles: int = BUFFER_SIZE) -> list[dict]:
    """
    Fetch the latest 1-minute NIFTY 50 candles from Yahoo Finance.

    Args:
        n_candles: How many of the most-recent candles to return.

    Returns:
        List of candle dicts (oldest first), each with keys:
        date, open, high, low, close, volume.

    Raises:
        RuntimeError: If Yahoo Finance returns no data (e.g. pre-market,
                      weekend, or connectivity issue).
    """
    try:
        ticker = yf.Ticker(NIFTY_TICKER)
        # Fetch today + yesterday in case we're near market open
        # and today has very few candles yet
        df = ticker.history(period="2d", interval="1m", auto_adjust=True)

        if df is None or len(df) == 0:
            raise RuntimeError(
                f"Yahoo Finance returned no data for {NIFTY_TICKER}. "
                "Market may be closed, or check your internet connection."
            )

        # Convert index to naive datetime (strip timezone) for consistency
        df.index = df.index.tz_localize(None) if df.index.tz is None \
                   else df.index.tz_convert("Asia/Kolkata").tz_localize(None)

        # Build candle list (oldest first)
        candles = []
        for ts, row in df.iterrows():
            candles.append({
                "date":   ts.to_pydatetime(),
                "open":   float(row["Open"]),
                "high":   float(row["High"]),
                "low":    float(row["Low"]),
                "close":  float(row["Close"]),
                "volume": int(row.get("Volume", 0)),
            })

        # Return only the last n_candles
        return candles[-n_candles:]

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to fetch candles from Yahoo Finance: {e}") from e


# ---------------------------------------------------------------------------
# Live Rolling Buffer
# ---------------------------------------------------------------------------

class LiveBuffer:
    """
    Rolling deque of candle dicts, deduplicated by timestamp.

    The buffer keeps at most `maxlen` candles. When new candles arrive
    from fetch_candles(), bulk_load() updates the buffer without adding
    duplicates — safe to call every minute.
    """

    def __init__(self, maxlen: int = BUFFER_SIZE):
        self._buf: deque[dict] = deque(maxlen=maxlen)
        self._seen_timestamps: set = set()
        self.maxlen = maxlen

    def bulk_load(self, candles: list[dict]) -> int:
        """
        Add new candles to the buffer (skipping duplicates by timestamp).

        Returns:
            Number of new candles actually added.
        """
        added = 0
        for c in candles:
            ts = c["date"]
            if ts not in self._seen_timestamps:
                self._buf.append(c)
                self._seen_timestamps.add(ts)
                added += 1

        # Keep seen_timestamps from growing unboundedly
        if len(self._seen_timestamps) > self.maxlen * 3:
            oldest_kept = {c["date"] for c in self._buf}
            self._seen_timestamps = oldest_kept

        if added:
            logger.debug("Buffer: added %d new candles, total=%d/%d",
                         added, len(self._buf), self.maxlen)
        return added

    def is_ready(self) -> bool:
        """True if the buffer has enough candles for a valid observation."""
        return len(self._buf) >= max(WINDOW_SIZE, RSI_PERIOD + 1)

    def as_list(self) -> list[dict]:
        """Return all candles as a list (oldest first)."""
        return list(self._buf)

    def latest_price(self) -> Optional[float]:
        """Return the most recent close price, or None if empty."""
        return self._buf[-1]["close"] if self._buf else None

    def __len__(self) -> int:
        return len(self._buf)


# ---------------------------------------------------------------------------
# Timing Helper
# ---------------------------------------------------------------------------

def wait_until_next_candle(offset_seconds: int = 5) -> None:
    """
    Block until `offset_seconds` past the next whole minute.

    Example: if now is 09:34:22, waits until 09:35:05 (5 sec after candle close).
    This gives Yahoo Finance time to publish the completed candle.
    """
    now    = datetime.now()
    target = now.replace(second=offset_seconds, microsecond=0) + timedelta(minutes=1)
    wait   = (target - now).total_seconds()
    if wait > 0:
        logger.debug("Waiting %.1f sec for next candle at %s...",
                     wait, target.strftime("%H:%M:%S"))
        time.sleep(wait)


# ---------------------------------------------------------------------------
# Quick connectivity test
# ---------------------------------------------------------------------------

def test_connection() -> bool:
    """
    Verify Yahoo Finance is reachable and returning NIFTY data.
    Call this at startup before entering the trading loop.

    Returns:
        True if data received, False otherwise.
    """
    try:
        candles = fetch_candles(n_candles=5)
        if candles:
            latest = candles[-1]
            logger.info(
                "Yahoo Finance OK — last candle: %s  NIFTY=%.2f",
                latest["date"].strftime("%Y-%m-%d %H:%M"),
                latest["close"],
            )
            return True
        return False
    except RuntimeError as e:
        logger.error("Yahoo Finance connectivity test FAILED: %s", e)
        return False
