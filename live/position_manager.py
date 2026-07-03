"""
live/position_manager.py
========================
Paper trading engine that mirrors SimplifiedStockTradingEnv.step() logic.

In PAPER_MODE (default), no real orders are placed — only internal state and
P&L are updated. This lets you validate the model's performance risk-free.

Key rules enforced:
  - Commission: 0.05% per trade (matches training env)
  - Short selling: supported (negative shares_held)
  - 15:15 hard square-off: ALL positions closed, no exceptions.
  - Position sizing: identical formula to training (target_value / current_price)

All trades are logged to a CSV for review in the dashboard.
"""

import logging
import os
import csv
from datetime import datetime
from dataclasses import dataclass, field

from live.config import (
    INITIAL_BALANCE, COMMISSION, SQUAREOFF_H, SQUAREOFF_M,
    PAPER_MODE, LIVE_LOG_DIR, NUM_ACTIONS
)

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trade Record
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    timestamp:     datetime
    step:          int
    price:         float
    action_bin:    int
    action_value:  float       # position % (-1.0 to +1.0)
    shares_traded: int         # positive = bought, negative = sold
    trade_value:   float       # ₹ value of trade
    commission:    float       # ₹ commission paid
    shares_held:   float       # after trade
    balance:       float       # cash after trade
    net_worth:     float
    reward:        float
    note:          str = ""    # e.g. "SQUAREOFF"


# ---------------------------------------------------------------------------
# Position Manager
# ---------------------------------------------------------------------------

class PositionManager:
    """
    Paper (or live) position manager.  Replicates SimplifiedStockTradingEnv.step()
    trade execution logic exactly.

    Args:
        initial_balance: Starting cash in ₹.
        paper_mode:      If True, no real orders. Default True.
        log_dir:         Directory where trade and P&L CSVs are written.
        session_date:    Date string used for log filenames (default: today).
    """

    def __init__(
        self,
        initial_balance: float = INITIAL_BALANCE,
        paper_mode:      bool  = PAPER_MODE,
        log_dir:         str   = LIVE_LOG_DIR,
        session_date:    str   | None = None,
    ):
        self.initial_balance = initial_balance
        self.paper_mode      = paper_mode

        # Portfolio state (mirrors env variables)
        self.balance:     float = initial_balance
        self.shares_held: float = 0.0
        self.cost_basis:  float = 0.0
        self.net_worth:   float = initial_balance
        self.max_net_worth: float = initial_balance
        self.num_trades:  int   = 0
        self.step:        int   = 0

        # History for P&L curve
        self.net_worth_history: list[float] = [initial_balance]
        self.trades:            list[TradeRecord] = []

        # Logging
        if session_date is None:
            session_date = datetime.now().strftime("%Y-%m-%d")
        session_dir = os.path.join(log_dir, f"live_session_{session_date}")
        os.makedirs(session_dir, exist_ok=True)

        self._signals_path = os.path.join(session_dir, "signals.csv")
        self._trades_path  = os.path.join(session_dir, "trades.csv")
        self._pnl_path     = os.path.join(session_dir, "pnl.csv")

        self._init_csvs()
        mode_str = "PAPER" if paper_mode else "⚠️  LIVE"
        logger.info("PositionManager initialized [%s] balance=₹%.2f", mode_str, initial_balance)

    # ------------------------------------------------------------------
    # CSV Initialization
    # ------------------------------------------------------------------

    def _init_csvs(self) -> None:
        with open(self._signals_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "timestamp", "price", "action_bin",
                        "action_value", "shares_held", "balance", "net_worth",
                        "reward", "q_max", "q_mean"])

        with open(self._trades_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "timestamp", "price", "direction",
                        "shares", "value", "commission", "note"])

        with open(self._pnl_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "timestamp", "net_worth", "return_pct",
                        "shares_held", "balance"])

    # ------------------------------------------------------------------
    # Core Step  (mirrors SimplifiedStockTradingEnv.step exactly)
    # ------------------------------------------------------------------

    def step(
        self,
        timestamp:     datetime,
        current_price: float,
        action_bin:    int,
        action_value:  float,   # already converted from bin, in [-1.0, +1.0]
        q_values:      np.ndarray | None = None,
    ) -> float:
        """
        Execute one trading step.

        Args:
            timestamp:     Candle close time.
            current_price: Current close price of NIFTY 50.
            action_bin:    Action index [0, 20].
            action_value:  Corresponding position percentage.
            q_values:      Full Q-value array for logging (optional).

        Returns:
            reward: Normalised change in net worth (same formula as training).
        """
        prev_net_worth = self.net_worth

        # ---- Target position calculation (mirrors env.step) ----
        target_value  = abs(action_value) * self.net_worth
        target_shares = int(target_value / current_price) if current_price > 0 else 0

        if action_value > 0:
            target_shares =  target_shares    # long
        elif action_value < 0:
            target_shares = -target_shares    # short
        else:
            target_shares = 0                 # flat / cash

        shares_to_trade = target_shares - int(self.shares_held)

        # ---- Execute trades ----
        trade_note = ""
        if shares_to_trade > 0:
            self._buy(timestamp, current_price, shares_to_trade)
            trade_note = "BUY"
        elif shares_to_trade < 0:
            self._sell_or_short(timestamp, current_price, -shares_to_trade)
            trade_note = "SELL/SHORT"

        # ---- Update net worth (same as env, using current price for valuation) ----
        if self.shares_held >= 0:
            position_value = self.shares_held * current_price
        else:
            # Short position P&L: initial cash - current buyback cost
            position_value = abs(self.shares_held) * (2 * self.cost_basis - current_price)

        self.net_worth = self.balance + position_value
        if self.net_worth > self.max_net_worth:
            self.max_net_worth = self.net_worth

        reward = (self.net_worth - prev_net_worth) / self.initial_balance
        self.net_worth_history.append(self.net_worth)
        self.step += 1

        # ---- Log ----
        return_pct = (self.net_worth - self.initial_balance) / self.initial_balance * 100

        q_max  = float(q_values.max())  if q_values is not None else 0.0
        q_mean = float(q_values.mean()) if q_values is not None else 0.0

        with open(self._signals_path, "a", newline="") as f:
            csv.writer(f).writerow([
                self.step, timestamp.strftime("%H:%M"), current_price,
                action_bin, f"{action_value:.3f}",
                f"{self.shares_held:.0f}", f"{self.balance:.2f}",
                f"{self.net_worth:.2f}", f"{reward:.6f}",
                f"{q_max:.4f}", f"{q_mean:.4f}",
            ])

        with open(self._pnl_path, "a", newline="") as f:
            csv.writer(f).writerow([
                self.step, timestamp.strftime("%H:%M"),
                f"{self.net_worth:.2f}", f"{return_pct:.3f}",
                f"{self.shares_held:.0f}", f"{self.balance:.2f}",
            ])

        logger.info(
            "Step %4d | %s | Price ₹%8.2f | Pos %+.1f | "
            "NW ₹%9.2f | Ret %+.2f%% | Trades %d",
            self.step, timestamp.strftime("%H:%M"), current_price,
            action_value, self.net_worth, return_pct, self.num_trades
        )

        return reward

    # ------------------------------------------------------------------
    # Trade Execution Helpers (mirrors env.step trade logic)
    # ------------------------------------------------------------------

    def _buy(self, ts: datetime, price: float, shares: int) -> None:
        cost = shares * price
        fee  = cost * COMMISSION
        if cost + fee <= self.balance:
            self.balance    -= (cost + fee)
            self.shares_held += shares
            self.cost_basis  = price
            self.num_trades  += 1
            self._log_trade(ts, price, "BUY", shares, cost, fee)
        else:
            # Partial fill: buy as many as we can
            affordable = int(self.balance / (price * (1 + COMMISSION)))
            if affordable > 0:
                c = affordable * price
                f = c * COMMISSION
                self.balance    -= (c + f)
                self.shares_held += affordable
                self.cost_basis  = price
                self.num_trades  += 1
                self._log_trade(ts, price, "BUY(partial)", affordable, c, f)

    def _sell_or_short(self, ts: datetime, price: float, shares_to_sell: int) -> None:
        if self.shares_held >= 0:
            # Currently long or flat
            if shares_to_sell <= self.shares_held:
                # Sell existing long
                revenue = shares_to_sell * price
                fee     = revenue * COMMISSION
                self.balance    += revenue - fee
                self.shares_held -= shares_to_sell
                if self.shares_held == 0:
                    self.cost_basis = 0
                self.num_trades += 1
                self._log_trade(ts, price, "SELL", shares_to_sell, revenue, fee)
            else:
                # Sell all long first, then open short
                if self.shares_held > 0:
                    rev = self.shares_held * price
                    fee = rev * COMMISSION
                    self.balance    += rev - fee
                    shares_to_sell  -= int(self.shares_held)
                    self.shares_held = 0
                    self.num_trades  += 1
                    self._log_trade(ts, price, "SELL(close_long)", int(self.shares_held), rev, fee)
                # Open short
                if shares_to_sell > 0:
                    revenue = shares_to_sell * price
                    fee     = revenue * COMMISSION
                    self.balance    += revenue - fee
                    self.shares_held = -shares_to_sell
                    self.cost_basis  = price
                    self.num_trades  += 1
                    self._log_trade(ts, price, "SHORT", shares_to_sell, revenue, fee)
        else:
            # Currently short — buying to cover
            if shares_to_sell <= abs(self.shares_held):
                cost = shares_to_sell * price
                fee  = cost * COMMISSION
                self.balance    -= (cost + fee)
                self.shares_held += shares_to_sell
                if self.shares_held == 0:
                    self.cost_basis = 0
                self.num_trades += 1
                self._log_trade(ts, price, "COVER", shares_to_sell, cost, fee)

    def _log_trade(self, ts, price, direction, shares, value, commission, note="") -> None:
        with open(self._trades_path, "a", newline="") as f:
            csv.writer(f).writerow([
                self.step, ts.strftime("%H:%M"), f"{price:.2f}",
                direction, shares, f"{value:.2f}", f"{commission:.4f}", note
            ])

    # ------------------------------------------------------------------
    # Square-Off  (MANDATORY at 15:15)
    # ------------------------------------------------------------------

    def should_squareoff(self, now: datetime) -> bool:
        """Return True if current time is at or past the square-off time."""
        return (now.hour > SQUAREOFF_H) or \
               (now.hour == SQUAREOFF_H and now.minute >= SQUAREOFF_M)

    def squareoff(self, timestamp: datetime, current_price: float) -> None:
        """
        Close ALL open positions immediately.

        This is called hard at 15:15 and is not optional.
        """
        if self.shares_held == 0:
            logger.info("Square-off: no open position.")
            return

        logger.warning(
            "⚠️  SQUARE-OFF at %s | shares=%d | price=₹%.2f",
            timestamp.strftime("%H:%M"), int(self.shares_held), current_price
        )

        if self.shares_held > 0:
            # Close long
            shares = int(self.shares_held)
            revenue = shares * current_price
            fee     = revenue * COMMISSION
            self.balance    += revenue - fee
            self.shares_held = 0
            self.cost_basis  = 0
            self.num_trades  += 1
            self._log_trade(timestamp, current_price, "SQUAREOFF(LONG)", shares, revenue, fee, "EOD_SQUAREOFF")
        else:
            # Cover short
            shares = int(abs(self.shares_held))
            cost = shares * current_price
            fee  = cost * COMMISSION
            self.balance    -= (cost + fee)
            self.shares_held = 0
            self.cost_basis  = 0
            self.num_trades  += 1
            self._log_trade(timestamp, current_price, "SQUAREOFF(SHORT)", shares, cost, fee, "EOD_SQUAREOFF")

        self.net_worth = self.balance
        return_pct     = (self.net_worth - self.initial_balance) / self.initial_balance * 100
        logger.info(
            "Square-off complete | Final NW=₹%.2f | Return=%+.2f%% | Trades=%d",
            self.net_worth, return_pct, self.num_trades
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a dict with session summary statistics."""
        returns  = (self.net_worth - self.initial_balance) / self.initial_balance * 100
        nw_arr   = np.array(self.net_worth_history)
        peak     = np.maximum.accumulate(nw_arr)
        dd       = (nw_arr - peak) / np.where(peak == 0, 1, peak)
        max_dd   = float(dd.min() * 100)
        return {
            "initial_balance": self.initial_balance,
            "final_net_worth": self.net_worth,
            "return_pct":      returns,
            "num_trades":      self.num_trades,
            "max_drawdown_pct": max_dd,
            "steps":           self.step,
            "signals_log":     self._signals_path,
            "trades_log":      self._trades_path,
            "pnl_log":         self._pnl_path,
        }
