import pandas as pd


def calculate_rsi(prices, period=14):
    """
    Calculate Relative Strength Index (RSI).

    Returns values between 0 and 100.
    """
    delta = prices.diff()

    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / (avg_loss + 1e-8)

    rsi = 100 - (100 / (1 + rs))

    return rsi


def calculate_macd(
    prices,
    fast_period=12,
    slow_period=26,
    signal_period=9
):
    """
    Calculate MACD.

    Returns:
        macd_line
        signal_line
        histogram
    """

    ema_fast = prices.ewm(
        span=fast_period,
        adjust=False
    ).mean()

    ema_slow = prices.ewm(
        span=slow_period,
        adjust=False
    ).mean()

    macd_line = ema_fast - ema_slow

    signal_line = macd_line.ewm(
        span=signal_period,
        adjust=False
    ).mean()

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram