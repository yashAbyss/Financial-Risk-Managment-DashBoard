import numpy as np
import pandas as pd
import yfinance as yf


def get_stock_data(ticker: str, start_date, end_date) -> pd.DataFrame:
    """
    Download historical market data from Yahoo Finance.
    """

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            f"No data found for '{ticker}'. "
            "Check the ticker symbol and date range."
        )

    # yfinance can return MultiIndex columns.
    # Convert them into normal columns for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.copy()

    if "Close" not in data.columns:
        raise ValueError("Close price column was not returned.")

    data.dropna(subset=["Close"], inplace=True)

    return data


def calculate_returns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily percentage returns and cumulative returns.
    """

    df = data.copy()

    df["Daily Return"] = df["Close"].pct_change()

    df["Cumulative Return"] = (
        1 + df["Daily Return"].fillna(0)
    ).cumprod() - 1

    return df


def calculate_risk_metrics(
    data: pd.DataFrame,
    risk_free_rate: float = 0.0
) -> dict:
    """
    Calculate important financial risk metrics.
    """

    returns = data["Daily Return"].dropna()

    if returns.empty:
        raise ValueError("Not enough data to calculate risk metrics.")

    trading_days = 252

    # Annualized return
    annual_return = returns.mean() * trading_days

    # Annualized volatility
    annual_volatility = returns.std() * np.sqrt(trading_days)

    # Sharpe Ratio
    if annual_volatility != 0:
        sharpe_ratio = (
            annual_return - risk_free_rate
        ) / annual_volatility
    else:
        sharpe_ratio = np.nan

    # Maximum Drawdown
    wealth = (1 + returns).cumprod()

    running_max = wealth.cummax()

    drawdown = (wealth / running_max) - 1

    max_drawdown = drawdown.min()

    # Total return
    total_return = (
        data["Close"].iloc[-1] / data["Close"].iloc[0]
    ) - 1

    return {
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Annual Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": max_drawdown
    }


def add_moving_averages(
    data: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50
) -> pd.DataFrame:
    """
    Calculate moving averages and generate trading signals.
    """

    if short_window >= long_window:
        raise ValueError(
            "Short moving average must be smaller than long moving average."
        )

    df = data.copy()

    df["Short MA"] = df["Close"].rolling(
        window=short_window
    ).mean()

    df["Long MA"] = df["Close"].rolling(
        window=long_window
    ).mean()

    # 1 = invested
    # 0 = out of market
    df["Signal"] = 0

    valid = df["Long MA"].notna()

    df.loc[
        valid,
        "Signal"
    ] = (
        df.loc[valid, "Short MA"]
        > df.loc[valid, "Long MA"]
    ).astype(int)

    # Detect crossover points
    df["Position Change"] = df["Signal"].diff()

    return df


def backtest_strategy(data: pd.DataFrame) -> pd.DataFrame:
    """
    Backtest the moving-average strategy.

    shift(1) is important because today's signal should only
    affect the next trading period. This avoids look-ahead bias.
    """

    df = data.copy()

    df["Strategy Return"] = (
        df["Daily Return"]
        * df["Signal"].shift(1)
    )

    df["Strategy Return"] = df["Strategy Return"].fillna(0)

    df["Buy & Hold Growth"] = (
        1 + df["Daily Return"].fillna(0)
    ).cumprod()

    df["Strategy Growth"] = (
        1 + df["Strategy Return"]
    ).cumprod()

    return df


def strategy_metrics(data: pd.DataFrame) -> dict:
    """
    Calculate strategy performance statistics.
    """

    strategy_returns = data["Strategy Return"].dropna()

    trading_days = 252

    annual_return = strategy_returns.mean() * trading_days

    volatility = (
        strategy_returns.std() * np.sqrt(trading_days)
    )

    if volatility != 0:
        sharpe = annual_return / volatility
    else:
        sharpe = np.nan

    wealth = (1 + strategy_returns).cumprod()

    drawdown = wealth / wealth.cummax() - 1

    max_drawdown = drawdown.min()

    total_return = data["Strategy Growth"].iloc[-1] - 1

    return {
        "Strategy Total Return": total_return,
        "Strategy Annual Return": annual_return,
        "Strategy Volatility": volatility,
        "Strategy Sharpe Ratio": sharpe,
        "Strategy Maximum Drawdown": max_drawdown
    }


def current_position_streak(data: pd.DataFrame) -> dict:
    """
    Describe the strategy's current position (Long / Flat) and
    how many trading sessions it has held that position for.
    """

    signal = data["Signal"].dropna()

    if signal.empty:
        return {"state": "Flat", "days": 0}

    current = int(signal.iloc[-1])

    streak = 1

    for value in signal.iloc[-2::-1]:
        if int(value) == current:
            streak += 1
        else:
            break

    return {
        "state": "Long" if current == 1 else "Flat",
        "days": streak,
    }