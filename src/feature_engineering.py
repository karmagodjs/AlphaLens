import pandas as pd
import numpy as np
from pathlib import Path


def calculate_rsi(series, period=14):

    delta = series.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    return rsi


def create_features(df):

    df = df.copy()

    df = df.sort_values("Date").reset_index(drop=True)

    df["daily_return"] = df["Close"].pct_change()
    df["return_5d"] = df["Close"].pct_change(5)
    df["return_10d"] = df["Close"].pct_change(10)

    df["momentum_5"] = df["Close"] / df["Close"].shift(5) - 1
    df["momentum_10"] = df["Close"] / df["Close"].shift(10) - 1
    df["momentum_20"] = df["Close"] / df["Close"].shift(20) - 1

    df["volatility_5"] = (
        df["daily_return"].rolling(5).std()
    )

    df["volatility_10"] = (
        df["daily_return"].rolling(10).std()
    )

    df["volatility_20"] = (
        df["daily_return"].rolling(20).std()
    )

    df["rsi_14"] = calculate_rsi(df["Close"], 14)

    ema_12 = df["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema_26 = df["Close"].ewm(
        span=26, adjust=False
    ).mean()

    df["macd"] = ema_12 - ema_26

    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()

    df["macd_histogram"] = (
        df["macd"] - df["macd_signal"]
    )

    df["volume_change"] = df["Volume"].pct_change()

    volume_avg = df["Volume"].rolling(20).mean()

    df["volume_ratio"] = (
        df["Volume"] / volume_avg
    )

    df["high_low_range"] = (
        df["High"] - df["Low"]
    ) / df["Close"]

    df["close_open_return"] = (
        df["Close"] - df["Open"]
    ) / df["Open"]

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


if __name__ == "__main__":

    input_path = Path("data/processed/RELIANCE_cleaned.csv")

    output_path = Path("data/processed/RELIANCE_features.csv")

    data = pd.read_csv(input_path)

    features = create_features(data)

    features = features.dropna().reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_path, index=False)

    print("Feature engineering completed!")
    print("Final shape:", features.shape)
    print("\nGenerated columns:")
    print(features.columns.tolist())

    print("\nFeature sample:")
    print(features.tail())

