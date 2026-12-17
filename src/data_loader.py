import yfinance as yf
import pandas as pd
from pathlib import Path


def download_stock_data(
    ticker="RELIANCE.NS",
    period="5y",
    interval="1d"
):
    print(f"Downloading data for {ticker}...")

    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        raise ValueError("No market data downloaded.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / f"{ticker.replace('.', '_')}.csv"
    df.to_csv(file_path, index=False)

    print(f"Downloaded {len(df)} rows.")
    print(f"Saved to: {file_path}")

    return df


if __name__ == "__main__":
    data = download_stock_data()
    print(data.head())
    print(data.tail())

