
from pathlib import Path

import pandas as pd
import yfinance as yf


TICKER = "RELIANCE.NS"
DATA_PATH = Path("data/processed/RELIANCE_cleaned.csv")


def update_market_data():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fetching latest data for {TICKER}...")

    # Fetch recent trading sessions
    latest = yf.download(
        TICKER,
        period="10d",
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    if latest.empty:
        raise RuntimeError("No market data received from Yahoo Finance.")

    # Handle yfinance MultiIndex columns
    if isinstance(latest.columns, pd.MultiIndex):
        latest.columns = latest.columns.get_level_values(0)

    latest = latest.reset_index()

    # Standardize column names
    latest.columns = [str(col).replace(" ", "") for col in latest.columns]

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    latest = latest[required]

    latest["Date"] = pd.to_datetime(latest["Date"]).dt.tz_localize(None)

    if DATA_PATH.exists():
        historical = pd.read_csv(DATA_PATH)
        historical["Date"] = pd.to_datetime(
            historical["Date"]
        ).dt.tz_localize(None)

        combined = pd.concat(
            [historical, latest],
            ignore_index=True
        )
    else:
        combined = latest

    combined = combined.drop_duplicates(
        subset="Date",
        keep="last"
    )

    combined = combined.sort_values("Date").reset_index(drop=True)

    combined.to_csv(DATA_PATH, index=False)

    print("\nData update successful!")
    print(f"Total rows: {len(combined)}")
    print(f"Latest available date: {combined['Date'].max().date()}")
    print(f"Saved to: {DATA_PATH}")


if __name__ == "__main__":
    update_market_data()
