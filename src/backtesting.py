
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
FEATURES_PATH = ROOT / "data/processed/RELIANCE_features.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_TRAIN_RATIO = 0.70
RETRAIN_INTERVAL = 63
PURGE_GAP = 2

BUY_THRESHOLD = 0.55
TRADING_COST = 0.001

RANDOM_STATE = 42


# ==================================================
# 1. LOAD AND VALIDATE DATA
# ==================================================

df = pd.read_csv(DATA_PATH)
market = pd.read_csv(FEATURES_PATH)

df["Date"] = pd.to_datetime(df["Date"])
market["Date"] = pd.to_datetime(market["Date"])

df = df.sort_values("Date").reset_index(drop=True)
market = market.sort_values("Date").reset_index(drop=True)

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found in ML dataset.")

if market["Date"].duplicated().any():
    raise ValueError("Duplicate dates found in market data.")

if not df["Date"].equals(
    market["Date"].iloc[:len(df)].reset_index(drop=True)
):
    raise ValueError("Dataset dates do not align.")

if len(market) < len(df) + 2:
    raise ValueError("Missing future market data.")

if not {"Open", "Close"}.issubset(market.columns):
    raise ValueError("Market data must contain Open and Close columns.")

excluded = ["Date", "target", "future_return"]

feature_columns = [
    col for col in df.columns
    if col not in excluded
]

if not feature_columns:
    raise ValueError("No feature columns found.")

X = df[feature_columns]
y = df["target"].astype(int)

if y.nunique() != 2:
    raise ValueError("Target must contain both classes.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if X.isna().all().any():
    raise ValueError("One or more features contain only missing values.")

if not np.isfinite(X.select_dtypes(include=np.number)).all().all():
    raise ValueError("Features contain infinite values.")

if not market[["Open", "Close"]].apply(
    lambda col: np.isfinite(col).all()
).all():
    raise ValueError("Market prices contain missing or infinite values.")

if (market[["Open", "Close"]] <= 0).any().any():
    raise ValueError("Market prices must be positive.")

print("\nDATA LOADED")
print("ML dataset:", df.shape)
print("Market dataset:", market.shape)
print("Features:", len(feature_columns))
print("Target distribution:")
print(y.value_counts())


# ==================================================
# 2. WALK-FORWARD TRAINING
# ==================================================

initial_train_size = int(len(df) * INITIAL_TRAIN_RATIO)

predictions = []

for start in range(
    initial_train_size,
    len(df),
    RETRAIN_INTERVAL
):

    end = min(start + RETRAIN_INTERVAL, len(df))

    # Purge two observations before prediction period.
    train_stop = start - PURGE_GAP

    X_train = X.iloc[:train_stop]
    y_train = y.iloc[:train_stop]

    X_test = X.iloc[start:end]

    if len(X_train) == 0:
        raise ValueError("Insufficient training observations.")

    if y_train.nunique() < 2:
        raise ValueError("Training fold contains only one class.")

    # Same configuration as production Logistic Regression.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    fold = pd.DataFrame({
        "Signal_Index": np.arange(start, end),
        "Date": df["Date"].iloc[start:end].to_numpy(),
        "Entry_Date": market["Date"].iloc[
            start + 1:end + 1
        ].to_numpy(),
        "Exit_Date": market["Date"].iloc[
            start + 2:end + 2
        ].to_numpy(),
        "probability": probabilities
    })

    predictions.append(fold)

    print(
        f"Trained through "
        f"{df['Date'].iloc[train_stop - 1].date()} | "
        f"Predicted {len(fold)} observations"
    )


if not predictions:
    raise ValueError("Not enough data for walk-forward backtesting.")

results = pd.concat(predictions, ignore_index=True)

results["position"] = (
    results["probability"] >= BUY_THRESHOLD
).astype(int)


# ==================================================
# 3. PREVIOUS DAY DIRECTION BASELINE
# ==================================================

previous_direction = market["Close"].pct_change().shift(1)

signal_indices = results["Signal_Index"].to_numpy()

results["previous_position"] = (
    previous_direction.iloc[signal_indices]
    .fillna(0)
    .gt(0)
    .astype(int)
    .to_numpy()
)


# ==================================================
# 4. SINGLE ACTIVE POSITION SIMULATOR
# ==================================================

first_signal = int(results["Signal_Index"].iloc[0])
last_signal = int(results["Signal_Index"].iloc[-1])

daily_market = market.iloc[
    first_signal + 1:last_signal + 3
].reset_index(drop=True)

daily_dates = pd.DatetimeIndex(daily_market["Date"])

if daily_dates.has_duplicates:
    raise ValueError("Duplicate dates in portfolio timeline.")


def simulate_single_position(signal_column):

    # Each factor represents a portfolio return component.
    gross_factors = pd.Series(
        1.0,
        index=daily_dates
    )

    cost_factors = pd.Series(
        1.0,
        index=daily_dates
    )

    trades = []

    next_allowed_signal = first_signal

    for row in results.itertuples():

        signal_index = int(row.Signal_Index)
        signal = int(getattr(row, signal_column))

        if signal_index < next_allowed_signal:
            continue

        if signal != 1:
            continue

        entry_index = signal_index + 1
        exit_index = signal_index + 2

        entry_date = market.loc[entry_index, "Date"]
        exit_date = market.loc[exit_index, "Date"]

        entry_price = float(market.loc[entry_index, "Open"])
        exit_price = float(market.loc[exit_index, "Open"])

        gross_return = exit_price / entry_price - 1

        # Entry transaction cost.
        cost_factors.loc[entry_date] *= (
            1 - TRADING_COST
        )

        # Market return between entry and exit.
        gross_factors.loc[exit_date] *= (
            1 + gross_return
        )

        # Exit transaction cost.
        cost_factors.loc[exit_date] *= (
            1 - TRADING_COST
        )

        net_return = (
            (1 + gross_return)
            * (1 - TRADING_COST) ** 2
            - 1
        )

        trades.append({
            "Signal_Date": row.Date,
            "Entry_Date": entry_date,
            "Exit_Date": exit_date,
            "Entry_Price": entry_price,
            "Exit_Price": exit_price,
            "Probability_UP": (
                row.probability
                if signal_column == "position"
                else np.nan
            ),
            "Gross_Return": gross_return,
            "Net_Return": net_return
        })

        # Next signal can enter when this position exits.
        next_allowed_signal = signal_index + 1

    # Daily portfolio returns.
    portfolio_returns = (
        gross_factors * cost_factors - 1
    )

    return portfolio_returns, trades


# ==================================================
# 5. ALPHALENS STRATEGY
# ==================================================

alpha_returns, alpha_trades = simulate_single_position(
    "position"
)


# ==================================================
# 6. PREVIOUS DAY DIRECTION STRATEGY
# ==================================================

previous_returns, previous_trades = simulate_single_position(
    "previous_position"
)


# ==================================================
# 7. BUY AND HOLD BENCHMARK
# ==================================================

buy_hold_returns = pd.Series(
    0.0,
    index=daily_dates
)

open_prices = daily_market["Open"].to_numpy()

# Initial entry cost.
buy_hold_returns.iloc[0] = -TRADING_COST

# Open-to-open market returns.
buy_hold_returns.iloc[1:] = (
    open_prices[1:] / open_prices[:-1] - 1
)

# Final exit cost.
buy_hold_returns.iloc[-1] = (
    (1 + buy_hold_returns.iloc[-1])
    * (1 - TRADING_COST)
    - 1
)


# ==================================================
# 8. PORTFOLIO RETURNS
# ==================================================

portfolio = pd.DataFrame({
    "Date": daily_dates,
    "AlphaLens": alpha_returns.to_numpy(),
    "Buy & Hold": buy_hold_returns.to_numpy(),
    "Previous Day Direction": previous_returns.to_numpy(),
    "Always Cash": np.zeros(len(daily_dates))
})

if portfolio.isna().any().any():
    raise ValueError("Portfolio returns contain missing values.")

portfolio.to_csv(
    REPORT_DIR / "portfolio_daily_returns.csv",
    index=False
)


# ==================================================
# 9. PERFORMANCE METRICS
# ==================================================

def calculate_metrics(returns):

    returns = returns.astype(float)

    if not np.isfinite(returns).all():
        raise ValueError("Invalid returns detected.")

    if (returns <= -1).any():
        raise ValueError("Portfolio return cannot be -100% or lower.")

    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1

    annualized_return = (
        equity.iloc[-1] ** (252 / len(returns)) - 1
    )

    annualized_volatility = (
        returns.std(ddof=1) * np.sqrt(252)
    )

    daily_std = returns.std(ddof=1)

    sharpe = (
        returns.mean() / daily_std * np.sqrt(252)
        if daily_std > 0
        else np.nan
    )

    running_peak = np.maximum.accumulate(
        np.insert(equity.to_numpy(), 0, 1.0)
    )[1:]

    drawdown = (
        equity.to_numpy() / running_peak - 1
    )

    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min()
    }


strategies = [
    "AlphaLens",
    "Buy & Hold",
    "Previous Day Direction",
    "Always Cash"
]

comparison = pd.DataFrame({
    name: calculate_metrics(portfolio[name])
    for name in strategies
})

comparison.to_csv(
    REPORT_DIR / "backtest_comparison.csv"
)


# ==================================================
# 10. SAVE TRADE REPORTS
# ==================================================

results.to_csv(
    REPORT_DIR / "backtest_results.csv",
    index=False
)

pd.DataFrame(alpha_trades).to_csv(
    REPORT_DIR / "executed_trades.csv",
    index=False
)

pd.DataFrame(previous_trades).to_csv(
    REPORT_DIR / "previous_direction_trades.csv",
    index=False
)


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("ALPHALENS WALK-FORWARD BACKTEST")
print("=" * 55)

print("\nMODEL")
print("Model: Logistic Regression")
print("Threshold:", BUY_THRESHOLD)
print("Initial training ratio:", INITIAL_TRAIN_RATIO)
print("Retraining interval:", RETRAIN_INTERVAL)
print("Purge gap:", PURGE_GAP)
print("Transaction cost per side:", TRADING_COST)

print("\nBACKTEST PERIOD")
print("Start:", daily_dates[0].date())
print("End:", daily_dates[-1].date())

print("\nPERFORMANCE COMPARISON")
print(comparison.round(4))

print("\nTRADE SUMMARY")
print("AlphaLens executed trades:", len(alpha_trades))
print("Previous Direction trades:", len(previous_trades))

print("\nREPORTS SAVED")
print("portfolio_daily_returns.csv")
print("backtest_comparison.csv")
print("backtest_results.csv")
print("executed_trades.csv")
print("previous_direction_trades.csv")

print("\nBacktesting completed successfully!")
