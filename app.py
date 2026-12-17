
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AlphaLens | Quant Research",
    page_icon="📈",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

PREDICTION_PATH = ROOT / "reports/latest_prediction.csv"
BACKTEST_PATH = ROOT / "reports/backtest_results.csv"
MODEL_PATH = ROOT / "reports/model_comparison.csv"
STRATEGY_PATH = ROOT / "reports/final_strategy_comparison.csv"
FEATURE_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
XGB_PATH = ROOT / "models/xgboost.joblib"

TRANSACTION_COST = 0.001


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_backtest():
    df = pd.read_csv(BACKTEST_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_market_data():
    df = pd.read_csv(FEATURE_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def calculate_metrics(returns, positions):
    returns = np.asarray(returns, dtype=float)
    positions = np.asarray(positions, dtype=float)

    turnover = np.abs(np.diff(positions, prepend=0))

    strategy_returns = (
        positions * returns - turnover * TRANSACTION_COST
    )

    equity = np.cumprod(1 + strategy_returns)

    total_return = equity[-1] - 1

    annualized_return = (
        equity[-1] ** (252 / len(returns)) - 1
        if equity[-1] > 0 else -1
    )

    daily_std = np.std(strategy_returns, ddof=1)

    annualized_volatility = daily_std * np.sqrt(252)

    sharpe = (
        np.mean(strategy_returns) / daily_std * np.sqrt(252)
        if daily_std > 0 else 0
    )

    peak = np.maximum.accumulate(
        np.concatenate(([1.0], equity))
    )[1:]

    drawdown = equity / peak - 1

    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min(),
        "Equity": equity,
        "Returns": strategy_returns,
        "Drawdown": drawdown
    }


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📈 AlphaLens")
st.caption(
    "Machine Learning Based Quantitative Trading Research Platform"
)

st.markdown(
    "**Research Focus:** ML-based directional prediction, "
    "walk-forward backtesting and quantitative risk analysis."
)

st.divider()


# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

required_files = [
    BACKTEST_PATH,
    MODEL_PATH,
    STRATEGY_PATH,
    FEATURE_PATH
]

missing = [str(path) for path in required_files if not path.exists()]

if missing:
    st.error("Required project files are missing:")

    for file in missing:
        st.write(file)

    st.stop()


backtest = load_backtest()
models = load_csv(MODEL_PATH)
market = load_market_data()
final_comparison = load_csv(STRATEGY_PATH)


# --------------------------------------------------
# LATEST PREDICTION
# --------------------------------------------------

st.header("Latest AlphaLens Prediction")

if PREDICTION_PATH.exists():

    prediction_df = load_csv(PREDICTION_PATH)

    if not prediction_df.empty:

        latest_prediction = prediction_df.iloc[-1]

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Ticker",
            latest_prediction["Ticker"]
        )

        p2.metric(
            "Prediction",
            latest_prediction["Prediction"]
        )

        p3.metric(
            "UP Probability",
            f"{latest_prediction['Probability_UP']:.1%}"
        )

        st.caption(
            f"Prediction data date: {latest_prediction['Date']} | "
            f"Model: {latest_prediction['Model']} | "
            f"Model retrained: {latest_prediction['Model_Retrained']}"
        )

    else:
        st.warning("Latest prediction file is empty.")

else:
    st.warning(
        "No latest prediction found. "
        "Run src/daily_prediction.py first."
    )


st.divider()


# --------------------------------------------------
# STRATEGY RECONSTRUCTION
# --------------------------------------------------

# Align previous-day direction to actual walk-forward dates
market_close = market.set_index("Date")["Close"]

previous_direction = market_close.pct_change().shift(1)

backtest["previous_position"] = (
    backtest["Date"].map(previous_direction).fillna(0) > 0
).astype(int)

returns = backtest["future_return"].to_numpy()

strategies = {
    "AlphaLens": backtest["position"].to_numpy(),
    "Buy & Hold": np.ones(len(backtest)),
    "Previous Day Direction": backtest["previous_position"].to_numpy(),
    "Always Cash": np.zeros(len(backtest))
}

strategy_results = {}
equity_data = {"Date": backtest["Date"]}

for name, positions in strategies.items():

    metrics = calculate_metrics(returns, positions)
    strategy_results[name] = metrics

    equity_data[name] = metrics["Equity"]


# --------------------------------------------------
# RESEARCH OVERVIEW
# --------------------------------------------------

st.header("Research Overview")

alpha_metrics = strategy_results["AlphaLens"]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "AlphaLens Return",
    f"{alpha_metrics['Total Return']:.2%}"
)

c2.metric(
    "Annualized Volatility",
    f"{alpha_metrics['Annualized Volatility']:.2%}"
)

c3.metric(
    "Sharpe Ratio",
    f"{alpha_metrics['Sharpe Ratio']:.2f}"
)

c4.metric(
    "Maximum Drawdown",
    f"{alpha_metrics['Maximum Drawdown']:.2%}"
)

st.caption(
    "Metrics are calculated from the walk-forward test period. "
    "Transaction cost assumption: 0.10% per one-way position change."
)

st.divider()


# --------------------------------------------------
# EQUITY CURVE
# --------------------------------------------------

st.header("Strategy Performance")

equity_df = pd.DataFrame(equity_data)

fig = px.line(
    equity_df,
    x="Date",
    y=[
        "AlphaLens",
        "Buy & Hold",
        "Previous Day Direction",
        "Always Cash"
    ],
    title="Walk-Forward Equity Curve",
    labels={
        "value": "Portfolio Growth",
        "variable": "Strategy",
        "Date": "Date"
    }
)

fig.add_hline(
    y=1,
    line_dash="dash",
    annotation_text="Initial Capital"
)

fig.update_layout(
    hovermode="x unified",
    legend_title="Strategy"
)

st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# FINAL STRATEGY COMPARISON
# --------------------------------------------------

st.header("Final Strategy Comparison")

comparison_display = final_comparison.copy()

st.dataframe(
    comparison_display.style.format({
        "Total Return": "{:.2%}",
        "Annualized Return": "{:.2%}",
        "Annualized Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.3f}",
        "Maximum Drawdown": "{:.2%}"
    }),
    use_container_width=True
)

st.caption(
    "All four strategies use the same walk-forward observation dates "
    "and the same assumed transaction cost."
)


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

st.header("ML Model Comparison")

st.dataframe(
    models.style.format({
        col: "{:.3f}"
        for col in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC"
        ]
        if col in models.columns
    }),
    use_container_width=True
)

if "ROC_AUC" in models.columns:

    fig2 = px.bar(
        models,
        x="Model",
        y="ROC_AUC",
        color="Model",
        title="Model ROC-AUC Comparison"
    )

    fig2.add_hline(
        y=0.5,
        line_dash="dash",
        annotation_text="Random Classifier Reference"
    )

    st.plotly_chart(fig2, use_container_width=True)


# --------------------------------------------------
# HISTORICAL SIGNAL ANALYSIS
# --------------------------------------------------

st.header("Historical Prediction Signals")

threshold = st.slider(
    "Display signal threshold",
    min_value=0.50,
    max_value=0.90,
    value=0.55,
    step=0.01
)

st.caption(
    "This threshold filters displayed historical signals only. "
    "It does not retrain the model or rerun the backtest."
)

signal_df = backtest.copy()

signal_df["Signal"] = np.where(
    signal_df["probability"] >= threshold,
    "BUY",
    "HOLD"
)

fig3 = go.Figure()

fig3.add_trace(go.Scatter(
    x=signal_df["Date"],
    y=signal_df["probability"],
    mode="lines",
    name="Upward Probability"
))

fig3.add_hline(
    y=threshold,
    line_dash="dash",
    annotation_text="Display Threshold"
)

fig3.update_layout(
    title="Historical Model Prediction Probability",
    yaxis_title="UP Probability",
    xaxis_title="Date",
    yaxis_range=[0, 1]
)

st.plotly_chart(fig3, use_container_width=True)

latest_historical = signal_df.iloc[-1]

s1, s2 = st.columns(2)

s1.metric(
    "Latest Historical Signal",
    latest_historical["Signal"]
)

s2.metric(
    "Historical UP Probability",
    f"{latest_historical['probability']:.2%}"
)

st.caption(
    f"Latest historical backtest observation: "
    f"{latest_historical['Date'].date()}. "
    "This is not the same as the latest daily prediction."
)


# --------------------------------------------------
# RISK ANALYTICS
# --------------------------------------------------

st.header("Risk Analytics")

risk_data = pd.DataFrame({
    "Date": backtest["Date"],
    "AlphaLens Drawdown": alpha_metrics["Drawdown"],
    "Buy & Hold Drawdown": strategy_results["Buy & Hold"]["Drawdown"]
})

fig4 = px.area(
    risk_data,
    x="Date",
    y=["AlphaLens Drawdown", "Buy & Hold Drawdown"],
    title="Drawdown Comparison"
)

st.plotly_chart(fig4, use_container_width=True)


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

st.header("Feature Importance")

if XGB_PATH.exists():

    try:
        pipeline = joblib.load(XGB_PATH)
        xgb_model = pipeline.named_steps["model"]

        if hasattr(pipeline, "feature_names_in_"):
            feature_columns = list(pipeline.feature_names_in_)

        elif hasattr(xgb_model, "feature_names_in_"):
            feature_columns = list(xgb_model.feature_names_in_)

        else:
            excluded = ["Date", "target", "future_return"]
            feature_columns = [
                col for col in market.columns
                if col not in excluded
            ]

        importances = xgb_model.feature_importances_

        if len(feature_columns) == len(importances):

            importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": importances
            }).sort_values(
                "Importance",
                ascending=False
            ).head(12)

            fig5 = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 12 XGBoost Features"
            )

            st.plotly_chart(fig5, use_container_width=True)

        else:
            st.warning(
                "Feature names do not match the trained model. "
                "Feature importance chart skipped."
            )

    except Exception as error:
        st.warning(f"Could not load feature importance: {error}")

else:
    st.info("XGBoost model file not found.")


# --------------------------------------------------
# RESEARCH LIMITATIONS
# --------------------------------------------------

st.header("Research Limitations")

st.markdown("""
- Current research focuses on a single stock: RELIANCE.NS.
- Historical predictive performance is weak and does not establish a reliable predictive edge.
- Transaction costs are assumed at 0.10% per one-way position change.
- Slippage, market impact, taxes and liquidity constraints are not fully modeled.
- Walk-forward results are historical simulations, not live trading results.
- The current strategy has not demonstrated positive risk-adjusted returns.
""")

st.info(
    "Research conclusion: AlphaLens showed lower historical volatility "
    "and maximum drawdown than Buy & Hold in the evaluated period, "
    "but did not outperform it in total return or Sharpe ratio."
)


# --------------------------------------------------
# DOWNLOAD REPORTS
# --------------------------------------------------

st.header("Download Research Data")

d1, d2, d3 = st.columns(3)

d1.download_button(
    "Download Backtest Results",
    backtest.to_csv(index=False),
    file_name="alphalens_backtest_results.csv",
    mime="text/csv"
)

d2.download_button(
    "Download Model Comparison",
    models.to_csv(index=False),
    file_name="alphalens_model_comparison.csv",
    mime="text/csv"
)

d3.download_button(
    "Download Strategy Comparison",
    final_comparison.to_csv(index=False),
    file_name="alphalens_strategy_comparison.csv",
    mime="text/csv"
)


st.divider()

st.caption(
    "AlphaLens | Quantitative Research Project | "
    "Historical research only — not financial advice."
)
