import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json

from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AlphaLens | Quant Research",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

PREDICTION_PATH = ROOT / "reports/latest_prediction.csv"
BACKTEST_PATH = ROOT / "reports/backtest_results.csv"
PORTFOLIO_PATH = ROOT / "reports/portfolio_daily_returns.csv"
MODEL_PATH = ROOT / "reports/validation_model_comparison.csv"
STRATEGY_PATH = ROOT / "reports/backtest_comparison.csv"
METRICS_PATH = ROOT / "reports/final_test_metrics.csv"
METADATA_PATH = ROOT / "reports/model_metadata.json"
PRODUCTION_MODEL_PATH = ROOT / "models/production_model.joblib"


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_csv(path, index_col=None):
    return pd.read_csv(path, index_col=index_col)


@st.cache_data
def load_backtest():
    df = pd.read_csv(BACKTEST_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_portfolio():
    df = pd.read_csv(PORTFOLIO_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as file:
        return json.load(file)


@st.cache_resource
def load_production_model():
    return joblib.load(PRODUCTION_MODEL_PATH)


# --------------------------------------------------
# METRICS FROM EXISTING DAILY PORTFOLIO RETURNS
# --------------------------------------------------

def calculate_metrics(returns):

    returns = pd.Series(returns).astype(float)
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

    if returns.empty:
        return None

    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1

    annualized_return = (
        equity.iloc[-1] ** (252 / len(returns)) - 1
        if equity.iloc[-1] > 0 else -1
    )

    daily_std = returns.std()

    annualized_volatility = (
        daily_std * np.sqrt(252)
        if pd.notna(daily_std) else 0
    )

    sharpe = (
        returns.mean() / daily_std * np.sqrt(252)
        if daily_std > 0 else 0
    )

    peak = equity.cummax()
    drawdown = equity / peak - 1

    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min(),
        "Equity": equity,
        "Returns": returns,
        "Drawdown": drawdown
    }


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("AlphaLens")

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
    PORTFOLIO_PATH,
    MODEL_PATH,
    STRATEGY_PATH,
    METADATA_PATH,
    PRODUCTION_MODEL_PATH
]

missing = [
    str(path.relative_to(ROOT))
    for path in required_files
    if not path.exists()
]

if missing:

    st.error("Required project files are missing:")

    for file in missing:
        st.write(file)

    st.stop()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:

    backtest = load_backtest()
    portfolio = load_portfolio()
    models = load_csv(MODEL_PATH)
    final_comparison = load_csv(STRATEGY_PATH, index_col=0)
    metadata = load_metadata()

except Exception as error:

    st.error(f"Could not load project data: {error}")
    st.stop()


portfolio_columns = [
    "AlphaLens",
    "Buy & Hold",
    "Previous Day Direction",
    "Always Cash"
]

missing_columns = [
    col for col in portfolio_columns
    if col not in portfolio.columns
]

if missing_columns:

    st.error(
        f"Missing columns in portfolio_daily_returns.csv: "
        f"{missing_columns}"
    )

    st.stop()


# --------------------------------------------------
# LATEST PREDICTION
# --------------------------------------------------

st.header("Latest AlphaLens Prediction")

if PREDICTION_PATH.exists():

    prediction_df = load_csv(PREDICTION_PATH)

    if not prediction_df.empty:

        latest = prediction_df.iloc[-1]

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Ticker",
            latest["Ticker"]
        )

        p2.metric(
            "Prediction",
            latest["Prediction"]
        )

        p3.metric(
            "UP Probability",
            f"{latest['Probability_UP']:.2%}"
        )

        st.caption(
            f"Prediction date: {latest['Date']} | "
            f"Model: {latest['Model']} | "
            f"Model retrained: {latest['Model_Retrained']}"
        )

    else:

        st.warning("Latest prediction file is empty.")

else:

    st.warning("Latest prediction file not found.")


st.divider()


# --------------------------------------------------
# CALCULATE STRATEGY METRICS
# USING EXISTING NET DAILY RETURNS
# --------------------------------------------------

strategy_results = {}

for strategy in portfolio_columns:

    strategy_results[strategy] = calculate_metrics(
        portfolio[strategy]
    )


alpha_metrics = strategy_results["AlphaLens"]


# --------------------------------------------------
# RESEARCH OVERVIEW
# --------------------------------------------------

st.header("Research Overview")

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
    f"{alpha_metrics['Sharpe Ratio']:.3f}"
)

c4.metric(
    "Maximum Drawdown",
    f"{alpha_metrics['Maximum Drawdown']:.2%}"
)

st.caption(
    "Metrics use the existing daily portfolio returns, "
    "including the transaction-cost assumptions in the backtest."
)

st.divider()


# --------------------------------------------------
# EQUITY CURVE
# --------------------------------------------------

st.header("Strategy Performance")

equity_data = {
    "Date": portfolio["Date"]
}

for strategy in portfolio_columns:

    equity_data[strategy] = (
        strategy_results[strategy]["Equity"].values
    )

equity_df = pd.DataFrame(equity_data)

fig = px.line(
    equity_df,
    x="Date",
    y=portfolio_columns,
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
# STRATEGY COMPARISON
# --------------------------------------------------

st.header("Final Strategy Comparison")

comparison_display = final_comparison.copy()

comparison_display.index.name = "Metric"

st.dataframe(
    comparison_display.style.format({
        "AlphaLens": "{:.2%}",
        "Buy & Hold": "{:.2%}",
        "Previous Day Direction": "{:.2%}",
        "Always Cash": "{:.2%}"
    }),
    use_container_width=True
)


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

st.header("ML Model Comparison")

st.dataframe(
    models.style.format({
        col: "{:.3f}"
        for col in [
            "Validation_AUC",
            "Validation_F1",
            "Validation_Accuracy"
        ]
        if col in models.columns
    }),
    use_container_width=True
)

if "Validation_AUC" in models.columns:

    fig2 = px.bar(
        models,
        x="Model",
        y="Validation_AUC",
        color="Model",
        title="Validation ROC-AUC Comparison"
    )

    fig2.add_hline(
        y=0.5,
        line_dash="dash",
        annotation_text="Random Classifier Reference"
    )

    st.plotly_chart(fig2, use_container_width=True)


# --------------------------------------------------
# FINAL TEST METRICS
# --------------------------------------------------

st.header("Final Model Test Performance")

test_metrics = metadata.get("test_metrics", {})

if test_metrics:

    metric_columns = st.columns(len(test_metrics))

    for column, (name, value) in zip(
        metric_columns,
        test_metrics.items()
    ):

        column.metric(
            name,
            f"{value:.3f}"
        )

st.caption(
    f"Selected production model: {metadata['selected_model']} | "
    f"Selection metric: {metadata['selection_metric']} | "
    f"Production model refit on all data: "
    f"{metadata['production_model_refit_on_all_data']}"
)


# --------------------------------------------------
# HISTORICAL PREDICTION SIGNALS
# --------------------------------------------------

st.header("Historical Prediction Signals")

if "probability" in backtest.columns:

    threshold = st.slider(
        "Display signal threshold",
        min_value=0.50,
        max_value=0.90,
        value=0.55,
        step=0.01
    )

    signal_df = backtest.copy()

    signal_df["Signal"] = np.where(
        signal_df["probability"] >= threshold,
        "BUY",
        "HOLD"
    )

    fig3 = go.Figure()

    fig3.add_trace(
        go.Scatter(
            x=signal_df["Date"],
            y=signal_df["probability"],
            mode="lines",
            name="Upward Probability"
        )
    )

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

else:

    st.warning("Probability column not found in backtest results.")


# --------------------------------------------------
# RISK ANALYTICS
# --------------------------------------------------

st.header("Risk Analytics")

risk_data = pd.DataFrame({
    "Date": portfolio["Date"],
    "AlphaLens Drawdown": alpha_metrics["Drawdown"].values,
    "Buy & Hold Drawdown": (
        strategy_results["Buy & Hold"]["Drawdown"].values
    )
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
# LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

st.header("Feature Importance")

try:

    production_model = load_production_model()

    if metadata["selected_model"] == "Logistic Regression":

        logistic_model = production_model.named_steps["model"]

        feature_names = metadata["features"]

        coefficients = logistic_model.coef_[0]

        if len(feature_names) == len(coefficients):

            importance = pd.DataFrame({
                "Feature": feature_names,
                "Coefficient": coefficients,
                "Importance": np.abs(coefficients)
            }).sort_values(
                "Importance",
                ascending=False
            ).head(12)

            fig5 = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 12 Logistic Regression Features",
                hover_data=["Coefficient"]
            )

            st.plotly_chart(fig5, use_container_width=True)

            st.caption(
                "Importance is based on absolute Logistic Regression "
                "coefficients. Coefficients are learned from the "
                "standardized feature pipeline and do not establish causality."
            )

        else:

            st.warning(
                "Feature names do not match model coefficients."
            )

    else:

        st.info(
            "Feature importance visualization is currently configured "
            "for the Logistic Regression production model."
        )

except Exception as error:

    st.warning(f"Could not load feature importance: {error}")


# --------------------------------------------------
# DOWNLOAD RESEARCH DATA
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
    "Download Portfolio Returns",
    portfolio.to_csv(index=False),
    file_name="alphalens_portfolio_returns.csv",
    mime="text/csv"
)

d3.download_button(
    "Download Model Comparison",
    models.to_csv(index=False),
    file_name="alphalens_model_comparison.csv",
    mime="text/csv"
)


st.divider()

st.caption(
    "AlphaLens | Quantitative Research Project | "
    "Historical research only - not financial advice."
)
