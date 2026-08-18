import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# -------------------------------------------------------------
# Page Configuration & Styling
# -------------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Time-Series Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar controls
st.sidebar.title("⚙️ App Settings")

# Theme Toggle
theme_mode = st.sidebar.radio("🌓 Select Theme", ["Dark Mode", "Light Mode"], index=0)

# Apply Theme-specific CSS styling
if theme_mode == "Dark Mode":
    bg_color = "#0e1117"
    card_bg = "#1a1c24"
    text_color = "#ffffff"
    subtext_color = "#9aa0a6"
    plotly_template = "plotly_dark"
    plot_line_color = "#00d2ff"
    forecast_line_color = "#ff4b4b"
else:
    bg_color = "#f8f9fa"
    card_bg = "#ffffff"
    text_color = "#212529"
    subtext_color = "#6c757d"
    plotly_template = "plotly_white"
    plot_line_color = "#0d6efd"
    forecast_line_color = "#dc3545"

st.markdown(f"""
    <style>
        .stApp {{
            background-color: {bg_color};
            color: {text_color};
        }}
        .metric-card {{
            background-color: {card_bg};
            border-radius: 8px;
            padding: 15px;
            border: 1px solid rgba(128, 128, 128, 0.2);
            margin-bottom: 15px;
        }}
        .nav-header {{
            background-color: {card_bg};
            padding: 12px 20px;
            border-radius: 8px;
            border: 1px solid rgba(128, 128, 128, 0.2);
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Navigation Bar & Data Configuration
# -------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("📌 Navigation")
nav_page = st.sidebar.radio(
    "Go to",
    ["📊 Dashboard & Data Overview", "🔮 Model Forecasting", "⚡ Auto ARIMA Tuning"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Data Inputs")
ticker = st.sidebar.text_input("Ticker Symbol", value="AAPL")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2018-01-01"))

# Top Navbar display
st.markdown(f"""
    <div class="nav-header">
        <h3 style="margin: 0; color: {text_color};">📈 Time-Series Analytics: <b>{ticker}</b></h3>
        <span style="color: {subtext_color}; font-size: 0.9rem;">View: {nav_page} | Mode: {theme_mode}</span>
    </div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Data Loader (Cached)
# -------------------------------------------------------------
@st.cache_data
def load_data(symbol, start):
    data = yf.download(symbol, start=start, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data["Range"] = data["High"] - data["Low"]
    monthly = data[["Close", "Volume", "Range"]].resample("MS").mean().dropna()
    return data, monthly

with st.spinner("Fetching market data..."):
    daily_data, monthly_data = load_data(ticker, start_date)

if monthly_data.empty:
    st.error("No data found for the selected ticker and date range.")
    st.stop()

series = monthly_data["Close"]

# -------------------------------------------------------------
# Page 1: Dashboard & Data Overview
# -------------------------------------------------------------
if nav_page == "📊 Dashboard & Data Overview":
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h4>Latest Monthly Close</h4><h2>${series.iloc[-1]:.2f}</h2></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h4>Mean Monthly Price</h4><h2>${series.mean():.2f}</h2></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h4>Total Data Points</h4><h2>{len(series)} Months</h2></div>', unsafe_allow_html=True)

    st.subheader("Historical Monthly Average Closing Price")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values,
        mode="lines+markers",
        name="Close Price",
        line=dict(color=plot_line_color, width=2)
    ))
    fig.update_layout(
        template=plotly_template,
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("🔍 View Raw Monthly Data"):
        st.dataframe(monthly_data, use_container_width=True)

# -------------------------------------------------------------
# Page 2: Model Forecasting
# -------------------------------------------------------------
elif nav_page == "🔮 Model Forecasting":
    st.subheader("Time-Series Forecast Engine")
    
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        model_choice = st.selectbox(
            "Select Forecasting Algorithm",
            ["AutoReg (AR)", "Moving Average (MA)", "ARMA", "ARIMA", "SARIMAX (Seasonal)", "ARIMAX (with Exogenous Features)"]
        )
    with col_ctrl2:
        forecast_steps = st.slider("Forecast Horizon (Months)", min_value=1, max_value=24, value=6)

    forecast_values = None
    aic_val = None

    if st.button("Run Forecast", type="primary"):
        with st.spinner("Fitting model and generating projections..."):
            try:
                if model_choice == "AutoReg (AR)":
                    ar_model = AutoReg(series, lags=1).fit()
                    forecast_values = ar_model.forecast(steps=forecast_steps)
                    aic_val = ar_model.aic

                elif model_choice == "Moving Average (MA)":
                    ma_model = ARIMA(series, order=(0, 0, 3)).fit()
                    forecast_values = ma_model.forecast(steps=forecast_steps)
                    aic_val = ma_model.aic

                elif model_choice == "ARMA":
                    arma_model = ARIMA(series, order=(1, 0, 1)).fit()
                    forecast_values = arma_model.forecast(steps=forecast_steps)
                    aic_val = arma_model.aic

                elif model_choice == "ARIMA":
                    arima_model = ARIMA(series, order=(2, 1, 2)).fit()
                    forecast_values = arima_model.forecast(steps=forecast_steps)
                    aic_val = arima_model.aic

                elif model_choice == "SARIMAX (Seasonal)":
                    sarimax_model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
                    forecast_values = sarimax_model.forecast(steps=forecast_steps)
                    aic_val = sarimax_model.aic

                elif model_choice == "ARIMAX (with Exogenous Features)":
                    exog_train = monthly_data[["Volume", "Range"]]
                    arimax_model = SARIMAX(series, exog=exog_train, order=(1, 1, 1)).fit(disp=False)
                    
                    # Assume recent average levels for future exogenous variables
                    last_exog = exog_train.iloc[-1]
                    future_exog = pd.DataFrame({
                        "Volume": [last_exog["Volume"]] * forecast_steps,
                        "Range": [last_exog["Range"]] * forecast_steps
                    })
                    forecast_values = arimax_model.forecast(steps=forecast_steps, exog=future_exog)
                    aic_val = arimax_model.aic

            except Exception as e:
                st.error(f"Fitting error: {e}")

        if forecast_values is not None:
            future_dates = pd.date_range(
                start=series.index[-1] + pd.DateOffset(months=1),
                periods=forecast_steps,
                freq="MS"
            )
            forecast_series = pd.Series(forecast_values.values, index=future_dates)

            if aic_val is not None:
                st.info(f"**Model AIC:** `{aic_val:.2f}`")

            # Chart comparison
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=series.index, y=series.values,
                mode="lines+markers",
                name="Actual",
                line=dict(color=plot_line_color, width=2)
            ))
            fig.add_trace(go.Scatter(
                x=forecast_series.index, y=forecast_series.values,
                mode="lines+markers",
                name="Forecast",
                line=dict(color=forecast_line_color, width=2, dash="dash")
            ))
            fig.update_layout(
                template=plotly_template,
                title=f"{model_choice} Prediction for {ticker}",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)

            st.write("📋 **Forecast Projections**")
            forecast_table = pd.DataFrame({
                "Date": forecast_series.index.strftime("%Y-%m-%d"),
                "Predicted Close Price": np.round(forecast_series.values, 2)
            })
            st.dataframe(forecast_table, use_container_width=True)

# -------------------------------------------------------------
# Page 3: Auto ARIMA Tuning
# -------------------------------------------------------------
elif nav_page == "⚡ Auto ARIMA Tuning":
    st.subheader("Grid Search Parameter Optimization (p, d, q)")
    st.write("Searches for parameter combinations minimizing the Akaike Information Criterion (AIC).")

    if st.button("Run Grid Search", type="primary"):
        aic_records = []
        progress_bar = st.progress(0)
        total_runs = 4 * 2 * 4
        counter = 0

        for p in range(4):
            for d in range(2):
                for q in range(4):
                    try:
                        temp_model = ARIMA(series, order=(p, d, q)).fit()
                        aic_records.append({"p": p, "d": d, "q": q, "Order": f"({p}, {d}, {q})", "AIC": temp_model.aic})
                    except:
                        continue
                    counter += 1
                    progress_bar.progress(counter / total_runs)

        grid_df = pd.DataFrame(aic_records).sort_values(by="AIC").reset_index(drop=True)
        st.success(f"Best Order Found: **{grid_df.iloc[0]['Order']}** with AIC: **{grid_df.iloc[0]['AIC']:.2f}**")
        st.dataframe(grid_df, use_container_width=True)