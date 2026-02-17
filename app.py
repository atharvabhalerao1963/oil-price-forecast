# import streamlit as st
# import joblib
# import numpy as np
# import pandas as pd
# import sys
# import os

# # --------------------------------------------------
# # Allow imports from src/
# # --------------------------------------------------
# sys.path.append(os.path.abspath("src"))

# from prediction import forecast_prices

# # --------------------------------------------------
# # Streamlit App Config
# # --------------------------------------------------
# st.set_page_config(
#     page_title="Oil Price Forecasting System",
#     layout="centered"
# )

# st.title("🛢️ Oil Price Forecasting System")
# st.write(
#     "This application forecasts future oil prices using a machine learning model "
#     "trained on historical weekly data."
# )

# # --------------------------------------------------
# # Load trained model (cached)
# # --------------------------------------------------
# @st.cache_resource
# def load_model():
#     return joblib.load("model.pkl")

# model = load_model()

# # --------------------------------------------------
# # Load processed data (cached)
# # This data contains the EXACT features used in training
# # --------------------------------------------------
# @st.cache_data
# def load_processed_data():
#     return pd.read_csv("data/processed_data.csv", index_col=0)

# data = load_processed_data()

# # --------------------------------------------------
# # Prepare latest feature window
# # --------------------------------------------------
# # Remove target column to get feature columns
# feature_columns = data.columns.drop("weekly_price")

# # Take the most recent row (latest known data)
# latest_row = data.iloc[-1]

# # Extract features in correct order
# last_window = latest_row[feature_columns].values

# # --------------------------------------------------
# # User Input
# # --------------------------------------------------
# st.subheader("Forecast Settings")

# forecast_horizon = st.slider(
#     "Select number of weeks to forecast",
#     min_value=1,
#     max_value=52,
#     value=12
# )

# # --------------------------------------------------
# # Forecast Button
# # --------------------------------------------------
# if st.button("Generate Forecast"):
#     predictions = forecast_prices(
#         model=model,
#         last_window=last_window,
#         steps=forecast_horizon
#     )

#     st.subheader("Forecasted Oil Prices")
#     st.line_chart(predictions)

#     st.success("Forecast generated successfully.")


# ==============================================================
# OIL PRICE INTELLIGENCE SYSTEM
# Forecasting + Decision-Oriented Layer
# ==============================================================
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import sys
import os
import matplotlib
import matplotlib.pyplot as plt
import time

# --------------------------------------------------
# CRITICAL FIX: Force Matplotlib to non-interactive mode
# Prevents thread crashes in Streamlit Cloud
# --------------------------------------------------
matplotlib.use("Agg")

# --------------------------------------------------
# Allow imports from src/
# --------------------------------------------------
sys.path.append(os.path.abspath("src"))

try:
    from prediction import forecast_prices
    from decision import generate_decision
except ImportError:
    st.error("⚠️ Could not import required modules from 'src'.")
    st.stop()

# --------------------------------------------------
# Streamlit App Config
# --------------------------------------------------
st.set_page_config(
    page_title="Oil Price Intelligence",
    page_icon="🛢️",
    layout="wide"
)

# --------------------------------------------------
# Load Model & Data
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_processed_data():
    return pd.read_csv("data/processed_data.csv", index_col=0)

# --------------------------------------------------
# Load last retraining timestamp
# --------------------------------------------------
def get_last_retrain_time():
    if os.path.exists("retrain_log.txt"):
        with open("retrain_log.txt", "r") as f:
            lines = f.readlines()
            return lines[-1].strip() if lines else "No retraining record found."
    return "Model has not been retrained yet."

try:
    model = load_model()
    data = load_processed_data()
    last_retrain_time = get_last_retrain_time()
except Exception as e:
    st.error(f"System Error: {e}")
    st.stop()

# --------------------------------------------------
# Prepare Latest Feature Window
# --------------------------------------------------
feature_columns = data.columns.drop("weekly_price")
latest_row = data.iloc[-1]
last_window = latest_row[feature_columns].values

latest_actual_price = latest_row["weekly_price"]
latest_volatility = latest_row["rolling_std_52"]

# --------------------------------------------------
# Sidebar Configuration
# --------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")

    forecast_horizon = st.slider(
        "Weeks to predict:",
        min_value=1,
        max_value=52,
        value=12
    )

    show_raw_table = st.checkbox(
        "Show Raw Data Table",
        value=True
    )

    st.divider()

    # -------------------------------
    # Model Retraining Status
    # -------------------------------
    st.write("### 🔁 Model Status")
    st.caption(last_retrain_time)

# --------------------------------------------------
# Main Title
# --------------------------------------------------
st.title("🛢️ Oil Price Forecasting & Decision System")
st.markdown(f"### Latest Known Price: **${latest_actual_price:.2f}**")

st.divider()

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "predictions" not in st.session_state:
    st.session_state.predictions = None

# ==============================================================
# FORECASTING ENGINE
# ==============================================================

if st.button("🚀 Generate Forecast", type="primary"):

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("Initializing Model...")
        time.sleep(0.2)

        progress_bar.progress(25)
        status_text.text(f"Running prediction for {forecast_horizon} weeks...")

        raw_output = forecast_prices(
            model=model,
            last_window=last_window,
            steps=forecast_horizon
        )

        progress_bar.progress(60)
        status_text.text("Sanitizing output...")

        flat_output = np.array(raw_output).flatten()

        clean_predictions = []

        for val in flat_output:

            f_val = float(val)

            if not np.isfinite(f_val):

                if clean_predictions:
                    f_val = clean_predictions[-1]
                else:
                    f_val = latest_actual_price

            clean_predictions.append(f_val)

        st.session_state.predictions = clean_predictions

        progress_bar.progress(100)
        time.sleep(0.3)

        progress_bar.empty()
        status_text.empty()

    except Exception as e:

        st.error("❌ Forecasting failed.")
        st.error(str(e))
        st.stop()

# ==============================================================
# RENDER RESULTS
# ==============================================================

if st.session_state.predictions is not None:

    preds = st.session_state.predictions

    dates = [f"Week {i+1}" for i in range(len(preds))]

    df = pd.DataFrame(
        {"Forecasted Price": preds},
        index=dates
    )

    col_chart, col_stats = st.columns([3, 1])

    # ------------------ CHART ------------------

    with col_chart:

        st.subheader("📈 Forecast Trend")

        try:

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.plot(
                dates,
                preds,
                color='#FF4B4B',
                linewidth=2.5,
                marker='o'
            )

            ax.set_ylabel("Price ($)")
            ax.set_xlabel("Forecast Horizon")

            ax.grid(True, linestyle='--', alpha=0.5)

            if len(dates) > 10:
                tick_positions = np.linspace(
                    0,
                    len(dates) - 1,
                    10,
                    dtype=int
                )
                ax.set_xticks(tick_positions)
                ax.set_xticklabels(
                    [dates[i] for i in tick_positions],
                    rotation=45
                )

            st.pyplot(fig)

        except Exception as plot_error:

            st.warning("⚠️ Chart rendering issue.")
            st.error(plot_error)

    # ------------------ STATS + DECISION ------------------

    with col_stats:

        st.subheader("📊 Forecast Summary")

        st.metric(
            "Highest Prediction",
            f"${max(preds):.2f}"
        )

        st.metric(
            "Lowest Prediction",
            f"${min(preds):.2f}"
        )

        # ==================================================
        # DECISION SUPPORT SYSTEM
        # ==================================================

        decision, expected_change_pct, risk = generate_decision(

            current_price=latest_actual_price,

            forecasted_prices=preds,

            recent_volatility=latest_volatility
        )

        st.divider()

        st.subheader("🧠 Decision Support")

        st.metric(
            "Expected Change (%)",
            f"{expected_change_pct:.2f}%"
        )

        if decision == "BUY":

            st.success("Recommendation: BUY")

        elif decision == "WAIT":

            st.error("Recommendation: WAIT")

        else:

            st.warning("Recommendation: HOLD")

        st.write(f"⚠️ Risk Level: **{risk}**")

        # ------------------ RAW TABLE ------------------

        if show_raw_table:

            with st.expander("View Forecast Data"):

                st.dataframe(
                    df.style.format("${:.2f}"),
                    height=300
                )