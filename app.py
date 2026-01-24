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
# This prevents "Thread" crashes that cause white screens
# --------------------------------------------------
matplotlib.use("Agg")

# --------------------------------------------------
# Allow imports from src/
# --------------------------------------------------
sys.path.append(os.path.abspath("src"))

try:
    from prediction import forecast_prices
except ImportError:
    st.error("⚠️ Could not import 'forecast_prices' from 'src'.")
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
# Load Resources
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_processed_data():
    return pd.read_csv("data/processed_data.csv", index_col=0)

try:
    model = load_model()
    data = load_processed_data()
except Exception as e:
    st.error(f"System Error: {e}")
    st.stop()

# --------------------------------------------------
# Data Prep
# --------------------------------------------------
feature_columns = data.columns.drop("weekly_price")
latest_row = data.iloc[-1]
last_window = latest_row[feature_columns].values
latest_actual_price = latest_row["weekly_price"]

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")
    forecast_horizon = st.slider("Weeks to predict:", 1, 52, 12)
    st.divider()
    st.write("### Debug Mode")
    show_raw_table = st.checkbox("Show Raw Data Table", value=True)

# --------------------------------------------------
# Main Dashboard
# --------------------------------------------------
st.title("🛢️ Oil Price Forecasting System")
st.markdown(f"**Latest Known Price:** ${latest_actual_price:.2f}")

st.divider()

# We use Session State to hold data so the app doesn't crash on reload
if "predictions" not in st.session_state:
    st.session_state.predictions = None

# --------------------------------------------------
# The Calculation Engine
# --------------------------------------------------
if st.button("🚀 Generate Forecast", type="primary"):
    
    # 1. VISUAL FEEDBACK: Progress Bar
    # This helps us see exactly when it crashes
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.text("Initializing Model...")
        time.sleep(0.1)
        
        # 2. CALCULATION PHASE
        status_text.text(f"Running prediction for {forecast_horizon} weeks...")
        progress_bar.progress(30)
        
        # Run model
        raw_output = forecast_prices(
            model=model,
            last_window=last_window,
            steps=forecast_horizon
        )
        
        progress_bar.progress(70)
        status_text.text("Processing results...")

        # 3. SANITIZATION PHASE
        # Flatten and convert to pure Python floats immediately
        flat_output = np.array(raw_output).flatten()
        clean_predictions = []
        
        for i, val in enumerate(flat_output):
            try:
                # Convert to simple float
                f_val = float(val)
                # Replace Infinity/NaN with previous value or 0
                if not np.isfinite(f_val):
                    f_val = clean_predictions[-1] if clean_predictions else 0.0
                clean_predictions.append(f_val)
            except:
                clean_predictions.append(0.0)

        # Save to session state
        st.session_state.predictions = clean_predictions
        
        progress_bar.progress(100)
        time.sleep(0.5)
        progress_bar.empty()
        status_text.empty()

    except Exception as e:
        st.error(f"❌ CRASH REPORT: The calculation failed.")
        st.error(f"Error details: {e}")
        st.stop()

# --------------------------------------------------
# The Rendering Phase
# --------------------------------------------------
if st.session_state.predictions is not None:
    preds = st.session_state.predictions
    dates = [f"Week {i+1}" for i in range(len(preds))]
    
    # Create DataFrame
    df = pd.DataFrame({"Price": preds}, index=dates)

    # LAYOUT
    col_chart, col_stats = st.columns([3, 1])

    with col_chart:
        st.subheader("Price Forecast Trend")
        
        # SAFE PLOTTING: Matplotlib Agg
        try:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(dates, preds, color='#FF4B4B', linewidth=2.5, marker='o', markersize=4)
            ax.set_ylabel("Price ($)")
            ax.grid(True, linestyle='--', alpha=0.5)
            
            # Reduce X-ticks to prevent text overlapping crash
            if len(dates) > 10:
                ax.set_xticks(np.linspace(0, len(dates)-1, 10))
            
            st.pyplot(fig)
            
        except Exception as plot_error:
            st.warning("⚠️ Chart could not render (Data issue), showing table instead.")
            st.error(plot_error)

    with col_stats:
        st.subheader("Analysis")
        st.metric("Highest Prediction", f"${max(preds):.2f}")
        st.metric("Lowest Prediction", f"${min(preds):.2f}")
        
        if show_raw_table:
            with st.expander("View Raw Data", expanded=True):
                st.dataframe(df.style.format("${:.2f}"), height=300)





