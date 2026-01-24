# # import streamlit as st
# # import joblib
# # import numpy as np
# # import pandas as pd
# # import sys
# # import os

# # # --------------------------------------------------
# # # Allow imports from src/
# # # --------------------------------------------------
# # sys.path.append(os.path.abspath("src"))

# # from prediction import forecast_prices

# # # --------------------------------------------------
# # # Streamlit App Config
# # # --------------------------------------------------
# # st.set_page_config(
# #     page_title="Oil Price Forecasting System",
# #     layout="centered"
# # )

# # st.title("🛢️ Oil Price Forecasting System")
# # st.write(
# #     "This application forecasts future oil prices using a machine learning model "
# #     "trained on historical weekly data."
# # )

# # # --------------------------------------------------
# # # Load trained model (cached)
# # # --------------------------------------------------
# # @st.cache_resource
# # def load_model():
# #     return joblib.load("model.pkl")

# # model = load_model()

# # # --------------------------------------------------
# # # Load processed data (cached)
# # # This data contains the EXACT features used in training
# # # --------------------------------------------------
# # @st.cache_data
# # def load_processed_data():
# #     return pd.read_csv("data/processed_data.csv", index_col=0)

# # data = load_processed_data()

# # # --------------------------------------------------
# # # Prepare latest feature window
# # # --------------------------------------------------
# # # Remove target column to get feature columns
# # feature_columns = data.columns.drop("weekly_price")

# # # Take the most recent row (latest known data)
# # latest_row = data.iloc[-1]

# # # Extract features in correct order
# # last_window = latest_row[feature_columns].values

# # # --------------------------------------------------
# # # User Input
# # # --------------------------------------------------
# # st.subheader("Forecast Settings")

# # forecast_horizon = st.slider(
# #     "Select number of weeks to forecast",
# #     min_value=1,
# #     max_value=52,
# #     value=12
# # )

# # # --------------------------------------------------
# # # Forecast Button
# # # --------------------------------------------------
# # if st.button("Generate Forecast"):
# #     predictions = forecast_prices(
# #         model=model,
# #         last_window=last_window,
# #         steps=forecast_horizon
# #     )

# #     st.subheader("Forecasted Oil Prices")
# #     st.line_chart(predictions)

# #     st.success("Forecast generated successfully.")





# import streamlit as st
# import joblib
# import numpy as np
# import pandas as pd
# import sys
# import os
# import matplotlib
# import matplotlib.pyplot as plt
# import time

# # --------------------------------------------------
# # CRITICAL FIX: Force Matplotlib to non-interactive mode
# # This prevents "Thread" crashes that cause white screens
# # --------------------------------------------------
# matplotlib.use("Agg")

# # --------------------------------------------------
# # Allow imports from src/
# # --------------------------------------------------
# sys.path.append(os.path.abspath("src"))

# try:
#     from prediction import forecast_prices
# except ImportError:
#     st.error("⚠️ Could not import 'forecast_prices' from 'src'.")
#     st.stop()

# # --------------------------------------------------
# # Streamlit App Config
# # --------------------------------------------------
# st.set_page_config(
#     page_title="Oil Price Intelligence",
#     page_icon="🛢️",
#     layout="wide"
# )

# # --------------------------------------------------
# # Load Resources
# # --------------------------------------------------
# @st.cache_resource
# def load_model():
#     return joblib.load("model.pkl")

# @st.cache_data
# def load_processed_data():
#     return pd.read_csv("data/processed_data.csv", index_col=0)

# try:
#     model = load_model()
#     data = load_processed_data()
# except Exception as e:
#     st.error(f"System Error: {e}")
#     st.stop()

# # --------------------------------------------------
# # Data Prep
# # --------------------------------------------------
# feature_columns = data.columns.drop("weekly_price")
# latest_row = data.iloc[-1]
# last_window = latest_row[feature_columns].values
# latest_actual_price = latest_row["weekly_price"]

# # --------------------------------------------------
# # Sidebar
# # --------------------------------------------------
# with st.sidebar:
#     st.title("⚙️ Configuration")
#     forecast_horizon = st.slider("Weeks to predict:", 1, 52, 12)
#     st.divider()
#     st.write("### Debug Mode")
#     show_raw_table = st.checkbox("Show Raw Data Table", value=True)

# # --------------------------------------------------
# # Main Dashboard
# # --------------------------------------------------
# st.title("🛢️ Oil Price Forecasting System")
# st.markdown(f"**Latest Known Price:** ${latest_actual_price:.2f}")

# st.divider()

# # We use Session State to hold data so the app doesn't crash on reload
# if "predictions" not in st.session_state:
#     st.session_state.predictions = None

# # --------------------------------------------------
# # The Calculation Engine
# # --------------------------------------------------
# if st.button("🚀 Generate Forecast", type="primary"):
    
#     # 1. VISUAL FEEDBACK: Progress Bar
#     # This helps us see exactly when it crashes
#     progress_bar = st.progress(0)
#     status_text = st.empty()
    
#     try:
#         status_text.text("Initializing Model...")
#         time.sleep(0.1)
        
#         # 2. CALCULATION PHASE
#         status_text.text(f"Running prediction for {forecast_horizon} weeks...")
#         progress_bar.progress(30)
        
#         # Run model
#         raw_output = forecast_prices(
#             model=model,
#             last_window=last_window,
#             steps=forecast_horizon
#         )
        
#         progress_bar.progress(70)
#         status_text.text("Processing results...")

#         # 3. SANITIZATION PHASE
#         # Flatten and convert to pure Python floats immediately
#         flat_output = np.array(raw_output).flatten()
#         clean_predictions = []
        
#         for i, val in enumerate(flat_output):
#             try:
#                 # Convert to simple float
#                 f_val = float(val)
#                 # Replace Infinity/NaN with previous value or 0
#                 if not np.isfinite(f_val):
#                     f_val = clean_predictions[-1] if clean_predictions else 0.0
#                 clean_predictions.append(f_val)
#             except:
#                 clean_predictions.append(0.0)

#         # Save to session state
#         st.session_state.predictions = clean_predictions
        
#         progress_bar.progress(100)
#         time.sleep(0.5)
#         progress_bar.empty()
#         status_text.empty()

#     except Exception as e:
#         st.error(f"❌ CRASH REPORT: The calculation failed.")
#         st.error(f"Error details: {e}")
#         st.stop()

# # --------------------------------------------------
# # The Rendering Phase
# # --------------------------------------------------
# if st.session_state.predictions is not None:
#     preds = st.session_state.predictions
#     dates = [f"Week {i+1}" for i in range(len(preds))]
    
#     # Create DataFrame
#     df = pd.DataFrame({"Price": preds}, index=dates)

#     # LAYOUT
#     col_chart, col_stats = st.columns([3, 1])

#     with col_chart:
#         st.subheader("Price Forecast Trend")
        
#         # SAFE PLOTTING: Matplotlib Agg
#         try:
#             fig, ax = plt.subplots(figsize=(10, 5))
#             ax.plot(dates, preds, color='#FF4B4B', linewidth=2.5, marker='o', markersize=4)
#             ax.set_ylabel("Price ($)")
#             ax.grid(True, linestyle='--', alpha=0.5)
            
#             # Reduce X-ticks to prevent text overlapping crash
#             if len(dates) > 10:
#                 ax.set_xticks(np.linspace(0, len(dates)-1, 10))
            
#             st.pyplot(fig)
            
#         except Exception as plot_error:
#             st.warning("⚠️ Chart could not render (Data issue), showing table instead.")
#             st.error(plot_error)

#     with col_stats:
#         st.subheader("Analysis")
#         st.metric("Highest Prediction", f"${max(preds):.2f}")
#         st.metric("Lowest Prediction", f"${min(preds):.2f}")
        
#         if show_raw_table:
#             with st.expander("View Raw Data", expanded=True):
#                 st.dataframe(df.style.format("${:.2f}"), height=300)



# #  editing today 24 jan


import streamlit as st
import joblib
import numpy as np
import pandas as pd
import sys
import os
import matplotlib
import matplotlib.pyplot as plt
import time
from datetime import datetime, timedelta

# --------------------------------------------------
# CRITICAL FIX: Force Matplotlib to non-interactive mode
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
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Oil Price Intelligence Platform",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Custom CSS for Professional Styling
# --------------------------------------------------
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }
    
    /* Card-like containers */
    .stApp > header {
        background-color: transparent;
    }
    
    /* Custom metric cards */
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
    }
    
    /* Title styling */
    h1 {
        color: #ffffff;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    h2, h3 {
        color: #ffffff;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(255, 255, 255, 0.95);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.5), transparent);
        margin: 30px 0;
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load Resources with Error Handling
# --------------------------------------------------
@st.cache_resource
def load_model():
    try:
        return joblib.load("model.pkl")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

@st.cache_data
def load_processed_data():
    try:
        return pd.read_csv("data/processed_data.csv", index_col=0)
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        return None

model = load_model()
data = load_processed_data()

if model is None or data is None:
    st.stop()

# --------------------------------------------------
# Data Preparation
# --------------------------------------------------
feature_columns = data.columns.drop("weekly_price")
latest_row = data.iloc[-1]
last_window = latest_row[feature_columns].values
latest_actual_price = latest_row["weekly_price"]

# Calculate statistics from historical data
historical_prices = data["weekly_price"].values
avg_price = np.mean(historical_prices)
volatility = np.std(historical_prices)
price_change = latest_actual_price - historical_prices[-2] if len(historical_prices) > 1 else 0

# --------------------------------------------------
# Sidebar Configuration
# --------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Forecast Configuration")
    
    forecast_horizon = st.slider(
        "Forecast Horizon (Weeks)",
        min_value=1,
        max_value=52,
        value=12,
        help="Select how many weeks ahead to forecast"
    )
    
    st.divider()
    
    st.markdown("### 📊 Display Options")
    show_confidence = st.checkbox("Show Confidence Bands", value=True)
    show_historical = st.checkbox("Include Historical Data", value=True)
    show_stats = st.checkbox("Show Statistical Analysis", value=True)
    
    st.divider()
    
    st.markdown("### 📈 Historical Overview")
    st.metric("Average Price", f"${avg_price:.2f}")
    st.metric("Volatility (σ)", f"${volatility:.2f}")
    st.metric("Data Points", len(historical_prices))
    
    st.divider()
    
    st.markdown("### ℹ️ About")
    st.info(
        "This platform uses advanced machine learning algorithms "
        "to forecast oil prices based on historical trends and patterns."
    )

# --------------------------------------------------
# Initialize Session State
# --------------------------------------------------
if "predictions" not in st.session_state:
    st.session_state.predictions = None
if "forecast_generated" not in st.session_state:
    st.session_state.forecast_generated = False

# --------------------------------------------------
# Header Section
# --------------------------------------------------
col_header1, col_header2, col_header3 = st.columns([2, 1, 1])

with col_header1:
    st.title("🛢️ Oil Price Intelligence Platform")
    st.markdown("*Advanced ML-Driven Price Forecasting*")

with col_header2:
    st.markdown("<div style='text-align: right;'>", unsafe_allow_html=True)
    current_date = datetime.now().strftime("%B %d, %Y")
    st.markdown(f"**📅 {current_date}**")
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# --------------------------------------------------
# Current Market Status
# --------------------------------------------------
st.markdown("### 📊 Current Market Status")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Latest Price",
        f"${latest_actual_price:.2f}",
        delta=f"{price_change:+.2f}",
        delta_color="normal"
    )

with col2:
    percent_change = (price_change / historical_prices[-2] * 100) if len(historical_prices) > 1 and historical_prices[-2] != 0 else 0
    st.metric(
        "Weekly Change",
        f"{percent_change:.2f}%",
        delta=f"${price_change:.2f}",
        delta_color="normal"
    )

with col3:
    st.metric(
        "52-Week High",
        f"${np.max(historical_prices[-52:]):.2f}",
        delta=None
    )

with col4:
    st.metric(
        "52-Week Low",
        f"${np.min(historical_prices[-52:]):.2f}",
        delta=None
    )

st.divider()

# --------------------------------------------------
# Forecast Generation Section
# --------------------------------------------------
st.markdown("### 🔮 Generate Forecast")

col_button, col_info = st.columns([1, 3])

with col_button:
    generate_btn = st.button("🚀 Run Forecast", type="primary", use_container_width=True)

with col_info:
    if not st.session_state.forecast_generated:
        st.info(f"Click to generate a {forecast_horizon}-week price forecast")
    else:
        st.success(f"Forecast ready • {forecast_horizon} weeks ahead")

# --------------------------------------------------
# Forecast Calculation
# --------------------------------------------------
if generate_btn:
    progress_container = st.container()
    
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("🔄 Initializing forecasting model...")
            progress_bar.progress(20)
            time.sleep(0.3)
            
            status_text.text(f"🧠 Running predictions for {forecast_horizon} weeks...")
            progress_bar.progress(50)
            
            raw_output = forecast_prices(
                model=model,
                last_window=last_window,
                steps=forecast_horizon
            )
            
            progress_bar.progress(75)
            status_text.text("📊 Processing and validating results...")
            
            # Sanitize predictions
            flat_output = np.array(raw_output).flatten()
            clean_predictions = []
            
            for val in flat_output:
                try:
                    f_val = float(val)
                    if not np.isfinite(f_val):
                        f_val = clean_predictions[-1] if clean_predictions else latest_actual_price
                    clean_predictions.append(f_val)
                except:
                    clean_predictions.append(latest_actual_price)
            
            st.session_state.predictions = clean_predictions
            st.session_state.forecast_generated = True
            
            progress_bar.progress(100)
            status_text.text("✅ Forecast complete!")
            time.sleep(0.5)
            
            progress_bar.empty()
            status_text.empty()
            
        except Exception as e:
            st.error(f"❌ Forecast generation failed: {e}")
            st.session_state.forecast_generated = False

# --------------------------------------------------
# Results Visualization
# --------------------------------------------------
if st.session_state.predictions is not None and st.session_state.forecast_generated:
    st.divider()
    st.markdown("### 📈 Forecast Results")
    
    preds = st.session_state.predictions
    
    # Create date range for forecast
    start_date = datetime.now()
    forecast_dates = [start_date + timedelta(weeks=i) for i in range(len(preds))]
    forecast_labels = [d.strftime("%b %d") for d in forecast_dates]
    
    # Create DataFrame
    df_forecast = pd.DataFrame({
        "Week": range(1, len(preds) + 1),
        "Date": forecast_labels,
        "Predicted Price": preds
    })
    
    # Calculate confidence bands (simple volatility-based)
    confidence_upper = [p + volatility for p in preds]
    confidence_lower = [max(0, p - volatility) for p in preds]
    
    # Main chart
    col_chart, col_summary = st.columns([3, 1])
    
    with col_chart:
        fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
        
        # Plot historical if selected
        if show_historical and len(historical_prices) > 0:
            historical_weeks = range(-min(52, len(historical_prices)), 0)
            recent_historical = historical_prices[-min(52, len(historical_prices)):]
            ax.plot(historical_weeks, recent_historical, 
                   color='#95a5a6', linewidth=2, label='Historical', alpha=0.7)
        
        # Plot forecast
        forecast_weeks = range(len(preds))
        ax.plot(forecast_weeks, preds, 
               color='#e74c3c', linewidth=3, marker='o', 
               markersize=5, label='Forecast', zorder=5)
        
        # Confidence bands
        if show_confidence:
            ax.fill_between(forecast_weeks, confidence_lower, confidence_upper,
                          alpha=0.2, color='#e74c3c', label='Confidence Band')
        
        ax.set_xlabel('Weeks', fontsize=12, fontweight='bold')
        ax.set_ylabel('Price ($)', fontsize=12, fontweight='bold')
        ax.set_title('Oil Price Forecast', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.legend(loc='best', framealpha=0.9)
        
        # Styling
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col_summary:
        st.markdown("#### 📊 Forecast Summary")
        
        max_price = max(preds)
        min_price = min(preds)
        avg_forecast = np.mean(preds)
        trend = "Upward 📈" if preds[-1] > preds[0] else "Downward 📉"
        
        st.metric("Maximum", f"${max_price:.2f}")
        st.metric("Minimum", f"${min_price:.2f}")
        st.metric("Average", f"${avg_forecast:.2f}")
        st.metric("Trend", trend)
        
        price_range = max_price - min_price
        st.metric("Range", f"${price_range:.2f}")
    
    # Statistical Analysis
    if show_stats:
        st.divider()
        st.markdown("### 🔍 Statistical Analysis")
        
        col_stat1, col_stat2, col_stat3 = st.columns(3)
        
        with col_stat1:
            st.markdown("**Forecast Statistics**")
            st.write(f"• Mean: ${np.mean(preds):.2f}")
            st.write(f"• Median: ${np.median(preds):.2f}")
            st.write(f"• Std Dev: ${np.std(preds):.2f}")
        
        with col_stat2:
            st.markdown("**Price Movement**")
            total_change = preds[-1] - latest_actual_price
            total_change_pct = (total_change / latest_actual_price * 100)
            st.write(f"• Total Change: ${total_change:+.2f}")
            st.write(f"• Percentage: {total_change_pct:+.2f}%")
            st.write(f"• Volatility: ${volatility:.2f}")
        
        with col_stat3:
            st.markdown("**Trend Analysis**")
            # Calculate week-over-week changes
            changes = [preds[i] - preds[i-1] for i in range(1, len(preds))]
            positive_weeks = sum(1 for c in changes if c > 0)
            st.write(f"• Positive Weeks: {positive_weeks}/{len(changes)}")
            st.write(f"• Avg Change: ${np.mean(changes):.2f}")
            st.write(f"• Max Jump: ${max(changes):.2f}")
    
    # Data Table
    st.divider()
    st.markdown("### 📋 Detailed Forecast Data")
    
    # Style the dataframe
    styled_df = df_forecast.style.format({
        'Predicted Price': '${:.2f}'
    }).background_gradient(subset=['Predicted Price'], cmap='RdYlGn')
    
    st.dataframe(styled_df, use_container_width=True, height=400)
    
    # Download button
    csv = df_forecast.to_csv(index=False)
    st.download_button(
        label="📥 Download Forecast as CSV",
        data=csv,
        file_name=f"oil_price_forecast_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True
    )

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: white; padding: 20px;'>
        <p>Oil Price Intelligence Platform • Powered by Machine Learning</p>
        <p style='font-size: 12px; opacity: 0.7;'>
            Disclaimer: Forecasts are for informational purposes only. 
            Not financial advice.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)