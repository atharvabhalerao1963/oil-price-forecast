# 🛢️ Oil Price Forecasting System (1985–2026)

🔗 **Live Demo:** https://oil-price-forecast-abd.streamlit.app/

---

## 📌 Project Overview

This project is an end-to-end oil price forecasting system built using historical weekly oil price data from 1985 to 2026. The goal of the project is to accurately forecast future oil prices while following correct time-series methodology, comparing classical statistical models with machine learning approaches, and deploying the final solution as a real-world web application.

Rather than focusing only on prediction accuracy, this project emphasizes proper data handling, model selection based on evidence, and production-ready deployment.

---

## 📊 Dataset

- **Source:** U.S. Energy Information Administration (EIA)
- **Frequency:** Weekly (Mon–Fri prices aggregated)
- **Time Range:** 1985 – 2026
- **Target Variable:** Weekly average oil price

The raw data was originally provided in a weekly wide format with daily prices. It was carefully cleaned, reshaped, and aggregated to form a consistent time series suitable for forecasting.

---

## 🧠 Approach & Thought Process

### 1. Data Cleaning & Preparation
- Identified and removed invalid blank rows introduced during data collection.
- Preserved partial trading weeks and holidays to maintain realistic market behavior.
- Converted the dataset from wide (Mon–Fri) format to a proper time-series structure.
- Aggregated daily prices into weekly averages to reduce noise.

### 2. Exploratory Data Analysis (EDA)
- Visualized long-term trends, volatility, and structural breaks.
- Applied rolling statistics to analyze changes in mean and variance.
- Performed seasonal decomposition to evaluate trend and seasonality.
- Observed that oil prices exhibit strong trends and volatility with weak seasonality.

### 3. Stationarity Analysis
- Conducted the Augmented Dickey-Fuller (ADF) test.
- Confirmed that the original series was non-stationary.
- Applied first-order differencing and revalidated stationarity.

---

## 📈 Models Implemented

### Statistical Models
- **ARIMA**: Used as a baseline model after differencing.
- **SARIMA**: Evaluated to capture potential seasonal effects.

Although ARIMA performed better than SARIMA numerically, both models struggled to react to sudden market shocks and volatility.

### Machine Learning Model
- **Random Forest Regressor**
  - Engineered lag-based features (last 12 weeks).
  - Included rolling statistics and differenced values.
  - Successfully captured nonlinear patterns and recent market dynamics.

---

## 🏆 Model Performance Comparison

| Model          | RMSE  | MAE  |
|---------------|-------|------|
| ARIMA         | 7.83  | 6.60 |
| SARIMA        | 9.51  | 7.99 |
| **Random Forest** | **0.74** | **0.46** |

The Random Forest model significantly outperformed classical models, demonstrating the effectiveness of machine learning for volatile financial time series.

---

## 🚀 Deployment

The final model was deployed as an interactive **Streamlit web application**.

### Key Deployment Features:
- Feature-consistent inference pipeline
- Cached model loading for performance
- User-controlled forecast horizon (1–52 weeks)
- Interactive visualization of predictions

The application is hosted using:
- **GitHub (code repository)**
- **Streamlit Cloud (free public hosting)**

🔗 **Live App:** https://<YOUR-STREAMLIT-APP-URL>.streamlit.app  

---
oil-price-forecast/
│
├── app.py # Streamlit application
├── model.pkl # Trained Random Forest model
├── requirements.txt # Project dependencies
├── README.md # Project documentation
├── data/
│ └── processed_data.csv # Final dataset with features
├── src/
│ ├── preprocessing.py # Feature engineering utilities
│ └── prediction.py # Forecasting logic


## 🗂️ Project Structure


---

## 🛠️ Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- Statsmodels
- Streamlit
- Matplotlib
- Joblib

---

## 📌 Key Learnings

- Proper data cleaning is critical for time-series forecasting.
- Classical statistical models provide strong baselines but struggle with nonlinear volatility.
- Machine learning models with lag features can significantly outperform traditional approaches.
- Feature consistency between training and deployment is essential in production systems.
- Deployment transforms a notebook project into a real-world product.

---

## 📄 Future Improvements

- Add XGBoost or LightGBM for further performance gains.
- Incorporate external macroeconomic indicators (USD index, inflation).
- Add confidence intervals to forecasts.
- Implement walk-forward (rolling) validation.
- Enhance UI with additional analytics.

---

## 📬 Contact

If you have feedback or questions about this project, feel free to reach out or explore the live demo.

---

⭐ If you found this project interesting, feel free to star the repository!
