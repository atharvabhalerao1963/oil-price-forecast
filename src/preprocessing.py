import pandas as pd

def create_lag_features(df, n_lags=12):
    df = df.copy()
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["weekly_price"].shift(lag)
    return df.dropna()
