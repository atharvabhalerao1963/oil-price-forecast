import numpy as np

def generate_decision(current_price, forecasted_prices, recent_volatility):
    
    avg_future_price = np.mean(forecasted_prices)
    
    expected_change_pct = (
        (avg_future_price - current_price) / current_price
    ) * 100
    
    # Decision thresholds (adjustable)
    if expected_change_pct > 5:
        decision = "BUY"
    elif expected_change_pct < -5:
        decision = "WAIT"
    else:
        decision = "HOLD"
    
    # Risk based on volatility
    if recent_volatility > 10:
        risk_level = "HIGH RISK"
    elif recent_volatility > 5:
        risk_level = "MODERATE RISK"
    else:
        risk_level = "LOW RISK"
    
    return decision, expected_change_pct, risk_level