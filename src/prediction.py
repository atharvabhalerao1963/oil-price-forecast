import numpy as np

def forecast_prices(model, last_window, steps):
    predictions = []
    window = last_window.copy()

    for _ in range(steps):
        pred = model.predict(window.reshape(1, -1))[0]
        predictions.append(pred)
        window = np.roll(window, -1)
        window[-1] = pred

    return predictions
