# ETTh1 Time Series Forecasting Benchmark

Comparison of statistical, gradient boosting, and deep learning approaches for forecasting transformer oil temperature (`OT`) on the hourly `ETTh1` dataset.

## Methods Compared

- **Exploratory Analysis:** multi-scale trend/seasonality inspection, seasonal decomposition, Augmented Dickey-Fuller (ADF) stationarity test, ACF/PACF lag analysis.
- **Statistical Models:** `ARIMA(2, 1, 0)` and `SARIMA` (`statsmodels`).
- **Tabular ML (lag + rolling features):** `RandomForestRegressor`, `XGBRegressor`, `CatBoostRegressor`.
- **Deep Learning:** two-layer `LSTM(64) -> LSTM(32)` in TensorFlow/Keras with `EarlyStopping` on 24-hour sliding windows.

## Key Result

- **ARIMA(2, 1, 0):** MAE = `2.72`
- **LSTM (TensorFlow/Keras):** MAE = `0.55`

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook forecasting.ipynb
```
