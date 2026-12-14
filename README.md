# ETTh1 Time Series Forecasting Benchmark

Comparison of statistical, tree-based, and deep learning approaches for forecasting transformer oil temperature (`OT`) on the hourly `ETTh1` dataset (last 90 days held out as test).

## Methods Compared

- **Exploratory Analysis:** multi-scale trend/seasonality inspection, seasonal decomposition, Augmented Dickey-Fuller (ADF) stationarity test, ACF/PACF lag analysis.
- **Tabular ML (1-step-ahead with calendar, lag, rolling, and load features):** `RandomForestRegressor`, `XGBRegressor`, `CatBoostRegressor`.
- **Statistical Models (multi-step open-loop):** `ARIMA(2, 1, 0)` over the 90-day horizon and `SARIMA(2, 1, 0)(1, 1, 0, 24)` over 48 hours (`statsmodels`).
- **Deep Learning (1-step-ahead univariate):** two-layer `LSTM(64) -> LSTM(32)` in TensorFlow/Keras with `EarlyStopping` on 24-hour sliding windows.

## Results Summary

| Model | Setup | Test MAE |
| :--- | :--- | :---: |
| RandomForest | 1-step, lags + exogenous load features | `0.46` |
| XGBoost | 1-step, lags + exogenous load features | `0.42` |
| CatBoost | 1-step, lags + exogenous load features | `0.44` |
| ARIMA(2, 1, 0) | 90-day open-loop forecast (univariate) | `2.72` |
| LSTM (Keras) | 1-step, 24h window (univariate) | `0.55` |

> Note: tree-based models achieve lower 1-step MAE largely because they use lag-1 and same-timestamp load features (`HUFL`, `HULL`, `LUFL`, `LULL`) and tend to overfit to local autocorrelation rather than learning multi-step dynamics.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook forecasting.ipynb
```
