# Seed Price Outlook

Monthly seed-price forecasting for Indian states and seed varieties, with weather-disaster risk and price-spike early warnings, in a Streamlit dashboard.

> **Sample data is synthetic.** The "Explore with Sample Data" option generates simulated prices, weather and disasters. It is **not actual market data**, and nothing produced from it is a genuine agricultural market prediction.

## Features
- **Two data options, one pipeline:** sample data or your own CSV (column mapping, validation, template download). Both go through identical preprocessing, modelling and charts.
- **Rolling 36-month forecasting:** next-month and next-12-month forecasts, trained only on the latest 36 months.
- **Model comparison:** Seasonal Naive, Linear Regression, SARIMAX, XGBoost (optional), chosen by chronological validation, with an "Auto" mode.
- **Disaster risk:** Random Forest estimate of P(disaster in next 1/3/6 months) per state, with weather charts and a disaster timeline.
- **Price-spike analysis:** configurable threshold, classifier probability, statistical anomalies and confirmed historical events, feature explanations, in-dashboard alerts.
- **Model Performance page:** MAE, RMSE, MAPE, actual vs predicted, PR-AUC, precision, recall, F1, confusion matrices.

## Technology
Python, Streamlit, pandas, NumPy, Plotly, Matplotlib, statsmodels (SARIMAX), scikit-learn, XGBoost (optional).

## Project structure
```
seed-price-forecasting/
├── app.py                 # entrypoint + navigation
├── pages/                 # price_forecasting, disaster_risk, price_spike_analysis, model_performance
├── src/
│   ├── config.py          # constants (36-month window, thresholds, palette)
│   ├── data_generator.py  # reproducible synthetic data
│   ├── data_loader.py     # CSV parsing, auto-detect, mapping, validation, template
│   ├── preprocessing.py   # monthly aggregation, gap handling, rolling window
│   ├── feature_engineering.py
│   ├── forecasting.py     # the four forecasting models
│   ├── disaster_model.py  # disaster-risk classifier
│   ├── spike_detection.py # price-spike classifier, anomalies, rule-based fallback
│   ├── evaluation.py      # rolling-origin validation, chronological splits, metrics
│   ├── visualization.py   # Plotly figures
│   ├── services.py        # cached wrappers (cache keyed on a data hash)
│   ├── ui.py, home.py     # theme, cards, Home page
├── assets/  tests/  requirements.txt  README.md  .gitignore  .streamlit/config.toml
```

## Installation (Windows)
```powershell
cd seed-price-forecasting
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process RemoteSigned`. The app opens at http://localhost:8501. If `xgboost` fails to install, remove it from `requirements.txt`; the app simply hides that model.

Run the tests: `python -m pytest tests -q`

## CSV schema and column mapping
| Column | Level | Meaning | Enables |
|---|---|---|---|
| `date` | Required | Month, e.g. `2024-03` or `2024-03-01` | everything |
| `price` | Required | Positive seed price | forecasting, spikes |
| `state`, `seed_type` | Recommended | Separate series per state / variety (absent = one series "All") | per-series forecasts |
| `rainfall`, `temperature` | Optional | mm, °C | weather regressors, disaster risk, spike features |
| `disaster_occurred` | Optional | 1/0 or yes/no | disaster timeline, disaster risk, spike features |
| `disaster_type`, `disaster_severity` | Optional | label, 1-5 | timeline |
| `seed_production`, `seed_availability`, `market_demand` | Optional | volumes / index | spike features |

On the Home page choose **Upload Your Own Data**, preview the file, check the guessed column mapping (change any dropdown), then **Validate and use this data**. Invalid rows (bad date, non-numeric or non-positive price) are dropped and listed, never repaired. Unparseable optional values become missing, not guessed. Duplicate state/seed/month rows are averaged. Missing weather or disaster columns switch off the dependent features with an explanation. A CSV template is downloadable from the same page.

## How the rolling 36-month window works
1. Records are aggregated to one row per month for the chosen state and variety, then placed on a complete monthly grid.
2. Gaps of at most 2 months *between* observations are linearly interpolated and flagged. Longer gaps are left empty and cut the eligible history to the months after the last long gap.
3. The model trains on the **latest 36 eligible months** up to the forecast origin (minimum 24 months; fewer than 36 simply uses what exists). Nothing after the origin can enter the window.
4. When a new month is added (Price Forecasting → *Add a new monthly observation*), the window slides forward one month and caches are invalidated by a new data hash.
5. Older history is charted but never used to fit the selected model.

Future weather is unknown, so SARIMAX/XGBoost with weather regressors assume each future month equals its average within the training window. This is stated in the UI.

## Models and evaluation
- **Seasonal Naive:** same month last year; interval from year-over-year differences.
- **Linear Regression:** time trend + seasonal harmonics; classical prediction interval.
- **SARIMAX:** small grid of ARIMA/seasonal terms chosen by AIC (seasonal AR only when 30+ months); optional weather regressors; model-based intervals.
- **XGBoost:** lagged price changes, mean reversion and season; recursive multi-step; no interval is shown.
- **Validation:** rolling-origin. For each origin, train on ≤36 months ending there, forecast the next H months, score against actuals (interpolated months are never scored). No random splits. Metrics: MAE, RMSE, MAPE. If there is not enough history, no metrics are shown.
- **Classifiers:** chronological hold-out (latest 25% of months), training labels that overlap the test period are purged, balanced class weights followed by a prior correction so probabilities reflect real event rates. Metrics: precision, recall, F1, PR-AUC (vs chance level), ROC-AUC. Importances are permutation importances on held-out months.

## Limitations
- Statistical estimates, not guarantees. The best model on past data may not be best in future; small validation sets give noisy rankings.
- Disaster and spike probabilities can miss events and raise false alarms. Associations (e.g. a disaster before a price rise) are not proof of cause.
- Disaster dates without weather observations cannot support a forecast, so the model is disabled in that case.
- Classifier quality on the sample data reflects how it was simulated, not real-world skill.
- Alerts are shown in the dashboard only; no external notifications.

## Future improvements
Real weather feeds (IMD), additional series-level exogenous drivers, prediction-interval calibration for XGBoost, hierarchical forecasting across states, and persistent storage for uploaded data.
