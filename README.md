# 📈 DemandPulse: Real-Time Demand Forecasting

A live demand-forecasting system that streams daily store sales, forecasts each day
**before** the actual sales arrive, and retrains itself every 7 days. A Streamlit
dashboard lets you watch it all happen.

🔗 **Live demo:** <[streamlit.app link ](https://demand-forecasting-live-lrkm6xefrn7yc2rc2rmwza.streamlit.app/)>

## Features
- Live data stream simulator that releases sales one day at a time
- Feature engineering: lags (1, 7, 14, 28, 364 days), rolling means and calendar features
- Gradient boosting model (scikit-learn `HistGradientBoostingRegressor`)
- Live loop: forecast, receive actuals, log the error, add the data, retrain weekly
- Interactive dashboard: play/pause, day scrubber, store and item filters, error heatmap, event feed and biggest-miss table

## Results
Validated on unseen data (Jul-Sep 2017):

| Model | MAE | SMAPE |
|---|---|---|
| Baseline (same day last week) | 9.35 | 15.52% |
| Gradient boosting | **6.59** | **11.08%** |

About **30% lower error** than the baseline. In the live simulation (Oct-Dec 2017),
daily total forecasts stayed within a few percent of actual sales.

## Tech stack
Python, pandas, NumPy, scikit-learn, Plotly, Streamlit

## Project structure
    app.py            # Streamlit dashboard
    src/stream.py     # live data stream simulator
    src/features.py   # feature engineering
    src/model.py      # training and evaluation
    src/live.py       # live forecasting loop with weekly retraining
    data/             # live_log.csv, live_predictions.csv

## Run locally
    pip install -r requirements.txt
    python src/model.py
    python src/live.py
    streamlit run app.py

Download `train.csv` from the Kaggle **Store Item Demand Forecasting Challenge** and place it in `data/` before training.

## Note
The hosted demo replays the saved output of the live simulation. Training and the
live loop run locally.

## Dataset
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) (Kaggle)

---
Built by Yasmeen Khan · [GitHub](https://github.com/Yasmeen-08)
