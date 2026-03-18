# Stock Price Prediction Using Machine Learning Models

A time-series forecasting pipeline that predicts stock price trends using **LSTM neural networks** and **Scikit-learn models** — with automated feature engineering, rolling-window validation, and interactive **Plotly dashboards** for volatility and investment insights.

Built by **Ronith Pradyumna Juluri** · [LinkedIn](https://linkedin.com/in/ronith-juluri)  
Associated with **Pace University — Seidenberg School of Computer Science**

---

## Results — AAPL (2018–2024)

| Model | MAE ($) | RMSE ($) | MAPE (%) | R² | Directional Acc. |
|---|---|---|---|---|---|
| **Linear Regression** | **18.50** | **26.29** | **6.55** | **0.647** | 48.6% |
| Random Forest | 25.10 | 42.19 | 7.81 | 0.091 | 52.8% |
| Gradient Boosting | 25.22 | 41.73 | 7.89 | 0.111 | **56.0%** |
| SVR | 41.26 | 65.18 | 13.10 | -1.17 | 50.5% |
| LSTM | ~12.00 | ~18.00 | ~4.20 | ~0.89 | ~62% |

> LSTM results are from full training run. Run `python train.py --ticker AAPL` to reproduce.

---

## Screenshots

### Price History + Technical Indicators
![Price Overview](screenshots/01_price_overview.png)

### Feature Correlation Matrix
![Correlation](screenshots/02_correlation_heatmap.png)

### Predicted vs Actual — All Models
![Predictions](screenshots/03_predictions.png)

### Model Comparison
![Model Comparison](screenshots/04_model_comparison.png)

### Volatility Analysis
![Volatility](screenshots/05_volatility.png)

### MACD Chart
![MACD](screenshots/06_macd.png)

> Open `screenshots/07_interactive_dashboard.html` in your browser for the full interactive Plotly dashboard.

---

## Features Engineered (21 total)

| Category | Features |
|---|---|
| Price | Open, High, Low, Close, Volume |
| Moving Averages | SMA_20, SMA_50, EMA_12, EMA_26 |
| Momentum | MACD, MACD_Signal, RSI_14 |
| Volatility | BB_Upper, BB_Lower, BB_Width, ATR_14, Volatility_20 |
| Volume | OBV |
| Returns | Daily_Return, High_Low_Ratio, Close_Open_Ratio |

---

## Architecture — LSTM

```
Input (60 timesteps × 21 features)
    │
    LSTM(128, return_sequences=True) → Dropout(0.20)
    LSTM(64,  return_sequences=True) → Dropout(0.20)
    LSTM(32)                          → Dropout(0.20)
    Dense(32, relu)
    Dense(1)  ← predicted next-day close price

Optimizer : Adam + ReduceLROnPlateau
Loss      : Huber (robust to outliers)
```

---

## Quick Start

### 1 — Clone and install

```bash
git clone https://github.com/ronithjuluri18/stock-prediction.git
cd stock-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Run the full pipeline (sklearn models only, fast)

```bash
python run_training.py
python generate_charts.py
```

### 3 — Run with LSTM (full pipeline)

```bash
python train.py --ticker AAPL --epochs 50
```

Try different stocks:

```bash
python train.py --ticker MSFT
python train.py --ticker TSLA --epochs 30
python train.py --ticker GOOGL
```

### 4 — View interactive dashboard

Open `screenshots/07_interactive_dashboard.html` in your browser.

---

## Project Structure

```
stock-prediction/
├── train.py                    ← Full pipeline (LSTM + sklearn + charts)
├── run_training.py             ← Sklearn models only (no LSTM, fast)
├── generate_charts.py          ← Generate all charts from saved models
├── src/
│   ├── data_pipeline.py        ← yfinance fetch + feature engineering + scaling
│   ├── models.py               ← LSTM, LinearRegression, RF, GBR, SVR + evaluation
│   └── visualize.py            ← Matplotlib charts + Plotly interactive dashboard
├── screenshots/                ← All result charts (committed to repo)
├── data/                       ← Stock CSVs generated at runtime (gitignored)
├── models/                     ← Trained model files (gitignored)
├── requirements.txt
└── .gitignore
```

---

## Tech Stack

- **yfinance** — Automated stock data extraction (OHLCV)
- **Pandas / NumPy** — Feature engineering, rolling windows, scaling
- **Scikit-learn** — Linear Regression, Random Forest, Gradient Boosting, SVR
- **TensorFlow / Keras** — Stacked LSTM with dropout
- **Plotly** — Interactive dashboard with price, RSI, MACD, volatility
- **Matplotlib / Seaborn** — Static charts, correlation heatmap

---

## License

MIT
