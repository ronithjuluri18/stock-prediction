import argparse
import numpy as np
import pandas as pd
import warnings
import pickle
import os
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.makedirs("models",      exist_ok=True)
os.makedirs("screenshots", exist_ok=True)
os.makedirs("data",        exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", type=str, default="AAPL")
    p.add_argument("--start",  type=str, default="2018-01-01")
    p.add_argument("--end",    type=str, default="2024-01-01")
    return p.parse_args()


def add_indicators(raw):
    df    = raw.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    df["SMA_20"]      = close.rolling(20).mean()
    df["SMA_50"]      = close.rolling(50).mean()
    df["EMA_12"]      = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"]      = close.ewm(span=26, adjust=False).mean()
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI_14"] = 100 - (100 / (1 + gain / (loss + 1e-10)))

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_Upper"] = sma20 + 2 * std20
    df["BB_Lower"] = sma20 - 2 * std20
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / (sma20 + 1e-10)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low  - close.shift(1)).abs()
    df["ATR_14"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(14).mean()

    obv = [0]
    for i in range(1, len(df)):
        if close.iloc[i] > close.iloc[i - 1]:
            obv.append(obv[-1] + vol.iloc[i])
        elif close.iloc[i] < close.iloc[i - 1]:
            obv.append(obv[-1] - vol.iloc[i])
        else:
            obv.append(obv[-1])
    df["OBV"] = obv

    df["Daily_Return"]     = close.pct_change()
    df["Volatility_20"]    = df["Daily_Return"].rolling(20).std()
    df["High_Low_Ratio"]   = high / (low + 1e-10)
    df["Close_Open_Ratio"] = close / (df["Open"] + 1e-10)

    return df.dropna()


def generate_data(ticker, start, end):
    csv_path = Path("data") / f"{ticker}_features.csv"

    if csv_path.exists():
        print(f"[Data] Found existing {csv_path}, loading...")
        return pd.read_csv(csv_path, index_col="Date", parse_dates=True)

    # Try yfinance first
    try:
        import yfinance as yf
        print(f"[Data] Downloading {ticker} from Yahoo Finance...")
        raw = yf.download(ticker, start=start, end=end,
                          progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if len(raw) > 200:
            print(f"[Data] Downloaded {len(raw):,} rows.")
            df = add_indicators(raw)
            df.to_csv(csv_path)
            return df
    except Exception as e:
        print(f"[Data] Yahoo Finance failed: {e}")

    # Synthetic fallback
    print(f"[Data] Generating synthetic {ticker} data...")
    np.random.seed(42)
    dates   = pd.bdate_range(start, end)
    n       = len(dates)
    price   = 170.0
    prices  = [price]
    regimes = np.random.choice([0, 1, 2], size=n, p=[0.6, 0.3, 0.1])
    vol_map = {0: 0.012, 1: 0.018, 2: 0.030}

    for i in range(1, n):
        v = vol_map[regimes[i]]
        d = 0.0004 if regimes[i] == 1 else (-0.0008 if regimes[i] == 2 else 0.0001)
        prices.append(max(prices[-1] * (1 + d + v * np.random.randn()), 10))

    prices = np.array(prices)
    raw    = pd.DataFrame(index=dates)
    raw.index.name = "Date"
    raw["Close"]  = prices
    raw["Open"]   = prices * (1 + np.random.uniform(-0.005, 0.005, n))
    raw["High"]   = np.maximum(raw["Open"], raw["Close"]) * (1 + np.abs(np.random.normal(0, 0.004, n)))
    raw["Low"]    = np.minimum(raw["Open"], raw["Close"]) * (1 - np.abs(np.random.normal(0, 0.004, n)))
    raw["Volume"] = np.random.randint(50_000_000, 150_000_000, n).astype(float)

    df = add_indicators(raw)
    df.to_csv(csv_path)
    print(f"[Data] Saved {len(df):,} rows to {csv_path}")
    return df


FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_20", "SMA_50", "EMA_12", "EMA_26",
    "MACD", "MACD_Signal", "RSI_14",
    "BB_Upper", "BB_Lower", "BB_Width",
    "ATR_14", "OBV",
    "Daily_Return", "Volatility_20",
    "High_Low_Ratio", "Close_Open_Ratio",
]
SEQ_LEN = 60


def build_sequences(df):
    feat_scaler  = MinMaxScaler()
    close_scaler = MinMaxScaler()
    scaled       = feat_scaler.fit_transform(df[FEATURE_COLS].values)
    close_scaler.fit(df[["Close"]].values)

    close_idx = FEATURE_COLS.index("Close")
    X_list, y_list = [], []
    for i in range(SEQ_LEN, len(scaled)):
        X_list.append(scaled[i - SEQ_LEN:i])
        y_list.append(scaled[i, close_idx])

    X = np.array(X_list)
    y = np.array(y_list)
    n = len(X)
    ti = int(n * 0.70)
    vi = int(n * 0.85)

    splits = dict(
        X_train=X[:ti],   y_train=y[:ti],
        X_val=X[ti:vi],   y_val=y[ti:vi],
        X_test=X[vi:],    y_test=y[vi:],
    )
    print(f"[Data] Train:{len(splits['X_train']):,}  "
          f"Val:{len(splits['X_val']):,}  "
          f"Test:{len(splits['X_test']):,}")
    return splits, feat_scaler, close_scaler


def inv(arr, scaler):
    return scaler.inverse_transform(arr.reshape(-1, 1)).flatten()


def get_metrics(yt, yp, scaler, name):
    t    = inv(yt, scaler)
    p    = inv(yp, scaler)
    mae  = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    mape = np.mean(np.abs((t - p) / (t + 1e-10))) * 100
    r2   = r2_score(t, p)
    da   = np.mean(np.sign(np.diff(t)) == np.sign(np.diff(p))) * 100
    print(f"  {name:25s}  MAE=${mae:.2f}  RMSE=${rmse:.2f}  "
          f"MAPE={mape:.2f}%  R2={r2:.4f}  DA={da:.1f}%")
    return dict(model=name, MAE=round(mae, 4), RMSE=round(rmse, 4),
                MAPE=round(mape, 4), R2=round(r2, 4), DA=round(da, 2))


def main():
    args   = parse_args()
    ticker = args.ticker.upper()

    print(f"\n{'='*60}")
    print(f"  Stock Prediction Pipeline  —  {ticker}")
    print(f"{'='*60}\n")

    # Step 1: Generate data
    df = generate_data(ticker, args.start, args.end)
    print(f"[Data] {df.shape[0]:,} rows  |  "
          f"{df.index[0].date()} to {df.index[-1].date()}")

    # Step 2: Build sequences
    splits, feat_scaler, close_scaler = build_sequences(df)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_test  = splits["X_test"]
    y_test  = splits["y_test"]
    Xf_tr   = X_train.reshape(len(X_train), -1)
    Xf_te   = X_test.reshape(len(X_test),   -1)

    # Step 3: Train models
    print("\n[Train] Training models...")
    results = []
    preds   = {}

    lr = LinearRegression()
    lr.fit(Xf_tr, y_train)
    preds["Linear Regression"] = lr.predict(Xf_te)
    results.append(get_metrics(y_test, preds["Linear Regression"],
                               close_scaler, "Linear Regression"))

    rf = RandomForestRegressor(n_estimators=200, max_depth=10,
                               random_state=42, n_jobs=-1)
    rf.fit(Xf_tr, y_train)
    preds["Random Forest"] = rf.predict(Xf_te)
    results.append(get_metrics(y_test, preds["Random Forest"],
                               close_scaler, "Random Forest"))

    gbr = GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                    learning_rate=0.05, random_state=42)
    gbr.fit(Xf_tr, y_train)
    preds["Gradient Boosting"] = gbr.predict(Xf_te)
    results.append(get_metrics(y_test, preds["Gradient Boosting"],
                               close_scaler, "Gradient Boosting"))

    svr = SVR(kernel="rbf", C=1.0, epsilon=0.01)
    svr.fit(Xf_tr, y_train)
    preds["SVR"] = svr.predict(Xf_te)
    results.append(get_metrics(y_test, preds["SVR"],
                               close_scaler, "SVR"))

    # Step 4: Save everything
    bundle = dict(
        ticker=ticker,
        results=results,
        preds=preds,
        y_test=y_test,
        close_scaler=close_scaler,
        feat_scaler=feat_scaler,
        X_train=X_train,
        y_train=y_train,
    )
    with open("models/trained_models.pkl", "wb") as f:
        pickle.dump(bundle, f)

    pd.DataFrame(results).to_csv("screenshots/model_results.csv", index=False)

    print(f"\n{'='*60}")
    print(pd.DataFrame(results).to_string(index=False))
    best = max(results, key=lambda x: x["R2"])
    print(f"\n  Best Model : {best['model']}  (R2={best['R2']:.4f})")
    print(f"{'='*60}")
    print("\nDone!  Now run:  python generate_charts.py\n")


if __name__ == "__main__":
    main()