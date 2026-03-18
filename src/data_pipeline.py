"""
data_pipeline.py — Automated stock data extraction and feature engineering.

Downloads historical OHLCV data via yfinance, computes technical indicators,
scales features, and prepares sequences for LSTM training.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
DATA_DIR.mkdir(exist_ok=True)

SEQUENCE_LEN = 60      # 60 trading days lookback window
FORECAST_LEN = 1       # predict next day close
TEST_RATIO   = 0.20
VAL_RATIO    = 0.10


# ── 1. Data Extraction ─────────────────────────────────────────────────────────

def fetch_stock_data(ticker: str,
                     start: str = "2018-01-01",
                     end:   str = "2024-01-01") -> pd.DataFrame:
    """
    Download historical OHLCV data for a ticker via yfinance.
    Returns a cleaned DataFrame indexed by Date.
    """
    print(f"[Data] Fetching {ticker} from {start} to {end}…")
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index)
    print(f"[Data] Downloaded {len(df):,} rows for {ticker}.")
    return df


# ── 2. Technical Indicators ────────────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and append technical indicators used as model features:
        SMA_20, SMA_50        — Simple Moving Averages
        EMA_12, EMA_26        — Exponential Moving Averages
        MACD, MACD_Signal     — Trend momentum
        RSI_14                — Relative Strength Index
        BB_Upper, BB_Lower    — Bollinger Bands
        ATR_14                — Average True Range (volatility)
        OBV                   — On-Balance Volume
        Daily_Return          — % price change day-over-day
        Volatility_20         — 20-day rolling std of returns
    """
    df = df.copy()
    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    # Moving averages
    df["SMA_20"]  = close.rolling(20).mean()
    df["SMA_50"]  = close.rolling(50).mean()
    df["EMA_12"]  = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"]  = close.ewm(span=26, adjust=False).mean()

    # MACD
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-10)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    sma20          = close.rolling(20).mean()
    std20          = close.rolling(20).std()
    df["BB_Upper"] = sma20 + 2 * std20
    df["BB_Lower"] = sma20 - 2 * std20
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / sma20

    # ATR
    tr1         = high - low
    tr2         = (high - close.shift(1)).abs()
    tr3         = (low  - close.shift(1)).abs()
    df["ATR_14"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(14).mean()

    # OBV
    obv  = [0]
    for i in range(1, len(df)):
        if close.iloc[i] > close.iloc[i-1]:
            obv.append(obv[-1] + volume.iloc[i])
        elif close.iloc[i] < close.iloc[i-1]:
            obv.append(obv[-1] - volume.iloc[i])
        else:
            obv.append(obv[-1])
    df["OBV"] = obv

    # Returns & Volatility
    df["Daily_Return"]   = close.pct_change()
    df["Volatility_20"]  = df["Daily_Return"].rolling(20).std()

    # Price ratios
    df["High_Low_Ratio"] = high / (low + 1e-10)
    df["Close_Open_Ratio"] = close / (df["Open"] + 1e-10)

    df = df.dropna()
    return df


# ── 3. Feature Scaling ─────────────────────────────────────────────────────────

FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_20", "SMA_50", "EMA_12", "EMA_26",
    "MACD", "MACD_Signal", "RSI_14",
    "BB_Upper", "BB_Lower", "BB_Width",
    "ATR_14", "OBV",
    "Daily_Return", "Volatility_20",
    "High_Low_Ratio", "Close_Open_Ratio",
]

TARGET_COL = "Close"


def scale_data(df: pd.DataFrame) -> tuple:
    """
    Scale all features to [0, 1] using MinMaxScaler.
    Returns scaled array, feature scaler, and close-only scaler.
    """
    feature_scaler = MinMaxScaler()
    close_scaler   = MinMaxScaler()

    features       = df[FEATURE_COLS].values
    scaled         = feature_scaler.fit_transform(features)

    close_scaler.fit(df[[TARGET_COL]].values)

    return scaled, feature_scaler, close_scaler


# ── 4. Sequence Building ───────────────────────────────────────────────────────

def build_sequences(scaled: np.ndarray,
                    seq_len: int = SEQUENCE_LEN) -> tuple:
    """
    Build rolling (X, y) sequences for LSTM input.
    X shape: (samples, seq_len, n_features)
    y shape: (samples,) — next-day Close index
    """
    close_idx = FEATURE_COLS.index(TARGET_COL)
    X, y = [], []

    for i in range(seq_len, len(scaled)):
        X.append(scaled[i - seq_len : i])
        y.append(scaled[i, close_idx])

    return np.array(X), np.array(y)


# ── 5. Train / Val / Test Split ────────────────────────────────────────────────

def split_sequences(X: np.ndarray, y: np.ndarray,
                    test_ratio:  float = TEST_RATIO,
                    val_ratio:   float = VAL_RATIO) -> tuple:
    """
    Chronological split — no shuffle (preserves time order).
    """
    n         = len(X)
    test_idx  = int(n * (1 - test_ratio))
    val_idx   = int(test_idx * (1 - val_ratio))

    X_train, y_train = X[:val_idx],          y[:val_idx]
    X_val,   y_val   = X[val_idx:test_idx],  y[val_idx:test_idx]
    X_test,  y_test  = X[test_idx:],         y[test_idx:]

    print(f"[Data] Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,} sequences")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── 6. Rolling-Window Cross Validation ────────────────────────────────────────

def get_tscv_splits(X: np.ndarray, y: np.ndarray,
                    n_splits: int = 5) -> TimeSeriesSplit:
    """Return a TimeSeriesSplit object for rolling-window validation."""
    return TimeSeriesSplit(n_splits=n_splits)


# ── 7. Full Pipeline ───────────────────────────────────────────────────────────

def prepare_data(ticker: str,
                 start:  str = "2018-01-01",
                 end:    str = "2024-01-01") -> dict:
    """
    End-to-end pipeline: fetch → engineer → scale → sequence → split.
    Returns a dict with all arrays and scalers.
    """
    df                            = fetch_stock_data(ticker, start, end)
    df                            = add_technical_indicators(df)
    scaled, feat_scaler, cl_scaler = scale_data(df)
    X, y                          = build_sequences(scaled)
    X_train, X_val, X_test, \
    y_train, y_val, y_test        = split_sequences(X, y)

    # Save raw df for plotting
    df.to_csv(DATA_DIR / f"{ticker}_features.csv")

    return {
        "ticker":        ticker,
        "df":            df,
        "X_train":       X_train,  "y_train": y_train,
        "X_val":         X_val,    "y_val":   y_val,
        "X_test":        X_test,   "y_test":  y_test,
        "feat_scaler":   feat_scaler,
        "close_scaler":  cl_scaler,
        "n_features":    X_train.shape[2],
        "seq_len":       SEQUENCE_LEN,
    }


if __name__ == "__main__":
    data = prepare_data("AAPL")
    print(f"\nFeature columns ({data['n_features']}): {FEATURE_COLS}")
    print(f"X_train shape: {data['X_train'].shape}")
