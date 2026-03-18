"""
models.py — All prediction models for stock price forecasting.

Models:
    1. LSTM          — deep learning sequence model (primary)
    2. LinearRegression — baseline
    3. RandomForest    — ensemble tree model
    4. SVR             — Support Vector Regression
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── 1. LSTM Model ──────────────────────────────────────────────────────────────

def build_lstm(seq_len: int, n_features: int,
               units_1: int = 128, units_2: int = 64,
               dropout: float = 0.2,
               learning_rate: float = 1e-3) -> keras.Model:
    """
    Stacked LSTM with dropout for stock price forecasting.

    Architecture:
        LSTM(128, return_sequences=True) → Dropout
        LSTM(64,  return_sequences=True) → Dropout
        LSTM(32)                          → Dropout
        Dense(32, relu)
        Dense(1)  — predicted next-day close (scaled)
    """
    inputs = keras.Input(shape=(seq_len, n_features))

    x = layers.LSTM(units_1, return_sequences=True)(inputs)
    x = layers.Dropout(dropout)(x)

    x = layers.LSTM(units_2, return_sequences=True)(x)
    x = layers.Dropout(dropout)(x)

    x = layers.LSTM(32)(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(1)(x)

    model = keras.Model(inputs, x, name="StockLSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="huber",       # robust to outliers vs MSE
        metrics=["mae"],
    )
    return model


def get_lstm_callbacks(model_path: str = "models/best_lstm.keras") -> list:
    return [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss",
            save_best_only=True, verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=7, min_lr=1e-6, verbose=0,
        ),
    ]


# ── 2. Sklearn Models ──────────────────────────────────────────────────────────

def flatten_sequences(X: np.ndarray) -> np.ndarray:
    """Flatten (samples, seq_len, features) → (samples, seq_len*features) for sklearn."""
    return X.reshape(X.shape[0], -1)


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(flatten_sequences(X_train), y_train)
    return model


def train_random_forest(X_train, y_train,
                         n_estimators: int = 200,
                         max_depth: int = 10) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(flatten_sequences(X_train), y_train)
    return model


def train_svr(X_train, y_train,
              kernel: str = "rbf", C: float = 1.0) -> SVR:
    model = SVR(kernel=kernel, C=C, epsilon=0.01)
    model.fit(flatten_sequences(X_train), y_train)
    return model


def train_gradient_boosting(X_train, y_train,
                              n_estimators: int = 200) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(flatten_sequences(X_train), y_train)
    return model


# ── 3. Evaluation ──────────────────────────────────────────────────────────────

def inverse_scale(y_scaled: np.ndarray, close_scaler) -> np.ndarray:
    """Inverse transform scaled predictions back to original price space."""
    return close_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()


def evaluate(y_true_scaled, y_pred_scaled, close_scaler, model_name: str) -> dict:
    """
    Compute MAE, RMSE, MAPE, R² in original price space.
    """
    y_true = inverse_scale(y_true_scaled, close_scaler)
    y_pred = inverse_scale(y_pred_scaled, close_scaler)

    mae    = mean_absolute_error(y_true, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    mape   = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    r2     = r2_score(y_true, y_pred)
    direc  = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100

    metrics = {
        "model": model_name,
        "MAE":   round(mae,  4),
        "RMSE":  round(rmse, 4),
        "MAPE":  round(mape, 4),
        "R2":    round(r2,   4),
        "DirectionalAccuracy": round(direc, 2),
    }

    print(f"\n{'─'*50}")
    print(f"  {model_name}")
    print(f"{'─'*50}")
    for k, v in metrics.items():
        if k != "model":
            unit = "%" if k in ["MAPE", "DirectionalAccuracy"] else "$"
            print(f"  {k:<25} {unit}{v}")

    return metrics
