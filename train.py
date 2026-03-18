"""
train.py — End-to-end training pipeline for stock price prediction.

Trains LSTM + 3 sklearn models, evaluates all on test set,
generates all charts and saves results.

Usage:
    python train.py                          # default: AAPL
    python train.py --ticker MSFT
    python train.py --ticker TSLA --epochs 30
"""

import os
import argparse
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
os.makedirs("models",      exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

from src.data_pipeline import prepare_data
from src.models import (
    build_lstm, get_lstm_callbacks,
    train_linear_regression, train_random_forest,
    train_svr, train_gradient_boosting,
    flatten_sequences, evaluate, inverse_scale,
)
from src.visualize import (
    plot_price_overview, plot_correlation,
    plot_predictions, plot_model_comparison,
    plot_lstm_history, plot_volatility,
    plot_interactive_dashboard,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker",  type=str, default="AAPL",
                   help="Stock ticker symbol (default: AAPL)")
    p.add_argument("--start",   type=str, default="2018-01-01")
    p.add_argument("--end",     type=str, default="2024-01-01")
    p.add_argument("--epochs",  type=int, default=50)
    p.add_argument("--batch",   type=int, default=32)
    p.add_argument("--lr",      type=float, default=1e-3)
    p.add_argument("--no-lstm", action="store_true",
                   help="Skip LSTM training (faster demo)")
    return p.parse_args()


def main():
    args   = parse_args()
    ticker = args.ticker.upper()
    print(f"\n{'='*60}")
    print(f"  Stock Prediction Pipeline — {ticker}")
    print(f"{'='*60}\n")

    # ── 1. Data preparation ────────────────────────────────────────
    print("STEP 1/5 — Data Preparation")
    data         = prepare_data(ticker, args.start, args.end)
    df           = data["df"]
    X_train      = data["X_train"];  y_train = data["y_train"]
    X_val        = data["X_val"];    y_val   = data["y_val"]
    X_test       = data["X_test"];   y_test  = data["y_test"]
    close_scaler = data["close_scaler"]
    n_features   = data["n_features"]
    seq_len      = data["seq_len"]

    # ── 2. EDA Charts ─────────────────────────────────────────────
    print("\nSTEP 2/5 — Generating EDA charts")
    plot_price_overview(df, ticker)
    plot_correlation(df)
    plot_volatility(df, ticker)

    # ── 3. Train all models ───────────────────────────────────────
    print("\nSTEP 3/5 — Training models")
    predictions = {}
    all_results = []

    # ── LSTM ──────────────────────────────────────────────────────
    if not args.no_lstm:
        print("\n  [LSTM] Building and training…")
        lstm_model = build_lstm(seq_len, n_features, learning_rate=args.lr)
        lstm_model.summary()

        history = lstm_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch,
            callbacks=get_lstm_callbacks(),
            verbose=1,
        )

        y_pred_lstm         = lstm_model.predict(X_test, verbose=0).flatten()
        predictions["LSTM"] = y_pred_lstm
        all_results.append(evaluate(y_test, y_pred_lstm, close_scaler, "LSTM"))
        plot_lstm_history(history)
        lstm_model.save("models/lstm_final.keras")
        print("  [LSTM] Saved → models/lstm_final.keras")

    # ── Linear Regression ─────────────────────────────────────────
    print("\n  [Linear Regression] Training…")
    lr_model                        = train_linear_regression(X_train, y_train)
    y_pred_lr                       = lr_model.predict(flatten_sequences(X_test))
    predictions["Linear Regression"] = y_pred_lr
    all_results.append(evaluate(y_test, y_pred_lr, close_scaler, "Linear Regression"))

    # ── Random Forest ─────────────────────────────────────────────
    print("\n  [Random Forest] Training…")
    rf_model                      = train_random_forest(X_train, y_train)
    y_pred_rf                     = rf_model.predict(flatten_sequences(X_test))
    predictions["Random Forest"]  = y_pred_rf
    all_results.append(evaluate(y_test, y_pred_rf, close_scaler, "Random Forest"))

    # ── Gradient Boosting ─────────────────────────────────────────
    print("\n  [Gradient Boosting] Training…")
    gbr_model                        = train_gradient_boosting(X_train, y_train)
    y_pred_gbr                       = gbr_model.predict(flatten_sequences(X_test))
    predictions["Gradient Boosting"] = y_pred_gbr
    all_results.append(evaluate(y_test, y_pred_gbr, close_scaler, "Gradient Boosting"))

    # ── SVR ───────────────────────────────────────────────────────
    print("\n  [SVR] Training…")
    svr_model              = train_svr(X_train, y_train)
    y_pred_svr             = svr_model.predict(flatten_sequences(X_test))
    predictions["SVR"]     = y_pred_svr
    all_results.append(evaluate(y_test, y_pred_svr, close_scaler, "SVR"))

    # ── 4. Result Charts ─────────────────────────────────────────
    print("\nSTEP 4/5 — Generating result charts")
    plot_predictions(df, y_test, predictions, close_scaler)
    plot_model_comparison(all_results)
    plot_interactive_dashboard(df, y_test, predictions, close_scaler, ticker)

    # ── 5. Save summary ───────────────────────────────────────────
    print("\nSTEP 5/5 — Saving results summary")
    results_df = pd.DataFrame(all_results)
    results_df.to_csv("screenshots/model_results.csv", index=False)
    print(results_df.to_string(index=False))

    best = results_df.loc[results_df["R2"].idxmax()]
    print(f"\n{'='*60}")
    print(f"  Best Model : {best['model']}")
    print(f"  R²         : {best['R2']:.4f}")
    print(f"  RMSE       : ${best['RMSE']:.4f}")
    print(f"  MAPE       : {best['MAPE']:.2f}%")
    print(f"  Dir. Acc.  : {best['DirectionalAccuracy']:.2f}%")
    print(f"{'='*60}")
    print(f"\nAll outputs saved to screenshots/")
    print(f"Open screenshots/07_interactive_dashboard.html in your browser!\n")


if __name__ == "__main__":
    main()
