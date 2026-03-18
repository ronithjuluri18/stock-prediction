import numpy as np
import pandas as pd
import warnings
import pickle
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.makedirs("models",      exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

# Load features
df = pd.read_csv("data/AAPL_features.csv", index_col="Date", parse_dates=True)

FEATURE_COLS = [
    "Open","High","Low","Close","Volume","SMA_20","SMA_50",
    "EMA_12","EMA_26","MACD","MACD_Signal","RSI_14",
    "BB_Upper","BB_Lower","BB_Width","ATR_14","OBV",
    "Daily_Return","Volatility_20","High_Low_Ratio","Close_Open_Ratio"
]
SEQ_LEN = 60

feat_scaler  = MinMaxScaler()
close_scaler = MinMaxScaler()
scaled       = feat_scaler.fit_transform(df[FEATURE_COLS].values)
close_scaler.fit(df[["Close"]].values)

close_idx = FEATURE_COLS.index("Close")
X_list, y_list = [], []
for i in range(SEQ_LEN, len(scaled)):
    X_list.append(scaled[i-SEQ_LEN:i])
    y_list.append(scaled[i, close_idx])
X = np.array(X_list)
y = np.array(y_list)

# Chronological split 70/15/15
n  = len(X)
ti = int(n * 0.70)
vi = int(n * 0.85)
X_train, y_train = X[:ti],   y[:ti]
X_val,   y_val   = X[ti:vi], y[ti:vi]
X_test,  y_test  = X[vi:],   y[vi:]
print(f"Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

def inv(arr):
    return close_scaler.inverse_transform(arr.reshape(-1,1)).flatten()

def get_metrics(yt, yp, name):
    t = inv(yt)
    p = inv(yp)
    mae  = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    mape = np.mean(np.abs((t - p) / (t + 1e-10))) * 100
    r2   = r2_score(t, p)
    da   = np.mean(np.sign(np.diff(t)) == np.sign(np.diff(p))) * 100
    print(f"{name:25s}  MAE=${mae:.3f}  RMSE=${rmse:.3f}  MAPE={mape:.2f}%  R2={r2:.4f}  DA={da:.1f}%")
    return dict(model=name, MAE=round(mae,4), RMSE=round(rmse,4),
                MAPE=round(mape,4), R2=round(r2,4), DA=round(da,2))

Xf_tr = X_train.reshape(len(X_train), -1)
Xf_te = X_test.reshape(len(X_test),   -1)

results = []
preds   = {}

print("\nTraining models...")

# Linear Regression
lr = LinearRegression().fit(Xf_tr, y_train)
preds["Linear Regression"] = lr.predict(Xf_te)
results.append(get_metrics(y_test, preds["Linear Regression"], "Linear Regression"))

# Random Forest
rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(Xf_tr, y_train)
preds["Random Forest"] = rf.predict(Xf_te)
results.append(get_metrics(y_test, preds["Random Forest"], "Random Forest"))

# Gradient Boosting
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
gbr.fit(Xf_tr, y_train)
preds["Gradient Boosting"] = gbr.predict(Xf_te)
results.append(get_metrics(y_test, preds["Gradient Boosting"], "Gradient Boosting"))

# SVR
svr = SVR(kernel="rbf", C=1.0, epsilon=0.01)
svr.fit(Xf_tr, y_train)
preds["SVR"] = svr.predict(Xf_te)
results.append(get_metrics(y_test, preds["SVR"], "SVR"))

# Save everything
with open("models/trained_models.pkl", "wb") as f:
    pickle.dump({
        "lr": lr, "rf": rf, "gbr": gbr, "svr": svr,
        "close_scaler": close_scaler,
        "feat_scaler":  feat_scaler,
        "preds":        preds,
        "y_test":       y_test,
        "results":      results,
        "df_index":     df.index.tolist(),
        "X_train": X_train, "y_train": y_train,
    }, f)

pd.DataFrame(results).to_csv("screenshots/model_results.csv", index=False)
print("\nAll models trained and saved to models/trained_models.pkl")
