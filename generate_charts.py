import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

os.makedirs("screenshots", exist_ok=True)

# ── Load data and models ───────────────────────────────────────────────────────
df = pd.read_csv("data/AAPL_features.csv", index_col="Date", parse_dates=True)

with open("models/trained_models.pkl", "rb") as f:
    bundle = pickle.load(f)

close_scaler = bundle["close_scaler"]
preds        = bundle["preds"]
y_test       = bundle["y_test"]
results      = bundle["results"]

def inv(arr):
    return close_scaler.inverse_transform(arr.reshape(-1,1)).flatten()

test_dates = df.index[-len(y_test):]
actual     = inv(y_test)

PALETTE = {
    "actual":            "#2E86AB",
    "Linear Regression": "#E63946",
    "Random Forest":     "#2A9D8F",
    "Gradient Boosting": "#F4A261",
    "SVR":               "#A8DADC",
}

# ── 1. Price Overview ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle("AAPL — Historical Price & Technical Indicators", fontsize=15, fontweight="bold")

axes[0].plot(df.index, df["Close"],   color="#2E86AB", lw=1.8, label="Close")
axes[0].plot(df.index, df["SMA_20"],  color="#F4A261", lw=1.2, linestyle="--", label="SMA 20")
axes[0].plot(df.index, df["SMA_50"],  color="#2A9D8F", lw=1.2, linestyle="--", label="SMA 50")
axes[0].fill_between(df.index, df["BB_Upper"], df["BB_Lower"],
                     alpha=0.1, color="#2E86AB", label="Bollinger Bands")
axes[0].set_ylabel("Price ($)"); axes[0].legend(fontsize=9)
axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

colors_vol = ["#E63946" if df["Close"].iloc[i] < df["Close"].iloc[i-1] else "#2A9D8F"
              for i in range(len(df))]
axes[1].bar(df.index, df["Volume"], color=colors_vol, alpha=0.7, width=1)
axes[1].set_ylabel("Volume")
axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

axes[2].plot(df.index, df["RSI_14"], color="#A8DADC", lw=1.5)
axes[2].axhline(70, color="#E63946", linestyle="--", lw=1, alpha=0.7, label="Overbought (70)")
axes[2].axhline(30, color="#2A9D8F", linestyle="--", lw=1, alpha=0.7, label="Oversold (30)")
axes[2].fill_between(df.index, df["RSI_14"], 70, where=(df["RSI_14"]>=70), alpha=0.2, color="#E63946")
axes[2].fill_between(df.index, df["RSI_14"], 30, where=(df["RSI_14"]<=30), alpha=0.2, color="#2A9D8F")
axes[2].set_ylabel("RSI (14)"); axes[2].set_ylim(0, 100); axes[2].legend(fontsize=9)
axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.savefig("screenshots/01_price_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 01_price_overview.png")

# ── 2. Correlation Heatmap ────────────────────────────────────────────────────
cols = ["Close","SMA_20","SMA_50","RSI_14","MACD","BB_Width","ATR_14","Daily_Return","Volatility_20"]
corr = df[cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("screenshots/02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 02_correlation_heatmap.png")

# ── 3. Predictions vs Actual ──────────────────────────────────────────────────
fig, axes = plt.subplots(len(preds), 1, figsize=(14, 4*len(preds)), sharex=True)
fig.suptitle("Predicted vs Actual Stock Price — Test Set", fontsize=14, fontweight="bold")

for ax, (name, y_pred_sc) in zip(axes, preds.items()):
    predicted = inv(y_pred_sc)
    color     = PALETTE.get(name, "#888888")
    ax.plot(test_dates, actual,    color="#2E86AB", lw=2.0, label="Actual",  alpha=0.9)
    ax.plot(test_dates, predicted, color=color,     lw=1.8, label=name,      alpha=0.85, linestyle="--")
    ax.fill_between(test_dates, actual, predicted,  alpha=0.08, color=color)
    ax.set_ylabel("Price ($)"); ax.set_title(name, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.savefig("screenshots/03_predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 03_predictions.png")

# ── 4. Model Comparison ───────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
metrics    = ["MAE","RMSE","MAPE","R2","DA"]
colors4    = ["#2E86AB","#E63946","#2A9D8F","#F4A261","#A8DADC"]

fig, axes = plt.subplots(1, len(metrics), figsize=(20, 6))
fig.suptitle("Model Comparison — All Metrics", fontsize=14, fontweight="bold")

for ax, metric, color in zip(axes, metrics, colors4):
    vals  = results_df[metric].values
    names = results_df["model"].values
    bars  = ax.bar(names, vals, color=color, alpha=0.85, edgecolor="white")
    ax.set_title(metric, fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.01,
                f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig("screenshots/04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 04_model_comparison.png")

# ── 5. Volatility Analysis ────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9))
fig.suptitle("AAPL — Volatility Analysis", fontsize=14, fontweight="bold")

returns = df["Daily_Return"].dropna() * 100
axes[0].hist(returns, bins=80, color="#2E86AB", alpha=0.75, edgecolor="white")
axes[0].axvline(returns.mean(), color="#E63946", lw=2, label=f"Mean: {returns.mean():.3f}%")
axes[0].axvline(returns.mean()+2*returns.std(), color="#F4A261", lw=1.5, linestyle="--",
                label=f"+2σ: {returns.mean()+2*returns.std():.2f}%")
axes[0].axvline(returns.mean()-2*returns.std(), color="#F4A261", lw=1.5, linestyle="--",
                label=f"-2σ: {returns.mean()-2*returns.std():.2f}%")
axes[0].set_title("Daily Returns Distribution", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Daily Return (%)"); axes[0].set_ylabel("Frequency")
axes[0].legend(); axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

axes[1].plot(df.index, df["Volatility_20"]*100, color="#2E86AB", lw=1.5, label="20-day Rolling Vol")
axes[1].fill_between(df.index, 0, df["Volatility_20"]*100, alpha=0.15, color="#2E86AB")
axes[1].set_title("20-Day Rolling Volatility", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Date"); axes[1].set_ylabel("Volatility (%)")
axes[1].legend(); axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.savefig("screenshots/05_volatility.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 05_volatility.png")

# ── 6. MACD Chart ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("AAPL — MACD & Price Action", fontsize=14, fontweight="bold")

axes[0].plot(df.index, df["Close"], color="#2E86AB", lw=1.8, label="Close")
axes[0].set_ylabel("Price ($)"); axes[0].legend()
axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

axes[1].plot(df.index, df["MACD"],        color="#2E86AB", lw=1.5, label="MACD")
axes[1].plot(df.index, df["MACD_Signal"], color="#E63946", lw=1.5, linestyle="--", label="Signal")
macd_hist = df["MACD"] - df["MACD_Signal"]
axes[1].bar(df.index, macd_hist,
            color=["#2A9D8F" if v >= 0 else "#E63946" for v in macd_hist],
            alpha=0.4, width=1, label="Histogram")
axes[1].set_ylabel("MACD"); axes[1].legend()
axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.tight_layout()
plt.savefig("screenshots/06_macd.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 06_macd.png")

# ── 7. Interactive Plotly Dashboard ───────────────────────────────────────────
fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        "AAPL Price History + Bollinger Bands",
        "Predicted vs Actual (Test Set)",
        "RSI (14)", "MACD",
        "Daily Returns Distribution",
        "20-Day Rolling Volatility",
    ),
    vertical_spacing=0.10, horizontal_spacing=0.07,
)

# Price + Bollinger
fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                         line=dict(color="#2E86AB", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                         line=dict(color="#F4A261", width=1, dash="dot")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                         line=dict(color="#E63946", width=1, dash="dash")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                         line=dict(color="#2A9D8F", width=1, dash="dash"),
                         fill="tonexty", fillcolor="rgba(46,134,171,0.08)"), row=1, col=1)

# Predictions
fig.add_trace(go.Scatter(x=test_dates, y=actual, name="Actual",
                         line=dict(color="#2E86AB", width=2.5)), row=1, col=2)
for name, y_pred_sc in preds.items():
    predicted = inv(y_pred_sc)
    color = PALETTE.get(name, "#888")
    fig.add_trace(go.Scatter(x=test_dates, y=predicted, name=name,
                             line=dict(color=color, width=1.8, dash="dash")), row=1, col=2)

# RSI
fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI",
                         line=dict(color="#A8DADC", width=1.5), showlegend=False), row=2, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="#E63946", row=2, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="#2A9D8F", row=2, col=1)

# MACD
fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                         line=dict(color="#2E86AB", width=1.5), showlegend=False), row=2, col=2)
fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                         line=dict(color="#E63946", width=1.5, dash="dot"), showlegend=False), row=2, col=2)

# Returns hist
fig.add_trace(go.Histogram(x=df["Daily_Return"]*100, nbinsx=80, name="Returns",
                           marker_color="#2E86AB", opacity=0.75, showlegend=False), row=3, col=1)

# Volatility
fig.add_trace(go.Scatter(x=df.index, y=df["Volatility_20"]*100, name="Volatility",
                         fill="tozeroy", line=dict(color="#2E86AB", width=1.5),
                         fillcolor="rgba(46,134,171,0.15)", showlegend=False), row=3, col=2)

fig.update_layout(
    title=dict(text="AAPL — Stock Prediction Interactive Dashboard",
               font=dict(size=18), x=0.5),
    height=950, template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    font=dict(family="Arial", size=11),
)

fig.write_html("screenshots/07_interactive_dashboard.html")
print("Saved 07_interactive_dashboard.html")

print("\nAll charts generated successfully!")
print(pd.DataFrame(results).to_string(index=False))
