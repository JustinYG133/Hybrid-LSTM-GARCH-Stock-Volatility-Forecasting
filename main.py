# ============================================================
# Hybrid LSTM-GARCH Stock Volatility Forecasting
# CORRECTED VERSION — No Target Misalignment, No Data Leakage
# ============================================================
import warnings; warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import yfinance as yf

# ============================================================
# 0. SETTINGS
# ============================================================
TICKER     = "^SPX"
START      = "2015-01-01"
END        = "2024-12-31"
SEQ_LEN    = 20          # LSTM lookback window
RV_WINDOW  = 20          # Realized Volatility rolling window
TRAIN_RATIO = 0.80       # 80% train, 20% test — strict cut
EPOCHS     = 100
BATCH      = 32
np.random.seed(42)

# ============================================================
# 1. DOWNLOAD & PREPARE BASE DATA
# ============================================================
print("=" * 55)
print("Downloading data...")
raw = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
df  = raw[['Close']].copy().dropna()
df['Return'] = df['Close'].pct_change() * 100
df.dropna(inplace=True)

# ---- TRUE TARGET: next-day Realized Volatility ----
# RV_t = rolling std of returns over past 20 days
# Shift by -1 so we are PREDICTING tomorrow's RV
df['RV'] = df['Return'].rolling(RV_WINDOW).std()
df['RV_next'] = df['RV'].shift(-1)   # <-- TARGET (future, not current)
df.dropna(inplace=True)

print(f"Total samples after cleaning: {len(df)}")

# ============================================================
# 2. STRICT TRAIN / TEST SPLIT  (no leakage across boundary)
# ============================================================
split_idx = int(len(df) * TRAIN_RATIO)
train_df  = df.iloc[:split_idx].copy()
test_df   = df.iloc[split_idx:].copy()

print(f"Train: {train_df.index[0].date()} → {train_df.index[-1].date()} ({len(train_df)} days)")
print(f"Test : {test_df.index[0].date()}  → {test_df.index[-1].date()}  ({len(test_df)} days)")

# ============================================================
# 3. ROLLING GARCH — fit ONLY on expanding train window
#    For each test day t, GARCH is fit on data[0 : train_end + t]
#    → zero look-ahead bias
# ============================================================
print("\nRunning rolling GARCH (expanding window) — this takes ~1–2 min...")

all_returns = df['Return'].values
all_index   = df.index

garch_vol_all = np.full(len(df), np.nan)

# Fill GARCH vol for training set (fit once on full train set)
train_returns = train_df['Return'].values
gm = arch_model(train_returns, vol='Garch', p=1, q=1, dist='normal', mean='Constant')
gm_fit = gm.fit(disp='off')
garch_vol_all[:split_idx] = gm_fit.conditional_volatility

# Rolling forecast for test set: each step fits up to day (split_idx + i)
for i in range(len(test_df)):
    expanding_ret = all_returns[:split_idx + i + 1]
    try:
        gm_i   = arch_model(expanding_ret, vol='Garch', p=1, q=1,
                             dist='normal', mean='Constant')
        gm_fit_i = gm_i.fit(disp='off', show_warning=False)
        fcast    = gm_fit_i.forecast(horizon=1)
        garch_vol_all[split_idx + i] = np.sqrt(fcast.variance.values[-1, 0])
    except Exception:
        garch_vol_all[split_idx + i] = garch_vol_all[split_idx + i - 1]

    if i % 50 == 0:
        print(f"  Rolling GARCH: {i}/{len(test_df)} test steps done...")

df['GARCH_Vol'] = garch_vol_all
df.dropna(inplace=True)

# Re-split after GARCH col added (same boundary)
split_idx2 = int(len(df) * TRAIN_RATIO)
train_df = df.iloc[:split_idx2].copy()
test_df  = df.iloc[split_idx2:].copy()

# ============================================================
# 4. FEATURE ENGINEERING & LSTM SEQUENCES
#    Scaler fit ONLY on train_df → applied to test_df
# ============================================================
feature_cols = ['Return', 'GARCH_Vol', 'RV']
target_col   = 'RV_next'   # TRUE future realized volatility

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# Fit scalers on TRAIN only
X_train_raw = scaler_X.fit_transform(train_df[feature_cols].values)
y_train_raw = scaler_y.fit_transform(train_df[[target_col]].values)

# Transform TEST using train scaler (no leakage)
X_test_raw  = scaler_X.transform(test_df[feature_cols].values)
y_test_raw  = scaler_y.transform(test_df[[target_col]].values)

def make_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

# Sequences built POST-split (no boundary leakage)
X_tr, y_tr = make_sequences(X_train_raw, y_train_raw, SEQ_LEN)
X_te, y_te = make_sequences(X_test_raw,  y_test_raw,  SEQ_LEN)

print(f"\nLSTM train sequences: {len(X_tr)}  |  test sequences: {len(X_te)}")

# ============================================================
# 5. BUILD & TRAIN LSTM
# ============================================================
print("\nTraining LSTM...")
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, len(feature_cols))),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.summary()

es = EarlyStopping(patience=12, restore_best_weights=True)
history = model.fit(
    X_tr, y_tr,
    validation_split=0.1,
    epochs=EPOCHS, batch_size=BATCH,
    callbacks=[es], verbose=1
)

# ============================================================
# 6. PREDICTIONS & METRICS
# ============================================================
def inv(arr):
    return scaler_y.inverse_transform(arr).flatten()

y_true      = inv(y_te)
y_pred_lstm = inv(model.predict(X_te))

# GARCH standalone: use rolling GARCH vol from test set as 1-step forecast
garch_pred  = test_df['GARCH_Vol'].values[SEQ_LEN:]

# Hybrid: weighted combination
y_hybrid = 0.5 * y_pred_lstm + 0.5 * garch_pred

# Naïve baseline: yesterday's RV (sanity check)
naive_pred = test_df['RV'].values[SEQ_LEN:]

def metrics(name, true, pred):
    rmse = np.sqrt(mean_squared_error(true, pred))
    mae  = mean_absolute_error(true, pred)
    print(f"  {name:<25} RMSE={rmse:.4f}  MAE={mae:.4f}")
    return rmse, mae

print("\n=== Model Performance (Target = Future Realized Vol) ===")
rn, mn = metrics("Naïve (yesterday RV)",  y_true, naive_pred)
r1, m1 = metrics("GARCH(1,1) Rolling",    y_true, garch_pred)
r2, m2 = metrics("LSTM",                  y_true, y_pred_lstm)
r3, m3 = metrics("Hybrid LSTM-GARCH",     y_true, y_hybrid)

# ============================================================
# 7. FIGURES
# ============================================================
print("\nGenerating figures...")
plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})
C = {'actual':'#2C3E50','garch':'#E74C3C','lstm':'#3498DB',
     'hybrid':'#2ECC71','naive':'#BDC3C7'}

# ---- Figure 1: Price + Return ----
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
axes[0].plot(df.index, df['Close'], color=C['actual'], linewidth=0.8)
axes[0].set_title(f'{TICKER} Closing Price (2015–2024)', fontweight='bold')
axes[0].set_ylabel('Index Level')
axes[0].grid(alpha=0.3)
axes[1].bar(df.index, df['Return'], color='#8E44AD', alpha=0.5, width=0.8)
axes[1].axhline(0, color='black', linewidth=0.6, linestyle='--')
axes[1].set_title('Daily Returns (%)', fontweight='bold')
axes[1].set_ylabel('Return (%)')
axes[1].grid(alpha=0.3)
fig.tight_layout(pad=2)
plt.savefig('fig1_price_return.png', bbox_inches='tight')
plt.close()

# ---- Figure 2: Rolling GARCH Vol vs Realized Vol ----
fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(df.index, df['GARCH_Vol'], alpha=0.35, color=C['garch'], label='GARCH(1,1) Conditional Vol')
ax.plot(df.index, df['RV'], color=C['actual'], linewidth=0.8, alpha=0.9, label='20-day Realized Vol')
ax.axvline(df.index[split_idx2], color='navy', linestyle='--', linewidth=1.5, label='Train/Test Split')
ax.set_title('Rolling GARCH(1,1) Volatility vs Realized Volatility', fontweight='bold')
ax.set_ylabel('Volatility (%)')
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig('fig2_garch_vol.png', bbox_inches='tight')
plt.close()

# ---- Figure 3: LSTM Training Loss ----
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(history.history['loss'],     color=C['lstm'],  linewidth=2, label='Train Loss')
ax.plot(history.history['val_loss'], color='#E67E22',  linewidth=2, linestyle='--', label='Val Loss')
ax.set_title('LSTM Training & Validation Loss (MSE)', fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig('fig3_lstm_loss.png', bbox_inches='tight')
plt.close()

# ---- Figure 4: Prediction Comparison ----
test_dates = test_df.index[SEQ_LEN:]
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test_dates, y_true,       color=C['actual'], linewidth=1.8, label='Actual Future RV',   zorder=5)
ax.plot(test_dates, garch_pred,   color=C['garch'],  linewidth=1.2, linestyle='--', label='GARCH(1,1)')
ax.plot(test_dates, y_pred_lstm,  color=C['lstm'],   linewidth=1.2, linestyle='-.', label='LSTM')
ax.plot(test_dates, y_hybrid,     color=C['hybrid'], linewidth=1.8, label='Hybrid LSTM-GARCH',  zorder=4)
ax.plot(test_dates, naive_pred,   color=C['naive'],  linewidth=0.9, linestyle=':', label='Naïve Baseline')
ax.set_title('Volatility Forecast vs Actual Realized Volatility (Test Set)', fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('Realized Volatility (%)')
ax.legend(loc='upper right'); ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig('fig4_prediction_comparison.png', bbox_inches='tight')
plt.close()

# ---- Figure 5: RMSE / MAE Bar Chart ----
model_names = ['Naïve', 'GARCH(1,1)', 'LSTM', 'Hybrid\nLSTM-GARCH']
rmses = [rn, r1, r2, r3]
maes  = [mn, m1, m2, m3]
x = np.arange(len(model_names)); w = 0.35
bar_colors_r = ['#BDC3C7','#E74C3C','#3498DB','#2ECC71']
bar_colors_m = ['#95A5A6','#C0392B','#2980B9','#27AE60']

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - w/2, rmses, w, color=bar_colors_r, alpha=0.88, edgecolor='black', label='RMSE')
b2 = ax.bar(x + w/2, maes,  w, color=bar_colors_m, alpha=0.88, edgecolor='black', label='MAE')
for b in b1: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.001, f'{b.get_height():.4f}', ha='center', fontsize=9)
for b in b2: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.001, f'{b.get_height():.4f}', ha='center', fontsize=9)
ax.set_title('Model Performance: RMSE & MAE (Lower = Better)', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylabel('Forecast Error')
ax.legend(); ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
plt.savefig('fig5_model_comparison.png', bbox_inches='tight')
plt.close()

# ---- Figure 6: Scatter — Predicted vs Actual ----
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
pairs = [('GARCH(1,1)', garch_pred, C['garch']),
         ('LSTM',        y_pred_lstm, C['lstm']),
         ('Hybrid',      y_hybrid,    C['hybrid'])]
for ax, (name, pred, col) in zip(axes, pairs):
    ax.scatter(y_true, pred, alpha=0.4, color=col, s=12)
    lim = [min(y_true.min(), pred.min()), max(y_true.max(), pred.max())]
    ax.plot(lim, lim, 'k--', linewidth=1, label='Perfect Fit')
    ax.set_title(name, fontweight='bold')
    ax.set_xlabel('Actual RV')
    ax.set_ylabel('Predicted RV')
    ax.legend(); ax.grid(alpha=0.3)
fig.suptitle('Predicted vs Actual Realized Volatility', fontweight='bold', fontsize=13)
fig.tight_layout()
plt.savefig('fig6_scatter.png', bbox_inches='tight')
plt.close()

print("\n✅ All done! 6 figures saved:")
for i in range(1, 7):
    label = ['Price & Returns', 'GARCH Vol', 'LSTM Loss',
             'Prediction Comparison ⭐', 'RMSE/MAE Bar Chart ⭐', 'Scatter Plot'][i-1]
    print(f"   fig{i}_{['price_return','garch_vol','lstm_loss','prediction_comparison','model_comparison','scatter'][i-1]}.png  →  {label}")