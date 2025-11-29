# -*- coding: utf-8 -*-
"""Ritik_Patel

# Designing Neural Networks for Stock Prices Prediction
## Name: Ritik Sanjay Patel
#### 
Downloading Libraries:
- pip install pytorch torchvision torchaudio cpuonly -c pytorch -y
- pip install matplotlib numpy -y
- pip install seaborn tqdm tensorflow
- pip install scikit-learn

Downloading Dataset:
- pip install yfinance


# Importing Libraries
"""
import os
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import time as tm
import datetime as dt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from collections import deque

from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout, Input
from pandas.tseries.offsets import BDay

# ---------------------------
# Setup output folder
# ---------------------------
os.makedirs('outputs', exist_ok=True)

"""# Reading And Understanding Data"""

stock='AAPL'  # AAPL is for apple company
start_date = "2012-01-01"      # start Date
end_date = "2025-09-30"  # end date

"""The varibale stock contains the company code like for apple its AAPL
I have taken the stock price form 2019-01-01 to 2025-09-30 which is more than 5 years.
"""

# Downloading data from yahoo finance
df= yf.download(stock, start=start_date, end=end_date, auto_adjust=True,interval='1d')
df.head()

plt.figure(figsize=(9,4))
plt.plot(df.index, df['Close'])
plt.title(f"{stock} Closing Price")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.tight_layout()
filename = f"plot_1.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

print(df)

"""# EDA"""

df.info()

df.isnull().sum()

"""Dataset has no null values"""

df.describe()

df.columns = [col[0] for col in df.columns] # Fixing multi index columns which is Ticker AAPL
df.head()

plt.figure(figsize=(10,5))
plt.plot(df.index, df['Open'], label='Open', alpha=0.6)
plt.plot(df.index, df['High'], label='High', alpha=0.6)
plt.plot(df.index, df['Low'], label='Low', alpha=0.6)
plt.plot(df.index, df['Close'], label='Close', alpha=0.9)
plt.title('Apple Stock Price Trends (2019–2025)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.tight_layout()
filename = f"plot_2.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""- The graph shows overall upward trend. It steadily increases from 2012 to 2025 showing long term growth in apples stock price. There is a noticable decline in early 2020 and late 2024.
- All price line 'Open', 'High', 'Low', and 'Close' move almost identically, meaning they are highly correlated.
- The gap between High and Low price each day is narrow which means moderate daily volatility.
"""

plt.figure(figsize=(10,4))
plt.bar(df.index, df['Volume'], color='gray')
plt.title('Trading Volume Over Time (AAPL)')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.tight_layout()
filename = f"plot_3.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""There aer high volume sparks in 2012 and 2013 which are gradualy decreasing after 2020 indicating reduced speculative behavior or stabilized investor interest."""

corr = df.corr()
print(corr)

import seaborn as sns
plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix (AAPL)')
filename = f"plot_4.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""- Strong positive correlation between Open, High, Low, and Close confirms that all price features move together.
- Negative correlation of -0.53 between Volume and prices indicates that when prices go up, trading volume tends to fall slightly.
- Red–blue color contrast clearly visualizes that price features behave similarly, while volume behaves differently.
"""

# Let's preliminary see our data on the graphic
plt.style.use(style='ggplot')
plt.figure(figsize=(16,10))
plt.plot(df['Close'][-200:])
plt.xlabel("days")
plt.ylabel("price")
plt.legend([f'Actual price for {stock}'])
filename = f"plot_5.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""I have plotted the most recent 200 trading days of Apple’s (AAPL) closing prices, covering roughly late 2024 to late 2025.
- The price shows several ups and downs, indicating high short-term volatility — common in recent market years.
- A noticeable dip is visible where AAPL’s price drops close to $180 before rebounding.
- From May 2025 onwards, the price recovers strongly
"""

df = df.drop(['High', 'Low', 'Open', 'Volume'], axis=1)

"""I am going to use only Close column from the dataset because:
- It represents the actual price investors care about.
- It’s highly correlated with Open, High, and Low.
- It also will simplify the math for my NumPy network.
"""

# creating the column 'date' based on index column
df['date'] = df.index

df.head()

"""# Rescaling the Feature"""

scaler= MinMaxScaler(feature_range=(0, 1))
df['Close']= scaler.fit_transform(df['Close'].values.reshape(-1,1))

"""I am going to build LSTM, Vanilla RNN and MLP models so I need to scale the data as ML algorithms works much better with scaled data rather than regular data."""

df.head()

df

"""# MLP Model Building"""

LOOKBACK = 10                # number of past days as input
HORIZON  = 5                 # predict next 5 days directly

def make_windows(close_series, lookback=LOOKBACK, horizon=HORIZON):
    """
    Build window function of length `lookback` to predict the next `horizon` values.
    This function will return:
      X: shape (n_samples, lookback, 1)
      Y: shape (n_samples, horizon)
    """
    close_vals = np.asarray(close_series, dtype=np.float32).reshape(-1, 1)
    X, Y = [], []
    for i in range(len(close_vals) - lookback - horizon + 1):
        x_win = close_vals[i : i + lookback]                  # (lookback, 1)
        y_win = close_vals[i + lookback : i + lookback + horizon].ravel()  # (horizon,)
        X.append(x_win)
        Y.append(y_win)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    return X, Y

# Building dataset
X, Y = make_windows(df['Close'], LOOKBACK, HORIZON)

# Time-based split (e.g., last 20% for validation)
split_idx = int(0.8 * len(X))
X_train, Y_train = X[:split_idx], Y[:split_idx]
X_val,   Y_val   = X[split_idx:], Y[split_idx:]

"""I have used 80% of data for training and 20% of data for testing purpose."""

X_train_flat = X_train.reshape(X_train.shape[0], LOOKBACK)
X_val_flat   = X_val.reshape(X_val.shape[0], LOOKBACK)

"""As MLP model except the flat features thats' why I have flatten the lookback dimension using reshape() and shape() functions."""

# Creating an MLP model
def build_mlp(input_dim=LOOKBACK, horizon=HORIZON):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(24, activation='relu'),
        Dropout(0.5),
        Dense(horizon)  # linear output for regression
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

mlp = build_mlp(LOOKBACK, HORIZON)
history = mlp.fit(
    X_train_flat, Y_train,
    validation_data=(X_val_flat, Y_val),
    epochs=40,
    batch_size=32,
    verbose=1
)

# Fit-range evaluation using backtest
Y_val_pred = mlp.predict(X_val_flat)

# Inverse transform back to USD for metrics/plots
# I have to inverse-transform each horizon column separately
def inverse_each_column(y_scaled, scaler):
    out = []
    for h in range(y_scaled.shape[1]):
        col = y_scaled[:, h].reshape(-1, 1)
        out.append(scaler.inverse_transform(col).ravel())
    return np.vstack(out).T

Y_val_usd      = inverse_each_column(Y_val, scaler)
Y_val_pred_usd = inverse_each_column(Y_val_pred, scaler)

# Compute metrics per horizon (MAE/RMSE for t+1..t+5)
for h in range(HORIZON):
    mae = mean_absolute_error(Y_val_usd[:, h], Y_val_pred_usd[:, h])
    rmse = np.sqrt(mean_squared_error(Y_val_usd[:, h], Y_val_pred_usd[:, h]))
    print(f"H+{h+1}: MAE = {mae:.2f}, RMSE = {rmse:.2f}")

overall_mae  = mean_absolute_error(Y_val_usd.flatten(), Y_val_pred_usd.flatten())
overall_rmse = np.sqrt(mean_squared_error(Y_val_usd.flatten(), Y_val_pred_usd.flatten()))
print(f"Overall (H+1..H+5): MAE = {overall_mae:.2f}, RMSE = {overall_rmse:.2f}")

# Calculating the Directional accuracy for the next day (H+1) on validation
# For this I need the value corresponding "last close" prior to each Y_val row:
val_start_idx = split_idx + LOOKBACK  # first target uses close at this index as t
last_closes_val = df['Close'].values[val_start_idx - 1 : val_start_idx - 1 + len(Y_val)]  # scaled
last_closes_val_usd = scaler.inverse_transform(last_closes_val.reshape(-1,1)).ravel()

actual_dir = np.sign(Y_val_usd[:, 0]  - last_closes_val_usd)
pred_dir   = np.sign(Y_val_pred_usd[:, 0] - last_closes_val_usd)
dir_acc = (actual_dir == pred_dir).mean() * 100.0
print(f"Directional Accuracy (H+1): {dir_acc:.2f}%")

"""The model gussed the correct up down moment around 50% which is typica for a linear feed-forward baseline as direction improves
with the base mode like rnn and lstm
"""

# Plotting recent history + fitted preds (H+1) and a 5-day future forecast

# Vizulsing H1 on the historic data
val_indices = np.arange(val_start_idx, val_start_idx + len(Y_val))  # indices in df that correspond to H+1 targets

plot_df = df[['Close']].copy()
plot_df['Close_USD'] = scaler.inverse_transform(plot_df[['Close']])  # for a readable y-axis

plot_df['MLP_H1_pred'] = np.nan
plot_df.loc[plot_df.index[val_indices], 'MLP_H1_pred'] = Y_val_pred_usd[:, 0]

# Upcoming five days prediction
last_window_scaled = df['Close'].values[-LOOKBACK:].reshape(1, LOOKBACK)
future_pred_scaled = mlp.predict(last_window_scaled)
future_pred_usd = future_pred_scaled.reshape(-1, 1)
future_pred_usd = scaler.inverse_transform(future_pred_usd).ravel()

last_date = pd.to_datetime(plot_df.index[-1])

# next 5 business days after the last_date
future_index = pd.date_range(start=last_date + BDay(1),
                             periods=HORIZON,
                             freq='B')

future_df = pd.DataFrame({'Future_MLP': future_pred_usd}, index=future_index)

# Ploting last 200 days fro clarity purpose
plt.style.use('ggplot')
plt.figure(figsize=(16,9))

tail_n = 200
plot_segment = plot_df.tail(tail_n)

plt.plot(plot_segment.index, plot_segment['Close_USD'], label=f'Actual {stock}', linewidth=2)
plt.plot(plot_segment.index, plot_segment['MLP_H1_pred'], '--', label='MLP H+1 (fitted on val)', linewidth=1.5)
plt.plot(future_df.index, future_df['Future_MLP'], marker='o', linestyle='--', label='MLP future (next 5 days)')

plt.title(f'{stock} — MLP (Lookback={LOOKBACK})\n5-Day Direct Forecast')
plt.xlabel('Date'); plt.ylabel('Price (USD)')
plt.legend()
plt.tight_layout()
filename = f"plot_6.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

print("Next 5 business-day forecast (USD):", [round(x, 2) for x in future_pred_usd])

"""# Vanilla RNN Model Building"""

HORIZON

LOOKBACK

def make_supervised_close_only(df, lookback=10, horizon=5):
    vals = df['Close'].values.astype(np.float32)
    X, Y = [], []
    for i in range(len(vals) - lookback - horizon + 1):
        X.append(vals[i:i+lookback])
        Y.append(vals[i+lookback:i+lookback+horizon])
    X = np.array(X).reshape(-1, lookback, 1)
    Y = np.array(Y)
    return X, Y

# --- Building a simple vanilla RNN model ---
def build_simple_rnn(lookback=10, horizon=5):
    model = Sequential([
        Input(shape=(lookback, 1)),
        SimpleRNN(64, return_sequences=True),
        Dropout(0.3),
        SimpleRNN(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(horizon)  # linear outputs: H+1..H+5
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Spliting the data into train and test split
X, Y = make_supervised_close_only(df, lookback=LOOKBACK, horizon=HORIZON)
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

# Training the RNN Model
rnn = build_simple_rnn(lookback=LOOKBACK, horizon=HORIZON)
hist = rnn.fit(X_train, Y_train, validation_data=(X_val, Y_val),
               epochs=40, batch_size=32, verbose=1)

# --- Testing predcted values
Y_val_pred = rnn.predict(X_val)

def inv_col(col):
    return scaler.inverse_transform(col.reshape(-1,1)).ravel()

# Per-horizon metrics
for h in range(HORIZON):
    actual_h   = inv_col(Y_val[:, h])
    pred_h     = inv_col(Y_val_pred[:, h])
    mae  = mean_absolute_error(actual_h, pred_h)
    rmse = np.sqrt(mean_squared_error(actual_h, pred_h))
    print(f"H+{h+1}: MAE = {mae:.2f}, RMSE = {rmse:.2f}")

# Overall (all horizons flattened)
actual_all = np.concatenate([inv_col(Y_val[:, h]) for h in range(HORIZON)])
pred_all   = np.concatenate([inv_col(Y_val_pred[:, h]) for h in range(HORIZON)])
overall_mae  = mean_absolute_error(actual_all, pred_all)
overall_rmse = np.sqrt(mean_squared_error(actual_all, pred_all))
print(f"Overall (H+1..H+5): MAE = {overall_mae:.2f}, RMSE = {overall_rmse:.2f}")

# Directional accuracy on H+1
h1_actual = inv_col(Y_val[:, 0])
h1_pred   = inv_col(Y_val_pred[:, 0])
da = np.mean(np.sign(np.diff(h1_actual)) == np.sign(np.diff(h1_pred))) * 100
print(f"Directional Accuracy (H+1): {da:.2f}%")

# --- Forecast next 5 business days from latest window ---
last_win = df['Close'].values[-LOOKBACK:].reshape(1, LOOKBACK, 1)
future_scaled = rnn.predict(last_win)[0]                 # shape: (5,)
future_usd = scaler.inverse_transform(future_scaled.reshape(-1,1)).ravel()
print("Next 5 business-day forecast (USD):", np.round(future_usd, 2))

# Building an aligned series for H+1 predictions on the validation tail
tail_n = 150
plot_idx_start = max(0, len(df) - tail_n)
recent_dates = df.index[plot_idx_start:]

# Build H+1 fitted aligned to its target positions
fitted_h1_usd = np.full_like(df['Close'].values, fill_value=np.nan, dtype=float)
offset = LOOKBACK + split
fitted_h1_usd[offset:offset+len(Y_val_pred)] = inv_col(Y_val_pred[:, 0])

# Combine into a plotting frame
plot_df = pd.DataFrame({
    'Actual_USD': scaler.inverse_transform(df['Close'].values.reshape(-1,1)).ravel(),
    'Fitted_H1_USD': fitted_h1_usd
}, index=df.index)

last_date = plot_df.index[-1]
future_index = pd.bdate_range(last_date, periods=HORIZON+1)[1:]  # next 5 biz days

plt.figure(figsize=(14,8))
plt.plot(plot_df.loc[recent_dates, 'Actual_USD'], label='Actual AAPL', color='tab:red')
plt.plot(plot_df.loc[recent_dates, 'Fitted_H1_USD'], '--', label='RNN H+1 (val fit)', linewidth=1)
plt.scatter(future_index, future_usd, color='tab:purple', label='RNN future (next 5d)')
plt.title(f"AAPL — Vanilla RNN (Lookback={LOOKBACK})\n5-Day Direct Forecast")
plt.xlabel("Date"); plt.ylabel("Price (USD)")
plt.legend(); plt.grid(True); filename = f"plot_7.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""# Model Building Using LSTM"""

# Building an LSTM model
def build_lstm_direct(lookback=10, horizon=5):
    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(64, return_sequences=False),
        Dropout(0.1),
        Dense(32, activation='relu'),
        Dense(horizon)  # linear outputs: H+1..H+5
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Splitting the data into train and test split
X, Y = make_supervised_close_only(df, lookback=LOOKBACK, horizon=HORIZON)
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

# --- Train ---
lstm = build_lstm_direct(lookback=LOOKBACK, horizon=HORIZON)
hist = lstm.fit(X_train, Y_train,
                validation_data=(X_val, Y_val),
                epochs=40, batch_size=32, verbose=1)

# Testing the predicted values
Y_val_pred = lstm.predict(X_val, verbose=0)

def inv_col(col):
    return scaler.inverse_transform(col.reshape(-1,1)).ravel()

# Per-horizon metrics
for h in range(HORIZON):
    actual_h = inv_col(Y_val[:, h])
    pred_h   = inv_col(Y_val_pred[:, h])
    mae  = mean_absolute_error(actual_h, pred_h)
    rmse = np.sqrt(mean_squared_error(actual_h, pred_h))
    print(f"H+{h+1}: MAE = {mae:.2f}, RMSE = {rmse:.2f}")

# Overall horizons
actual_all = np.concatenate([inv_col(Y_val[:, h]) for h in range(HORIZON)])
pred_all   = np.concatenate([inv_col(Y_val_pred[:, h]) for h in range(HORIZON)])
overall_mae  = mean_absolute_error(actual_all, pred_all)
overall_rmse = np.sqrt(mean_squared_error(actual_all, pred_all))
print(f"Overall (H+1..H+5): MAE = {overall_mae:.2f}, RMSE = {overall_rmse:.2f}")

# Calculating Directional accuracy using H+1
h1_actual = inv_col(Y_val[:, 0])
h1_pred   = inv_col(Y_val_pred[:, 0])
da = np.mean(np.sign(np.diff(h1_actual)) == np.sign(np.diff(h1_pred))) * 100
print(f"Directional Accuracy (H+1): {da:.2f}%")

# Forecast next five business days
last_win = df['Close'].values[-LOOKBACK:].reshape(1, LOOKBACK, 1)
future_scaled = lstm.predict(last_win, verbose=0)[0]          # shape: (5,)
future_usd    = scaler.inverse_transform(future_scaled.reshape(-1,1)).ravel()
print("Next 5 business-day forecast (USD):", np.round(future_usd, 2))

# Plotting the actual, h+1 and predicted values
tail_n = 150
plot_idx_start = max(0, len(df) - tail_n)
recent_dates = df.index[plot_idx_start:]

# H+1
fitted_h1_usd = np.full_like(df['Close'].values, fill_value=np.nan, dtype=float)
offset = LOOKBACK + split  # first H+1 target index for validation
fitted_h1_usd[offset:offset+len(Y_val_pred)] = inv_col(Y_val_pred[:, 0])

plot_df = pd.DataFrame({
    'Actual_USD': scaler.inverse_transform(df['Close'].values.reshape(-1,1)).ravel(),
    'Fitted_H1_USD': fitted_h1_usd
}, index=df.index)

last_date = plot_df.index[-1]
future_index = pd.bdate_range(last_date, periods=HORIZON+1)[1:]  # next 5 biz days

plt.figure(figsize=(14,8))
plt.plot(plot_df.loc[recent_dates, 'Actual_USD'], label=f'Actual {stock}', color='tab:red')
plt.plot(plot_df.loc[recent_dates, 'Fitted_H1_USD'], '--', label='LSTM H+1 (val fit)', linewidth=1)
plt.scatter(future_index, future_usd, color='tab:purple', label='LSTM future (next 5d)')
plt.title(f"{stock} — LSTM (Lookback={LOOKBACK})\n5-Day Direct Forecast")
plt.xlabel("Date"); plt.ylabel("Price (USD)")
plt.legend(); plt.grid(True); filename = f"plot_8.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""# Comparing MLP, RNN and LSTM Models"""

# inverse-transform each horizon column back to USD
def inverse_each_column(arr2d, scaler):
    out = []
    for h in range(arr2d.shape[1]):
        out.append(scaler.inverse_transform(arr2d[:, h].reshape(-1,1)).ravel())
    return np.vstack(out).T

# Get true Y (USD) for validation
Y_val_usd = inverse_each_column(Y_val, scaler)

X_val_mlp  = X_val.reshape(X_val.shape[0], LOOKBACK)
X_val_seq  = X_val

"""X_val_mlp is in 2D form for the MLP model whereas
X_val_seq is in 3D form for the rnn and lstm models
"""

preds = {}
preds['MLP']  = inverse_each_column(mlp.predict(X_val_mlp, verbose=0),  scaler)
preds['RNN']  = inverse_each_column(rnn.predict(X_val_seq,  verbose=0),  scaler)
preds['LSTM'] = inverse_each_column(lstm.predict(X_val_seq, verbose=0),  scaler)

rows = []
for name, pred_usd in preds.items():
    y_true = Y_val_usd[:, 0]
    y_pred = pred_usd[:, 0]
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-8, None))) * 100
    r2   = r2_score(y_true, y_pred)
    rows.append({'model': name, 'horizon': 1, 'MAE': mae, 'RMSE': rmse, 'MAPE%': mape, 'R2': r2})

metrics_h1 = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
pd.options.display.float_format = '{:,.6f}'.format
print(metrics_h1)

rows = []
for name, pred_usd in preds.items():
    y_true_all = Y_val_usd.reshape(-1)
    y_pred_all = pred_usd.reshape(-1)
    rows.append({
        'model': name, 'horizon': '1..5',
        'MAE': mean_absolute_error(y_true_all, y_pred_all),
        'RMSE': np.sqrt(mean_squared_error(y_true_all, y_pred_all)),
        'MAPE%': np.mean(np.abs((y_true_all - y_pred_all) / np.clip(y_true_all, 1e-8, None))) * 100,
        'R2': r2_score(y_true_all, y_pred_all)
    })
metrics_overall = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
print('Overall Performance:\n')
print(metrics_overall)

# --- recreate 5-day forecast arrays from each trained model ---
last_win = df['Close'].values[-LOOKBACK:].reshape(1, LOOKBACK, 1)

# MLP expects 2D input (flattened)
future_scaled_mlp = mlp.predict(last_win.reshape(1, LOOKBACK), verbose=0).ravel()
future_usd_mlp = scaler.inverse_transform(future_scaled_mlp.reshape(-1,1)).ravel()

# RNN expects 3D input
future_scaled_rnn = rnn.predict(last_win, verbose=0).ravel()
future_usd_rnn = scaler.inverse_transform(future_scaled_rnn.reshape(-1,1)).ravel()

# LSTM expects 3D input
future_scaled_lstm = lstm.predict(last_win, verbose=0).ravel()
future_usd_lstm = scaler.inverse_transform(future_scaled_lstm.reshape(-1,1)).ravel()

print("Forecast arrays recreated:")
print("MLP :", np.round(future_usd_mlp, 2))
print("RNN :", np.round(future_usd_rnn, 2))
print("LSTM:", np.round(future_usd_lstm, 2))

# Plot recent actual + 3 forecast paths
tail_n = 160
actual_usd = scaler.inverse_transform(df['Close'].values.reshape(-1,1)).ravel()
plt.figure(figsize=(14,8))
plt.plot(df.index[-tail_n:], actual_usd[-tail_n:], color='tab:red', label='Actual AAPL', linewidth=2)

plt.plot(future_index, future_usd_mlp,  marker='o', linestyle='--', label='MLP forecast (5d)')
plt.plot(future_index, future_usd_rnn,  marker='o', linestyle='--', label='RNN forecast (5d)')
plt.plot(future_index, future_usd_lstm, marker='o', linestyle='--', label='LSTM forecast (5d)')

plt.title('AAPL — Next 5 Business Days: MLP vs RNN vs LSTM')
plt.xlabel('Date'); plt.ylabel('Price (USD)')
plt.grid(True); plt.legend(); plt.tight_layout(); filename = f"plot_9.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

"""# Comparision Conclusion
Hence LSTM is my best Model

# Building LSTM Model from Scratch
"""

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def dsigmoid(y):
    # derivative of sigmoid wrt output: (y = sigmoid(x))
    return y * (1 - y)

def dtanh(y):
    # derivative of tanh wrt output: (y = tanh(x))
    return 1 - y ** 2


# LSTM Cell along with Forward and Backward processing
class LSTMCellScratch:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Initialize weights for all 4 gates
        concat_len = input_size + hidden_size
        self.Wf = np.random.randn(hidden_size, concat_len) * 0.1
        self.Wi = np.random.randn(hidden_size, concat_len) * 0.1
        self.Wc = np.random.randn(hidden_size, concat_len) * 0.1
        self.Wo = np.random.randn(hidden_size, concat_len) * 0.1

        # Biases
        self.bf = np.zeros((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))

        # Output layer weights
        self.Wy = np.random.randn(output_size, hidden_size) * 0.1
        self.by = np.zeros((output_size, 1))

    # Forward pass using sequence
    def forward(self, x_seq):
        h_prev = np.zeros((self.hidden_size, 1))
        C_prev = np.zeros((self.hidden_size, 1))

        caches = []
        outputs = []

        for x_t in x_seq:
            x_t = x_t.reshape(-1, 1)
            concat = np.vstack((h_prev, x_t))

            f_t = sigmoid(self.Wf @ concat + self.bf)
            i_t = sigmoid(self.Wi @ concat + self.bi)
            C_tilde = np.tanh(self.Wc @ concat + self.bc)
            C_t = f_t * C_prev + i_t * C_tilde
            o_t = sigmoid(self.Wo @ concat + self.bo)
            h_t = o_t * np.tanh(C_t)

            y_t = self.Wy @ h_t + self.by

            caches.append((h_prev, C_prev, f_t, i_t, C_tilde, C_t, o_t, x_t, concat, h_t))
            outputs.append(y_t)

            h_prev, C_prev = h_t, C_t

        return outputs, caches, h_t, C_t

    # Backward pas
    def backward(self, dy_seq, caches, learning_rate=0.001):

        # Updates internal weights by gradient descent.

        # Initialize gradients
        dWf = np.zeros_like(self.Wf)
        dWi = np.zeros_like(self.Wi)
        dWc = np.zeros_like(self.Wc)
        dWo = np.zeros_like(self.Wo)
        dbf = np.zeros_like(self.bf)
        dbi = np.zeros_like(self.bi)
        dbc = np.zeros_like(self.bc)
        dbo = np.zeros_like(self.bo)
        dWy = np.zeros_like(self.Wy)
        dby = np.zeros_like(self.by)

        dh_next = np.zeros((self.hidden_size, 1))
        dC_next = np.zeros((self.hidden_size, 1))

        T = len(dy_seq)

        for t in reversed(range(T)):
            (h_prev, C_prev, f_t, i_t, C_tilde, C_t, o_t, x_t, concat, h_t) = caches[t]
            dy = dy_seq[t]

            # Output layer gradients
            dWy += dy @ h_t.T
            dby += dy
            dh = self.Wy.T @ dy + dh_next  # combining wiht gradient

            do = dh * np.tanh(C_t) * dsigmoid(o_t)
            dC = dh * o_t * dtanh(np.tanh(C_t)) + dC_next
            dC_tilde = dC * i_t * dtanh(C_tilde)
            di = dC * C_tilde * dsigmoid(i_t)
            df = dC * C_prev * dsigmoid(f_t)

            dC_prev = dC * f_t

            # Concatenating
            concat_grad = (
                self.Wf.T @ df
                + self.Wi.T @ di
                + self.Wc.T @ dC_tilde
                + self.Wo.T @ do
            )

            dh_prev = concat_grad[:self.hidden_size, :]
            dx = concat_grad[self.hidden_size:, :]

            # Accumulate gradients
            dWf += df @ concat.T
            dWi += di @ concat.T
            dWc += dC_tilde @ concat.T
            dWo += do @ concat.T
            dbf += df
            dbi += di
            dbc += dC_tilde
            dbo += do

            dh_next = dh_prev
            dC_next = dC_prev

        # Clip gradients
        for grad in [dWf, dWi, dWc, dWo, dWy, dbf, dbi, dbc, dbo, dby]:
            np.clip(grad, -1, 1, out=grad)

        # Update weights
        self.Wf -= learning_rate * dWf
        self.Wi -= learning_rate * dWi
        self.Wc -= learning_rate * dWc
        self.Wo -= learning_rate * dWo
        self.Wy -= learning_rate * dWy
        self.bf -= learning_rate * dbf
        self.bi -= learning_rate * dbi
        self.bc -= learning_rate * dbc
        self.bo -= learning_rate * dbo
        self.by -= learning_rate * dby

lookback = 10
data =  df['Close'].values.astype(np.float32)

X = [data[i:i+lookback] for i in range(len(data)-lookback-1)]
Y = [data[i+lookback] for i in range(len(data)-lookback-1)]

X = np.array(X).reshape(-1, lookback, 1)
Y = np.array(Y).reshape(-1, 1)

# Initializing the model
lstm_scratch = LSTMCellScratch(input_size=1, hidden_size=32, output_size=1)

# Training
epochs = 30
lr = 0.005

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(X)):
        x_seq = X[i]
        y_true = Y[i].reshape(1,1)

        # Forward
        outputs, caches, h_t, C_t = lstm_scratch.forward(x_seq)
        y_pred = outputs[-1]

        # Computing simple MSE loss
        loss = np.mean((y_pred - y_true)**2)
        total_loss += loss

        # Gradient wrt output
        dy = [2 * (y_pred - y_true) / y_true.size]

        # Backward
        lstm_scratch.backward(dy, caches, learning_rate=lr)

    print(f"Epoch {epoch+1}/{epochs}, Loss={total_loss/len(X):.6f}")

x_seq = df['Close'].values[-LOOKBACK:].reshape(LOOKBACK, 1)

# iterative 5-step forecast using scratch LSTM
future_scaled = []
x_roll = x_seq.copy()
for _ in range(HORIZON):
    outputs, caches, h_T, c_T = lstm_scratch.forward(x_roll)
    next_scaled = float(outputs[-1])               # last step prediction (scaled)
    future_scaled.append(next_scaled)
    x_roll = np.vstack([x_roll[1:], [[next_scaled]]])

future_scaled = np.array(future_scaled).reshape(-1, 1)
future_usd    = scaler.inverse_transform(future_scaled).ravel()

# dates for next 5 business days
last_date    = pd.to_datetime(df.index[-1])
future_index = pd.date_range(start=last_date + BDay(1), periods=HORIZON, freq='B')
actual_usd = scaler.inverse_transform(df['Close'].values.reshape(-1,1)).ravel()

# plot
plt.style.use('ggplot')
plt.figure(figsize=(16,9))
tail_n = 200
plt.plot(df.index[-tail_n:], actual_usd[-tail_n:], label='Actual', linewidth=2, color='tab:red')
plt.plot(future_index, future_usd, marker='o', linestyle='--',
         label='Scratch LSTM 5-Day Forecast', color='tab:purple')
plt.title('AAPL — LSTM (from scratch) 5-Day Forecast')
plt.xlabel('Date'); plt.ylabel('Price (USD)')
plt.legend(); plt.tight_layout(); filename = f"plot_10.png"
plt.savefig(os.path.join("outputs", filename), bbox_inches="tight")
plt.close()

print("Next 5 business-day forecast (USD):", [round(x, 2) for x in future_usd])

# rebuilding
data = df['Close'].values.astype(np.float32)
X = [data[i:i+LOOKBACK] for i in range(len(data)-LOOKBACK-1)]
Y = [data[i+LOOKBACK]     for i in range(len(data)-LOOKBACK-1)]
X = np.array(X).reshape(-1, LOOKBACK, 1)
Y = np.array(Y).reshape(-1, 1)

split = int(0.8 * len(X))
X_train_s, X_val_s = X[:split], X[split:]
Y_train_s, Y_val_s = Y[:split], Y[split:]

# predict H+1 for each val window
pred_val_scaled = []
for i in range(len(X_val_s)):
    outs, _, _, _ = lstm_scratch.forward(X_val_s[i])
    pred_val_scaled.append(float(outs[-1]))
pred_val_scaled = np.array(pred_val_scaled).reshape(-1,1)

# inverse to USD
y_true_usd = scaler.inverse_transform(Y_val_s)
y_pred_usd = scaler.inverse_transform(pred_val_scaled)

mae  = mean_absolute_error(y_true_usd, y_pred_usd)
rmse = np.sqrt(mean_squared_error(y_true_usd, y_pred_usd))
r2   = r2_score(y_true_usd, y_pred_usd)
print(f"Scratch LSTM — H+1 (val): MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.3f}")

"""The LSTM model implemented entirely from scratch successfully captures temporal patterns in the stock data with a high r2 value(90-97%)

All three models (MLP, RNN, and LSTM) were able to learn stock price patterns to varying degrees. Among these models, LSTM consistently performed better, showing its effectiveness in handling time-dependent financial data.
"""

