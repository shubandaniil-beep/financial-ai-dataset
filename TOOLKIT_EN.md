# Data Processing Toolkit

After running `collect.py`, process raw data with these utilities before training models.

## 1. SEC XBRL to CSV Converter

**File:** `sec_json_to_csv.py`

Transforms JSON companyfacts into flat CSV tables of fundamental data.

```bash
python3 sec_json_to_csv.py
```

**Output:** `features/AAPL_features.csv`, `features/MSFT_features.csv`, etc.

**Contents (per company):**
- `concept` — metric name (e.g., `us-gaap:Revenues`)
- `value` — numeric value
- `unit` — measurement unit (USD, shares, etc.)
- `end` — reporting date (2023-12-31)
- `filed` — filing date
- `frame` — period (FY2023, CY2023Q1, etc.)

**Example:**

```python
import pandas as pd
gaap = pd.read_csv("features/AAPL_features.csv")
revenues = gaap[gaap['concept'] == 'us-gaap:Revenues']
print(revenues[['end', 'value', 'unit']])
```

## 2. Quotes Panel Aggregator

**File:** `quotes_panel.py`

Combines individual stock CSVs into one large panel (by year).

```bash
python3 quotes_panel.py
```

**Output:** `quotes/quotes_2020.csv.gz`, `quotes/2021.csv.gz`...

**Format (Long/Panel):**

```
Date,Ticker,Open,High,Low,Close,AdjClose,Volume
2020-01-02,AAPL,74.58,75.15,74.15,74.97,70.1,128000000
2020-01-02,MSFT,160.05,161.76,159.98,160.62,151.7,46300100
…
```

Compressed with gzip (100M → 20M), easy to load by year:

```python
import gzip, csv
with gzip.open("quotes/quotes_2020.csv.gz") as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(f"{row['Ticker']} {row['Date']}: {row['Close']}")
```

## 3. Baseline Model

**File:** `baseline_model.py`

Trains a simple linear model on 50 stocks without ML frameworks.

```bash
python3 baseline_model.py
```

**What it does:**
- Computes Moving Averages (20/50 days)
- Linear regression: MA_ratio → next-day return
- Cross-validation: 80/20 time-based split
- Metrics: correlation, Sharpe ratio, volatility

**Output:**
```
  [1] A: 257 obs, model a=0.045 b=-0.00234
  [2] AA: 241 obs, model a=-0.023 b=0.00145
  …
Validation (4521 observations):
  Correlation: 0.142
  Daily return (test): 0.03%
  Volatility: 2.15%
  Sharpe (annualized): 0.24
```

## ML Framework Integration

### NumPy/SciPy

```python
import numpy as np, pandas as pd, glob

dfs = []
for path in glob.glob("data/market/equities/*.csv"):
    df = pd.read_csv(path)
    df['ret'] = np.log(df['AdjClose'] / df['AdjClose'].shift(1))
    dfs.append(df)

panel = pd.concat(dfs)
X = panel[['ret']].values
y = panel[['ret']].shift(-1).values
```

### PyTorch (LSTM for time series)

```python
import torch, pandas as pd

df = pd.read_csv("data/market/equities/AAPL.csv")
prices = torch.tensor(df['AdjClose'].values, dtype=torch.float32).unsqueeze(1)

# Shape: (T, 1) — feed to LSTM layer
lstm = torch.nn.LSTM(input_size=1, hidden_size=32, num_layers=2)
output, _ = lstm(prices)  # (T, 32)
```

### XGBoost (tabular gradient boosting)

```python
import xgboost as xgb, pandas as pd, glob

# Merge all quotes into one table with features
data = pd.concat([
    pd.read_csv(f) for f in glob.glob("data/market/equities/*.csv")
])

# Features
data['ma5'] = data.groupby('Ticker')['Close'].transform(lambda x: x.rolling(5).mean())
data['vol'] = data.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().rolling(20).std())

# Target: return 1 day ahead
data['target'] = data.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().shift(-1))

X = data[['ma5', 'vol']]
y = data['target']

model = xgb.XGBRegressor(n_estimators=100)
model.fit(X.dropna(), y.dropna())
```

### Scikit-learn (classical ML)

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pandas as pd

df = pd.read_csv("data/market/equities/AAPL.csv")
df['ret_tm1'] = df['Close'].pct_change().shift(1)
df['ret_tm5'] = df['Close'].pct_change(5).shift(1)
df['vol'] = df['Close'].pct_change().rolling(20).std().shift(1)
df['target'] = df['Close'].pct_change().shift(-1)

X = df[['ret_tm1', 'ret_tm5', 'vol']].dropna()
y = df.loc[X.index, 'target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Regression
model = Ridge(alpha=1.0)
model.fit(X_scaled[:int(0.8*len(X))], y[:int(0.8*len(X))])
preds = model.predict(X_scaled[int(0.8*len(X)):])
```

### TensorFlow/Keras

```python
import numpy as np, pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

df = pd.read_csv("data/market/equities/AAPL.csv")
prices = df['AdjClose'].values
returns = np.diff(np.log(prices))

# Sequence length: 20 days
seq_len = 20
X = np.array([returns[i:i+seq_len] for i in range(len(returns)-seq_len)])
y = returns[seq_len:]

model = Sequential([
    LSTM(64, input_shape=(seq_len, 1), return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(1)
])
model.compile(loss='mse', optimizer='adam')
model.fit(X.reshape(-1, seq_len, 1), y, epochs=10, batch_size=32)
```

## Training Best Practices

1. **Use log returns, not prices:**
   ```python
   log_ret = np.log(prices[1:] / prices[:-1])  # better than pct_change()
   ```

2. **Normalize by date or ticker:**
   ```python
   data['ret_norm'] = data.groupby('Date')['ret'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
   ```

3. **No data leakage on fundamentals:**
   ```python
   # Only use data published BEFORE prediction date
   relevant = fund[fund['filed'] < prediction_date]
   ```

4. **Time-based splits (critical!):**
   ```python
   # Wrong:
   from sklearn.model_selection import train_test_split
   X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
   
   # Correct:
   from sklearn.model_selection import TimeSeriesSplit
   tscv = TimeSeriesSplit(n_splits=5)
   for train_idx, test_idx in tscv.split(X):
       X_train, X_test = X[train_idx], X[test_idx]
       model.fit(X_train, y[train_idx])
       score = model.score(X_test, y[test_idx])
   ```

5. **Merge macro data with quotes:**
   ```python
   fred_cpi = pd.read_csv("data/macro/CPIAUCSL.csv", parse_dates=[0], index_col=0)
   quotes = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
   merged = quotes.merge(fred_cpi.rename(columns={'CPIAUCSL': 'cpi'}),
                         left_on='Date', right_index=True, how='left')
   ```

6. **Feature engineering:**
   ```python
   df['ma5'] = df['Close'].rolling(5).mean()
   df['ma20'] = df['Close'].rolling(20).mean()
   df['vol_20'] = df['Close'].pct_change().rolling(20).std()
   df['rsi'] = ... # your RSI calculation
   df['macd'] = ... # your MACD calculation
   ```

7. **Handle missing data properly:**
   ```python
   # Forward-fill for technical indicators, drop for returns
   data['ma20'] = data['Close'].rolling(20).mean().fillna(method='ffill')
   data = data.dropna()
   ```

## Recommended Datasets Sizes

| Use Case | Size | Training Time |
|----------|------|----------------|
| Prototyping | 100K rows | <1 min |
| Baseline models | 500K rows | 1–5 min |
| XGBoost production | 1–5M rows | 10–30 min |
| LSTM/GRU | 50K–500K rows | 10–60 min (GPU: 1–10 min) |
| Transformer fine-tuning | 1M+ rows | hours (GPU required) |

Our 8 GB dataset contains ~5M quote rows + full company fundamentals—suitable for all above.

## Data Quality Checks

```python
import pandas as pd

df = pd.read_csv("data/market/equities/AAPL.csv")

# Check for nulls
print(df.isnull().sum())

# Check OHLC consistency
assert (df['High'] >= df['Low']).all(), "High < Low found!"
assert (df['High'] >= df['Close']).all(), "High < Close found!"
assert (df['Low'] <= df['Close']).all(), "Low > Close found!"

# Check date continuity (optional, markets are closed weekends)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")

# Check for duplicates
print(f"Duplicate dates: {df['Date'].duplicated().sum()}")
```

## Advanced: Creating Custom Features

```python
import pandas as pd, numpy as np

df = pd.read_csv("data/market/equities/AAPL.csv")
df = df.sort_values('Date').reset_index(drop=True)

# Momentum
df['momentum_5'] = df['Close'].pct_change(5)
df['momentum_20'] = df['Close'].pct_change(20)

# Volatility
df['vol_20'] = df['Close'].pct_change().rolling(20).std()
df['vol_60'] = df['Close'].pct_change().rolling(60).std()

# Relative Strength Index (RSI)
def calc_rsi(prices, period=14):
    deltas = np.diff(prices)
    up = deltas[deltas > 0].sum() / period
    down = -deltas[deltas < 0].sum() / period
    rs = up / down if down else 0
    return 100 * rs / (1 + rs)

df['rsi_14'] = df['Close'].rolling(14).apply(calc_rsi, raw=False)

# MACD
ema_12 = df['Close'].ewm(span=12).mean()
ema_26 = df['Close'].ewm(span=26).mean()
df['macd'] = ema_12 - ema_26
df['signal_line'] = df['macd'].ewm(span=9).mean()

print(df.head())
```

## Troubleshooting

**Problem:** Dataset too large for RAM
```python
# Read in chunks
for chunk in pd.read_csv("data/market/equities/AAPL.csv", chunksize=10000):
    process(chunk)
```

**Problem:** Memory error with all stocks
```python
# Process by year or by ticker group
import glob
for csv_file in glob.glob("data/market/equities/*.csv"):
    df = pd.read_csv(csv_file)
    # train and forget (don't accumulate)
```

**Problem:** Inconsistent data formats
```python
# Ensure consistent types
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')
df['Date'] = pd.to_datetime(df['Date'])
```

---

See **README_EN.md** for full documentation and examples.
