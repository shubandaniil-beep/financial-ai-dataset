# Financial AI Dataset

A large open-source dataset for training financial ML/AI models. Built from **free public data sources without API keys** using only Python's standard library.

## Overview

```
$ python3 collect.py
→ 8-10 GB of financial data in ~10 minutes
  - 7,600+ stock/ETF prices (full history, daily OHLCV)
  - 3,500+ company fundamentals (SEC XBRL)
  - 50 macroeconomic indicators (FRED)
  - 50+ global indices, crypto, forex
```

## Sources

| Source | Content | Format |
|--------|---------|--------|
| **Yahoo Finance** | Daily OHLCV (stocks, ETFs, indices, crypto, forex) | CSV + AdjClose |
| **FRED** (Federal Reserve) | Macroeconomic series (rates, inflation, GDP, unemployment) | CSV |
| **SEC EDGAR** | Company fundamentals (XBRL facts from 10-K/10-Q) | JSON |

## Quick Start

```bash
# Clone and collect
git clone https://github.com/shubandaniil-beep/financial-ai-dataset.git
cd financial-ai-dataset

# Collect 8GB dataset (~10 min)
python3 collect.py

# Or larger (20GB, ~20 min)
N_EQUITY=8000 N_FUND=4000 python3 collect.py
```

## Data Structure

```
data/
├── market/
│   ├── equities/       # 7,600+ stocks/ETFs (*.csv)
│   ├── index/          # S&P500, Nasdaq, VIX, DAX, Nikkei...
│   ├── crypto/         # BTC, ETH, SOL, XRP...
│   └── forex/          # EURUSD, USDJPY, GBPUSD...
├── macro/              # FRED series (rates, inflation, etc)
├── fundamentals/       # SEC companyfacts (*.json)
└── metadata/
    ├── manifest.json      # Collection summary
    └── sec_tickers.json   # Ticker ↔ CIK registry
```

## Quote Format

```csv
Date,Open,High,Low,Close,AdjClose,Volume
2024-01-02,150.25,151.80,149.95,150.50,150.30,45000000
```

Use `AdjClose` for returns calculations (accounts for splits/dividends).

## Tools

### 1. `collect.py` — Dataset Builder
Main collector. Only stdlib (urllib, csv, json). Restarts resuming.

```bash
# Customize size
N_EQUITY=5000  N_FUND=2000  WORKERS=12  python3 collect.py

# Incremental: just increases N_EQUITY, downloads missing
N_EQUITY=10000 WORKERS=12  python3 collect.py
```

**Environment variables:**
| Var | Default | What |
|-----|---------|------|
| `N_EQUITY` | 800 | stocks to collect |
| `N_FUND` | 300 | companies (SEC fundamentals) |
| `WORKERS` | 12 | download threads |
| `SEC_EMAIL` | example | your email (SEC requirement) |
| `TIMEOUT` | 30 | HTTP timeout (sec) |
| `RETRIES` | 3 | retry attempts |

### 2. `sec_json_to_csv.py` — XBRL Converter
Converts SEC JSON → flat CSV tables.

```bash
python3 sec_json_to_csv.py
→ features/AAPL_features.csv, features/MSFT_features.csv...
```

Output: revenue, assets, debt, cash flow, all XBRL concepts.

### 3. `quotes_panel.py` — Panel Aggregator
Merges individual stock CSVs into long format (by year).

```bash
python3 quotes_panel.py
→ quotes/quotes_2020.csv.gz, quotes/2021.csv.gz...
```

Format: (Date, Ticker, OHLCV...) — ready for ML.

### 4. `baseline_model.py` — Example Model
Simple linear regression (no frameworks). Demonstrates preprocessing.

```bash
python3 baseline_model.py
→ Correlation, Sharpe ratio, volatility metrics
```

## Usage Examples

### Load one stock
```python
import pandas as pd
df = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
df['return'] = df['AdjClose'].pct_change()
print(df.head())
```

### Panel of all stocks
```python
import pandas as pd, glob
frames = []
for path in glob.glob("data/market/equities/*.csv"):
    df = pd.read_csv(path)
    df['ticker'] = path.split('/')[-1][:-4]
    frames.append(df)
panel = pd.concat(frames).sort_values(['Date', 'ticker'])
```

### Combine with macroeconomic data
```python
import pandas as pd
quotes = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
fed_rate = pd.read_csv("data/macro/FEDFUNDS.csv", parse_dates=["DATE"], index_col="DATE")
merged = quotes.set_index('Date').join(fed_rate, how='left').reset_index()
# Now: quotes + Fed rate in same table
```

### ML Framework Integration

**PyTorch (LSTM):**
```python
import torch, pandas as pd
df = pd.read_csv("data/market/equities/AAPL.csv")
prices = torch.tensor(df['AdjClose'].values, dtype=torch.float32).unsqueeze(1)
lstm = torch.nn.LSTM(input_size=1, hidden_size=32, num_layers=2)
output, _ = lstm(prices)
```

**XGBoost:**
```python
import xgboost as xgb, pandas as pd, glob
data = pd.concat([pd.read_csv(f) for f in glob.glob("data/market/equities/*.csv")])
data['ma5'] = data.groupby('Ticker')['Close'].transform(lambda x: x.rolling(5).mean())
data['target'] = data.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().shift(-1))
X, y = data[['ma5']].dropna(), data.loc[X.index, 'target']
model = xgb.XGBRegressor().fit(X, y)
```

**Scikit-Learn:**
```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
df = pd.read_csv("data/market/equities/AAPL.csv")
df['ret'] = df['Close'].pct_change()
X = df[['ret']].shift(1).dropna()
y = df.loc[X.index, 'ret']
tscv = TimeSeriesSplit(n_splits=5)
for train, test in tscv.split(X):
    model = Ridge().fit(X.iloc[train], y.iloc[train])
    score = model.score(X.iloc[test], y.iloc[test])
```

## Best Practices

1. **Use returns, not prices:** Log returns `log(P_t / P_{t-1})` are stationary.
2. **Normalize:** Volatility varies (crypto ~2%, blue chips ~1%); scale by date/ticker.
3. **No data leakage:** For fundamentals, use only published data (check `filed` date).
4. **Time-based splits:** Never shuffle! Use `TimeSeriesSplit` or date cutoff.
5. **Add macro:** Merge FRED + quotes by date for economic context.
6. **Walk-forward validation:** Train on past, test on future in sliding window.

## Statistics

**Typical collection:**

| Config | Size | Time | Notes |
|--------|------|------|-------|
| N_EQUITY=800, N_FUND=300 | 1.7 GB | 70 sec | Quick start |
| N_EQUITY=2000, N_FUND=800 | 1.8 GB | 145 sec | Balanced |
| N_EQUITY=8000, N_FUND=4000 | 8.1 GB | 605 sec | Large dataset |

Rate limits:
- Yahoo Finance: ~100 req/sec (per IP)
- SEC EDGAR: 10 req/sec (per rules)
- FRED: unlimited

## Storage & Recommendations

| Framework | Recommended Size | RAM |
|-----------|-----------------|-----|
| Linear / Ridge | Any | <1 GB |
| XGBoost | 100K–1M rows | 1–4 GB |
| LSTM (PyTorch) | 50K–500K | 2–8 GB (GPU) |
| Transformer | 1M+ | 8–16 GB+ |

8 GB dataset is suitable for all except massive transformers.

## File Formats

**OHLCV (market/*.csv):**
```
Date,Open,High,Low,Close,AdjClose,Volume
2024-01-02,150.25,151.80,149.95,150.50,150.30,45000000
```

**Macro (macro/*.csv):**
```
DATE,VALUE
2024-01-02,5.33
```

**Fundamentals (fundamentals/*.json):**
XBRL structure with all US-GAAP and DEI (Data Element Index) facts.

**Panel (quotes/quotes_YYYY.csv.gz after processing):**
```
Date,Ticker,Open,High,Low,Close,AdjClose,Volume
2020-01-02,AAPL,74.58,75.15,74.15,74.97,70.1,128000000
2020-01-02,MSFT,160.05,161.76,159.98,160.62,151.7,46300100
```

## Licensing

| Source | License | Commercial Use |
|--------|---------|-----------------|
| Yahoo Finance | ToS | Check their terms |
| FRED | Public Domain (US Govt) | ✓ Free |
| SEC EDGAR | Public Domain (US Govt) | ✓ Free (follow 10 req/sec limit) |

For commercial use, review each provider's terms.

## Contributing

Issues & PRs welcome! Suggestions for:
- Additional sources (alternative market data, news, sentiment)
- Format improvements
- Preprocessing tools
- Example models

## Roadmap

- [ ] News sentiment layer (financial RSS feeds)
- [ ] On-chain crypto data (transactions, addresses)
- [ ] Real-time quote streaming
- [ ] Pre-built ML benchmarks
- [ ] Docker container for easy setup

## Citation

If you use this dataset in research, please cite:

```bibtex
@dataset{financial_ai_dataset_2026,
  title={Financial AI Dataset},
  author={Sibanov, Daniil},
  year={2026},
  url={https://github.com/shubandaniil-beep/financial-ai-dataset}
}
```

## Questions?

- Open an [issue](https://github.com/shubandaniil-beep/financial-ai-dataset/issues)
- Check [BUILD_LOG.md](BUILD_LOG.md) for details
- See [TOOLKIT.md](TOOLKIT.md) for advanced usage

---

Built with ❤️ for financial ML research.
