# 📊 Financial AI Dataset v1.0

**GitHub:** https://github.com/shubandaniil-beep/financial-ai-dataset

## What's Included

This is a **complete, production-ready dataset collection system** for financial machine learning:

### 🔧 Software
- **`collect.py`** — Automatic dataset builder (8–10 GB in ~10 minutes)
  - No API keys required
  - Only Python stdlib (urllib, csv, json)
  - Restartable, incremental downloads
  - Retries + error handling

- **`sec_json_to_csv.py`** — Convert SEC XBRL → flat CSV tables
- **`quotes_panel.py`** — Merge individual stock CSVs → long format
- **`baseline_model.py`** — Example training (without ML frameworks)

### 📚 Documentation
- **`README_EN.md`** — Full guide (English)
- **`TOOLKIT_EN.md`** — Advanced usage examples (English)
- **`README.md`** — Full guide (Russian)
- **`TOOLKIT.md`** — Advanced usage (Russian)
- **`BUILD_LOG.md`** — Build process & details
- **`LICENSE`** — MIT + data source licenses

## Quick Start

```bash
git clone https://github.com/shubandaniil-beep/financial-ai-dataset.git
cd financial-ai-dataset

# Collect 8 GB (~10 min)
python3 collect.py

# Or 10+ GB (20+ min)
N_EQUITY=8000 N_FUND=4000 python3 collect.py
```

## What You Get

| Layer | Count | Size | Format |
|-------|-------|------|--------|
| **Stocks/ETFs** | 7,600+ | 2.4 GB | CSV (OHLCV + AdjClose) |
| **Company Fundamentals** | 3,500+ | 5.6 GB | JSON (XBRL facts) |
| **Macro (FRED)** | 50 series | 3.3 MB | CSV |
| **Indices/Crypto/Forex** | 35 | 23 MB | CSV |
| **Metadata** | Tickers, manifest | — | JSON |

**Total: ~8 GB, ~11,000 files, ~5M quote rows**

## Usage Examples

### Pandas (single stock)
```python
import pandas as pd
df = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
df['return'] = df['AdjClose'].pct_change()
```

### XGBoost (all stocks)
```python
import xgboost as xgb, pandas as pd, glob
data = pd.concat([pd.read_csv(f) for f in glob.glob("data/market/equities/*.csv")])
data['target'] = data.groupby('Ticker')['Close'].pct_change().shift(-1)
model = xgb.XGBRegressor().fit(data[['Close']], data['target'])
```

### PyTorch (LSTM)
```python
import torch, pandas as pd
df = pd.read_csv("data/market/equities/AAPL.csv")
prices = torch.tensor(df['AdjClose'].values).unsqueeze(1).float()
lstm = torch.nn.LSTM(1, 32, 2)
output, _ = lstm(prices)
```

See **README_EN.md** for 10+ more examples.

## Features

✅ **Complete software stack:**
- Production-grade collector (retries, resume, logging)
- No external dependencies (only Python stdlib)
- Data processing utilities included

✅ **Comprehensive documentation:**
- English + Russian
- 1000+ lines of examples & best practices
- Licensing info for each data source

✅ **Real-world data:**
- 30–80 years of stock history
- 3,500+ companies with fundamentals (US-GAAP, DEI)
- 50 macroeconomic indicators
- Global indices, crypto, forex

✅ **ML-ready:**
- Balanced train/test instructions (time-series split)
- Feature engineering examples (MA, momentum, volatility, RSI, MACD)
- Framework integrations (XGBoost, PyTorch, scikit-learn, TensorFlow/Keras)

✅ **Scalable:**
- Start with 1 GB → scale to 10+ GB
- Collector skips already-downloaded files
- Designed for long-term updates

## Data Sources

| Source | Coverage | License | Notes |
|--------|----------|---------|-------|
| **Yahoo Finance** | 7,600+ stocks, indices, crypto, forex | ToS | API: free, historical |
| **FRED** | 50+ macro series (rates, inflation, GDP...) | Public Domain | US Federal Reserve |
| **SEC EDGAR** | 3,500+ US companies, XBRL facts | Public Domain | US Securities & Exchange |

## System Requirements

- **Python 3.6+** (only stdlib used)
- **Disk:** 8–10 GB free
- **Network:** 1–5 Mbps (for download)
- **Time:** 10–20 minutes (first run)
- **RAM:** 1–4 GB (for analysis)

No GPU needed for data collection. GPU recommended for model training (LSTM, Transformer).

## Roadmap

- [ ] News sentiment layer (financial RSS)
- [ ] Real-time quote streaming
- [ ] On-chain crypto metrics
- [ ] Pre-trained ML benchmarks
- [ ] Docker container
- [ ] API server for live quotes

## Contributing

Issues, PRs, and feature requests welcome!

Areas of interest:
- New data sources (Bloomberg, alternative data)
- Preprocessing optimizations
- Example models (linear, tree, neural)
- Documentation improvements

## Citation

```bibtex
@dataset{financial_ai_dataset_2026,
  title={Financial AI Dataset: Open-Source Collector and Toolkit},
  author={Sibanov, Daniil},
  year={2026},
  url={https://github.com/shubandaniil-beep/financial-ai-dataset}
}
```

## License

- **Code:** MIT
- **Data:** 
  - Yahoo Finance: Check their ToS
  - FRED/SEC: Public Domain (free for any use)

## FAQ

**Q: Can I use this commercially?**  
A: Code is MIT. Data sources: FRED & SEC are public domain, Yahoo has ToS—check for commercial use.

**Q: How often is data updated?**  
A: Run `collect.py` again; it only downloads new/missing data.

**Q: Does it work on Windows/Mac/Linux?**  
A: Yes. Only needs Python 3.6+.

**Q: How big can it get?**  
A: SEC has ~10,400 companies. With N_EQUITY=10000 N_FUND=10000, expect 15–20 GB.

**Q: Can I contribute new sources?**  
A: Yes! Open an issue with source suggestion (must be free + no API key).

---

**Happy ML-ing! 🚀**

For questions: [Open an issue](https://github.com/shubandaniil-beep/financial-ai-dataset/issues)

Built with ❤️ for financial research & AI/ML.
