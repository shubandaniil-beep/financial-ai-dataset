# Инструменты работы с датасетом

После запуска `collect.py` получаешь сырые данные по папкам. Вот утилиты для их обработки перед обучением моделей.

## 1. Конвертер SEC XBRL → CSV
**Файл:** [`sec_json_to_csv.py`](sec_json_to_csv.py)

Преобразует JSON companyfacts в плоские CSV-таблицы фундаментальных данных.

```bash
python3 sec_json_to_csv.py
```

**Вывод:** `features/AAPL_features.csv`, `features/MSFT_features.csv` и т.д.

**Что внутри (на компанию):**
- `concept` — что (выручка, активы, EBITDA…) в формате `us-gaap:Revenues`
- `value` — цифра
- `unit` — измеритель (USD, shares…)
- `end` — дата отчёта (2023-12-31)
- `filed` — дата подачи
- `frame` — интервал (FY2023, CY2023Q1…)

**Пример:**

```python
import pandas as pd
gaap = pd.read_csv("features/AAPL_features.csv")
revenues = gaap[gaap['concept'] == 'us-gaap:Revenues']
print(revenues[['end', 'value', 'unit']])
```

## 2. Агрегатор котировок в панельный формат
**Файл:** [`quotes_panel.py`](quotes_panel.py)

Собирает разрозненные CSV по акциям в один большой файл (по годам).

```bash
python3 quotes_panel.py
```

**Вывод:** `quotes/quotes_2020.csv.gz`, `quotes/2021.csv.gz`…

**Формат (Long/Panel):**

```
Date,Ticker,Open,High,Low,Close,AdjClose,Volume
2020-01-02,AAPL,74.58,75.15,74.15,74.97,70.1,128000000
2020-01-02,MSFT,160.05,161.76,159.98,160.62,151.7,46300100
…
```

Сжимается gzip (100M → 20M), легко загружается в памяти по годам:

```python
import gzip, csv
with gzip.open("quotes/quotes_2020.csv.gz") as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(f"{row['Ticker']} {row['Date']}: {row['Close']}")
```

## 3. Базовая модель (baseline)
**Файл:** [`baseline_model.py`](baseline_model.py)

Тренирует простую линейную модель на 50 первых акциях без фреймворков.

```bash
python3 baseline_model.py
```

**Что делает:**
- Вычисляет Moving Average (20/50 дней)
- Строит линейную регрессию: MA_ratio → доходность
- Cross-validation: 80/20 split по датам
- Метрики: корреляция, Шарпе, волатильность

**Вывод:**
```
  [1] A: 257 obs, model a=0.045 b=-0.00234
  [2] AA: 241 obs, model a=-0.023 b=0.00145
  …
Валидация (4521 наблюдений):
  Корреляция: 0.142
  Доходность (тестовая): 0.03% в день
  Волатильность: 2.15%
  Шарпе (годовой): 0.24
```

## Интеграция с ML-фреймворками

### NumPy/SciPy (научные вычисления)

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

### PyTorch/TensorFlow (LSTM для временных рядов)

```python
import torch, pandas as pd

df = pd.read_csv("data/market/equities/AAPL.csv")
prices = torch.tensor(df['AdjClose'].values, dtype=torch.float32).unsqueeze(1)

# Shape: (T, 1) — подаём в LSTM слой
lstm = torch.nn.LSTM(input_size=1, hidden_size=32, num_layers=2)
output, _ = lstm(prices)  # (T, 32)
```

### XGBoost (табличный градиентный бустинг)

```python
import xgboost as xgb, pandas as pd

# Объединяем все котировки в одну таблицу с фичами
data = pd.concat([
    pd.read_csv(f) for f in glob.glob("data/market/equities/*.csv")
])

# Признаки
data['ma5'] = data.groupby('Ticker')['Close'].transform(lambda x: x.rolling(5).mean())
data['vol'] = data.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().rolling(20).std())

# Целевая переменная: доходность через день
data['target'] = data.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().shift(-1))

X = data[['ma5', 'vol']]
y = data['target']

model = xgb.XGBRegressor(n_estimators=100)
model.fit(X.dropna(), y.dropna())
```

### Scikit-learn (классические алгоритмы)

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

# Регрессия
model = Ridge(alpha=1.0)
model.fit(X_scaled[:int(0.8*len(X))], y[:int(0.8*len(X))])
preds = model.predict(X_scaled[int(0.8*len(X)):])
```

## Советы по обучению

1. **Доходности, не цены:** логарифмическая доходность `log(P_t / P_{t-1})` стабильнее цен.

2. **Normalization:** волатильность варьируется (BTC ~2%, синие фишки ~1%), нормализуй по датам или тикерам.

3. **Data leakage:** если включаешь фундаментал, используй only-released данные (`filed` < дата прогноза).

4. **Train/test split:** по дате, не случайно! Иначе течёт инфа будущего в обучение.

5. **Макро фичи:** объедини FRED (ФРС) с котировками по дате — инфляция, ставки и т.д.

```python
fred_cpi = pd.read_csv("data/macro/CPIAUCSL.csv", parse_dates=[0], index_col=0)
quotes = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
merged = quotes.merge(fred_cpi.rename(columns={'CPIAUCSL': 'cpi'}),
                      left_on='Date', right_index=True, how='left')
```

6. **Cross-validation:** walk-forward validation (обучаешь на прошлом, тестируешь на будущем в движущемся окне).

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    model.fit(X_train, y[train_idx])
    score = model.score(X_test, y[test_idx])
```

## Размер под обучение

| Фреймворк | Рекомендуемый объём | Прибл. ВП |
|-----------|-------------------|----------|
| Linear/Ridge | любой | < 1GB |
| XGBoost | 100K–1M строк | 1–4GB |
| LSTM (PyTorch) | 50K–500K | 2–8GB (GPU рекомендуется) |
| Трансформер (BERT финансовый) | 1M+ | 8–16GB+ |

2GB датасета достаточно для всех, кроме самых больших трансформеров.
