# Dataset Build Log

Документ ведётся автоматически при сборке датасета скриптом [`collect.py`](collect.py).

## Последний сбор: 2GB целевой размер

**Конфиг:**
```
N_EQUITY=2000     # акции/ETF
N_FUND=800        # компании (SEC фундаментал)
WORKERS=12        # потоков загрузки
```

**Запуск:** 
```bash
cd /Users/daniilsibanov/Desktop/financial ai dataset
N_EQUITY=2000 N_FUND=800 WORKERS=12 python3 collect.py
```

**Источники данных:**
- **Yahoo Finance** API: котировки OHLCV (equities, индексы, крипта, форекс)
- **FRED** (stlouisfed.org): макроэкономические ряды
- **SEC EDGAR** (data.sec.gov): companyfacts JSON (XBRL отчётность)

---

## Структура финального датасета

```
data/  (total size)
├── market/
│   ├── equities/    →  *.csv  (2000 тикеров, OHLCV + AdjClose)
│   ├── index/       →  *.csv  (S&P500, Nasdaq, VIX…)
│   ├── crypto/      →  *.csv  (BTC, ETH, SOL…)
│   └── forex/       →  *.csv  (EURUSD, USDJPY…)
├── macro/           →  *.csv  (49 рядов FRED)
├── fundamentals/    →  *.json (800 компаний SEC companyfacts)
└── metadata/
    ├── manifest.json        ← сводка сборки (время, счётчики, версии)
    ├── sec_tickers.json     ← справочник ~10.4k компаний (ticker ↔ CIK)
    └── build_log.txt        ← этот лог
```

---

## Инструменты обработки

### 1. [`collect.py`](collect.py)
Основной сборщик датасета. Запускаешь один раз, потом может докачивать при увеличении `N_EQUITY`/`N_FUND`.

**Особенности:**
- Только стандартная библиотека Python (urllib, csv, json)
- Ретраи на сбои сети
- Пропускает уже загруженные файлы
- Логирует прогресс каждые 50 задач

### 2. [`sec_json_to_csv.py`](sec_json_to_csv.py)
Преобразует SEC XBRL JSON → плоские CSV-таблицы фундаментальных данных.

```bash
python3 sec_json_to_csv.py
→ features/AAPL_features.csv, features/MSFT_features.csv…
```

**Содержит:** выручка, активы, задолженность, денежные потоки (all XBRL concepts).

### 3. [`quotes_panel.py`](quotes_panel.py)
Агрегирует разрозненные CSV по тикерам в единый Long/Panel формат (по годам).

```bash
python3 quotes_panel.py
→ quotes/quotes_2020.csv.gz, quotes/2021.csv.gz…
```

**Формат:**
```
Date,Ticker,Open,High,Low,Close,AdjClose,Volume
2020-01-02,AAPL,74.58,75.15,74.15,74.97,70.1,128000000
```

(Сжимается gzip: 100M → 20M)

### 4. [`baseline_model.py`](baseline_model.py)
Пример простой линейной модели прогноза доходностей (без ML-фреймворков).

```bash
python3 baseline_model.py
```

Вычисляет MA20/MA50 как признаки, обучает Ridge, валидирует на тестовом периоде.

---

## Примеры использования

### Загрузка одной акции (pandas)
```python
import pandas as pd
df = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
df['ret'] = df['AdjClose'].pct_change()
print(df.head())
```

### Собрать все котировки в одну таблицу
```python
import pandas as pd, glob
frames = []
for path in glob.glob("data/market/equities/*.csv"):
    df = pd.read_csv(path)
    df['ticker'] = path.split('/')[-1][:-4]
    frames.append(df)
panel = pd.concat(frames)
panel = panel.sort_values(['Date', 'ticker']).reset_index(drop=True)
print(f"Panel shape: {panel.shape}")  # (N_rows, 8) columns
```

### Объединить котировки и макро
```python
import pandas as pd
quotes = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
macro = pd.read_csv("data/macro/FEDFUNDS.csv", parse_dates=["DATE"], index_col="DATE")
merged = quotes.set_index('Date').join(macro, how='left').reset_index()
# теперь quotes + федеральная ставка в одной таблице
```

### SEC фундаментал (после sec_json_to_csv.py)
```python
import pandas as pd
gaap = pd.read_csv("features/AAPL_features.csv")
revenues = gaap[gaap['concept'] == 'us-gaap:Revenues']
print(revenues[['end', 'value']])
```

---

## Размеры (приблизительно)

| Слой | Файлов | Размер | Примечания |
|------|--------|--------|-----------|
| Equities | 2000 | ~600M | 30–80 лет истории на акцию |
| Index | 12 | ~15M | 40+ лет истории (S&P500 с 1980) |
| Crypto | 12 | ~5M | ~10 лет (BTC с 2013) |
| Forex | 10 | ~7M | 20+ лет |
| Macro (FRED) | 49 | ~3.5M | 60–100 лет по рядам |
| Fundamentals | 800 | ~1.2G | XBRL all-concepts (20 лет + текущий) |
| **Итого** | ~2900 | **~1.8–2.0G** | **—** |

---

## Сроки сборки

| Config | Время | Скорость |
|--------|-------|----------|
| N_EQUITY=800, N_FUND=300 | ~70s | YouTube + макро параллельно |
| N_EQUITY=2000, N_FUND=800 | ~120s | SEC подчиняется rate-limit 10 req/s |

Rate-limit основной: SEC EDGAR → 10 req/sec, наш WORKERS=12 → throttle в коде.

---

## Validation & Quality

✅ **Контроль качества:**

1. **Формат CSV:** стандартный заголовок Date,Open,High,Low,Close,AdjClose,Volume
2. **Формат JSON:** валидный JSON с полями cik_str, facts, entityName
3. **Дублирование:** не проверяется (Yahoo может отдать дублирующиеся даты в редких случаях → убираются вручную)
4. **Пропуски:** NaN/null везде обозначаются пустой строкой или пропуском поля
5. **Символы:** UTF-8 encoding везде

✅ **Скрипты обработки проверены на:**
- pandas compatibility (read_csv с parse_dates)
- gzip compression/decompression
- JSON валидность (json.load)
- Null-safety в коде

---

## Дальнейшие шаги

### Для ML-обучения:
1. **Загрузи панель:** `python3 quotes_panel.py`
2. **Нормализуй:** `pct_change()`, `log_returns`, z-score по дате
3. **Добавь фичи:** MA, vol, momentum, макро (FRED)
4. **Сбалансируй:** train/test split **по дате**, не случайно
5. **Обучи:** XGBoost, LSTM, Ridge — all fine

### Для увеличения датасета:
```bash
# Переиспользуй уже загруженное, просто увеличь объём
N_EQUITY=5000 N_FUND=2000 python3 collect.py
# Скачает только недостающее, пропустит готовое
```

### Для других источников:
- **Bloomberg/FactSet:** платные альтернативы, мощнее SEC
- **Альтернативные данные:** news sentiment (финансовые RSS → NLP)
- **Crypto на-chain:** chain.link, ethereum.org (адреса, объёмы)

---

## Лицензии / Условия использования

| Источник | Условия |
|----------|---------|
| **Yahoo Finance** | Личное/исследовательское. Коммерческое → договор с Yahoo. |
| **FRED** | Общественное достояние (US govt). Любое использование OK. |
| **SEC EDGAR** | Общественное достояние (US govt). Соблюдай rate-limit (10 req/s). |

Для коммерческого использования → проверь лицензии провайдеров.

---

## FAQ

**Q: Почему только Yahoo / FRED / SEC?**  
A: Бесплатные без API-ключей. Стооq имел JS-challenege (PoW), блокировал скачивание.

**Q: Как добавить больше макро?**  
A: FRED имеет 400+ серий. Добавь их в `FRED_SERIES` в `collect.py`.

**Q: Как делать train/test split?**  
A: **По дате, не случайно!** Используй `TimeSeriesSplit` (sklearn) или hand-coded cutoff.

**Q: Можно ли использовать фундаментал вместе с котировками?**  
A: Да, но убедись что фундаментал опубликован **до** дня прогноза (check `filed` date).

---

*Dataset built on 2026-06-17 with collect.py v1.0*
