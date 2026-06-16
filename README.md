# Financial AI Dataset

Большой открытый датасет для обучения финансовых ML/AI-моделей. Собирается из
бесплатных публичных источников **без API-ключей** скриптом [`collect.py`](collect.py)
(только стандартная библиотека Python — никаких зависимостей).

## Источники

| Источник | Что даёт | Формат |
|----------|----------|--------|
| **Yahoo Finance** | Дневные котировки OHLCV (акции, ETF, индексы, крипта, форекс), полная история + AdjClose | CSV |
| **FRED** (ФРС Сент-Луиса) | Макроэкономические ряды: ставки, инфляция, ВВП, занятость, деньги, настроения | CSV |
| **SEC EDGAR** | Фундаментал компаний — все XBRL-факты отчётности (companyfacts) | JSON |

## Структура папок

```
data/
├── market/
│   ├── equities/     # OHLCV акций/ETF (по тикеру)   *.csv
│   ├── index/        # биржевые индексы (S&P500, Nasdaq, VIX, DAX, Nikkei…)
│   ├── crypto/       # криптовалюты (BTC, ETH, SOL…)
│   └── forex/        # валютные пары (EURUSD, USDJPY…)
├── macro/            # ряды FRED (FEDFUNDS, CPIAUCSL, GDP, UNRATE…)  *.csv
├── fundamentals/     # SEC companyfacts по тикеру  *.json
└── metadata/
    ├── manifest.json     # что и сколько собрано, тайминги, источники
    └── sec_tickers.json  # справочник тикер↔CIK (~10 400 компаний)
```

### Формат котировок (`market/**/*.csv`)

```
Date,Open,High,Low,Close,AdjClose,Volume
1999-11-18,32.546,35.765,28.612,31.473,26.240,62546380
```

`AdjClose` — цена, скорректированная на дивиденды и сплиты (используйте её для
расчёта доходностей при обучении).

## Запуск / расширение

```bash
python3 collect.py
```

Размер регулируется переменными окружения:

```bash
N_EQUITY=3000 N_FUND=1000 WORKERS=12 python3 collect.py
```

| Переменная | Назначение | По умолчанию |
|------------|-----------|--------------|
| `N_EQUITY` | сколько акций тянуть с Yahoo | 800 |
| `N_FUND`   | сколько компаний фундаментала с SEC | 300 |
| `WORKERS`  | потоков загрузки | 12 |
| `SEC_EMAIL`| контактный email в User-Agent (требование SEC) | example |

Повторный запуск **докачивает недостающее** (уже скачанные файлы пропускаются),
так что объём можно наращивать инкрементально, поднимая `N_EQUITY`/`N_FUND`.

## Пример загрузки (pandas)

```python
import pandas as pd, glob, os

# котировки
df = pd.read_csv("data/market/equities/AAPL.csv", parse_dates=["Date"])
df["ret"] = df["AdjClose"].pct_change()

# макро
cpi = pd.read_csv("data/macro/CPIAUCSL.csv", parse_dates=[0])

# собрать единый «long» датасет доходностей по всем акциям
frames = []
for p in glob.glob("data/market/equities/*.csv"):
    t = os.path.basename(p)[:-4]
    d = pd.read_csv(p, parse_dates=["Date"])[["Date", "AdjClose"]]
    d["ticker"] = t
    frames.append(d)
panel = pd.concat(frames)
```

## Лицензии и условия

Данные принадлежат провайдерам. FRED и SEC EDGAR — публичные данные госорганов
США. Yahoo Finance — только для личного/исследовательского использования согласно
их правилам. Соблюдайте rate-limit и условия каждого источника при коммерческом
применении.
