#!/usr/bin/env python3
"""
Financial AI dataset collector.

Собирает большой открытый датасет для обучения финансовых моделей из бесплатных
источников БЕЗ API-ключей, используя только стандартную библиотеку Python.

Источники:
  - Yahoo Finance -> котировки OHLCV (акции/ETF/индексы/крипта/forex), дневные
  - FRED          -> макроэкономические ряды (ставки, инфляция, ВВП, занятость)
  - SEC EDGAR     -> фундаментальные данные компаний (companyfacts XBRL JSON)

Раскладка по папкам:
  data/
    market/equities/   *.csv   (OHLCV акций/ETF)
    market/index/      *.csv
    market/crypto/     *.csv
    market/forex/      *.csv
    macro/             *.csv   (ряды FRED)
    fundamentals/      *.json  (SEC companyfacts)
    metadata/          манифест, списки тикеров, лог

Запуск:
    python3 collect.py
Настройка размера через переменные окружения (см. CONFIG ниже).
"""

import csv
import io
import json
import os
import sys
import time
import gzip
import threading
import urllib.request
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# CONFIG (можно переопределить переменными окружения)
# ---------------------------------------------------------------------------
ROOT      = os.path.dirname(os.path.abspath(__file__))
DATA      = os.path.join(ROOT, "data")
N_EQUITY  = int(os.environ.get("N_EQUITY",  "800"))   # сколько акций тянуть со Stooq
N_FUND    = int(os.environ.get("N_FUND",    "300"))   # сколько компаний фундаментала с SEC
WORKERS   = int(os.environ.get("WORKERS",   "12"))
TIMEOUT   = int(os.environ.get("TIMEOUT",   "30"))
RETRIES   = int(os.environ.get("RETRIES",   "3"))
# контактный email в User-Agent требует SEC (их правила доступа)
UA_EMAIL  = os.environ.get("SEC_EMAIL", "dataset-bot@example.com")

UA = f"financial-ai-dataset/1.0 ({UA_EMAIL})"

DIRS = {
    "equities":    os.path.join(DATA, "market", "equities"),
    "index":       os.path.join(DATA, "market", "index"),
    "crypto":      os.path.join(DATA, "market", "crypto"),
    "forex":       os.path.join(DATA, "market", "forex"),
    "macro":       os.path.join(DATA, "macro"),
    "fundamentals":os.path.join(DATA, "fundamentals"),
    "metadata":    os.path.join(DATA, "metadata"),
}

_print_lock = threading.Lock()
_counters = {}
_counters_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def bump(key, n=1):
    with _counters_lock:
        _counters[key] = _counters.get(key, 0) + n


def fetch(url, headers=None, timeout=TIMEOUT, retries=RETRIES):
    """GET с ретраями. Возвращает bytes или None."""
    h = {"User-Agent": UA, "Accept-Encoding": "gzip"}
    if headers:
        h.update(headers)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (404, 403):
                return None  # нет смысла ретраить
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last = str(e)
            time.sleep(1.5 * (attempt + 1))
    return None


def setup_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Списки тикеров
# ---------------------------------------------------------------------------
def get_sec_tickers():
    """Полный список тикеров SEC: ~10k компаний с CIK. Возвращает list[dict]."""
    raw = fetch("https://www.sec.gov/files/company_tickers.json")
    if not raw:
        return []
    obj = json.loads(raw)
    rows = list(obj.values()) if isinstance(obj, dict) else obj
    # сортируем стабильно по тикеру
    rows.sort(key=lambda x: x.get("ticker", ""))
    return rows


# Символы в формате Yahoo Finance: {yahoo_symbol: имя_файла}
INDEX_SYMBOLS = {
    "^GSPC": "SP500", "^IXIC": "NasdaqComposite", "^NDX": "Nasdaq100",
    "^DJI": "DowJones", "^VIX": "VIX", "^RUT": "Russell2000",
    "^FTSE": "FTSE100", "^GDAXI": "DAX", "^N225": "Nikkei225",
    "^HSI": "HangSeng", "^STOXX50E": "EuroStoxx50", "^TNX": "US10Y_Yield",
}
CRYPTO_SYMBOLS = {
    "BTC-USD": "BTC", "ETH-USD": "ETH", "LTC-USD": "LTC", "XRP-USD": "XRP",
    "ADA-USD": "ADA", "DOGE-USD": "DOGE", "SOL-USD": "SOL", "DOT-USD": "DOT",
    "BNB-USD": "BNB", "LINK-USD": "LINK", "MATIC-USD": "MATIC", "AVAX-USD": "AVAX",
}
FOREX_SYMBOLS = {
    "EURUSD=X": "EURUSD", "GBPUSD=X": "GBPUSD", "JPY=X": "USDJPY",
    "CHF=X": "USDCHF", "AUDUSD=X": "AUDUSD", "CAD=X": "USDCAD",
    "NZDUSD=X": "NZDUSD", "EURGBP=X": "EURGBP", "RUB=X": "USDRUB",
    "CNY=X": "USDCNY",
}
FRED_SERIES = [
    # ставки
    "FEDFUNDS","DGS10","DGS2","DGS30","DGS3MO","T10Y2Y","T10Y3M","TB3MS","MORTGAGE30US",
    # инфляция
    "CPIAUCSL","CPILFESL","PCEPI","PCEPILFE","CPIENGSL","T5YIE","T10YIE",
    # рост/производство
    "GDP","GDPC1","INDPRO","TCU","A191RL1Q225SBEA",
    # занятость
    "UNRATE","PAYEMS","ICSA","CIVPART","JTSJOL","CES0500000003",
    # деньги/кредит
    "M1SL","M2SL","BOGMBASE","WALCL","TOTRESNS",
    # рынок/настроения
    "VIXCLS","SP500","NASDAQCOM","DJIA","UMCSENT","DCOILWTICO","DCOILBRENTEU","GOLDAMGBD228NLBM",
    # жильё/потребитель
    "HOUST","CSUSHPINSA","PSAVERT","UMCSENT","RSAFS","PCE",
    # доллар/спреды
    "DTWEXBGS","BAMLH0A0HYM2","BAMLC0A0CM","TEDRATE","DPRIME",
]


# ---------------------------------------------------------------------------
# Загрузчики
# ---------------------------------------------------------------------------
def yahoo_csv(symbol):
    """Полная дневная история OHLCV с Yahoo Finance в виде CSV-текста.

    Колонки: Date,Open,High,Low,Close,AdjClose,Volume
    Возвращает None если данных нет.
    """
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/"
           f"{urllib.parse.quote(symbol)}?period1=0&period2=9999999999&interval=1d")
    raw = fetch(url, headers={"Accept": "application/json"})
    if not raw:
        return None
    try:
        d = json.loads(raw)
        res = d["chart"]["result"][0]
        ts = res["timestamp"]
        q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not ts:
        return None
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Date", "Open", "High", "Low", "Close", "AdjClose", "Volume"])
    o, h, l, c, v = (q.get("open"), q.get("high"), q.get("low"),
                     q.get("close"), q.get("volume"))

    def g(arr, i):
        try:
            x = arr[i]
            return "" if x is None else x
        except (TypeError, IndexError):
            return ""

    for i, t in enumerate(ts):
        date = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
        w.writerow([date, g(o, i), g(h, i), g(l, i), g(c, i),
                    g(adj, i) if adj else "", g(v, i)])
    return buf.getvalue()


def dl_market(symbol, name, folder_key):
    out = os.path.join(DIRS[folder_key], f"{name}.csv")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        bump(f"{folder_key}_skip")
        return True
    text = yahoo_csv(symbol)
    if not text or text.count("\n") < 2:
        bump(f"{folder_key}_fail")
        return False
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    bump(f"{folder_key}_ok")
    time.sleep(0.05)  # бережём к Yahoo
    return True


def dl_fred(series):
    out = os.path.join(DIRS["macro"], f"{series}.csv")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        bump("macro_skip")
        return True
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    raw = fetch(url)
    if not raw:
        bump("macro_fail")
        return False
    text = raw.decode("utf-8", "replace").strip()
    if "\n" not in text:
        bump("macro_fail")
        return False
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    bump("macro_ok")
    return True


def dl_fundamentals(cik, ticker):
    out = os.path.join(DIRS["fundamentals"], f"{ticker}.json")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        bump("fund_skip")
        return True
    cik10 = str(cik).zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
    raw = fetch(url, headers={"Host": "data.sec.gov"})
    if not raw:
        bump("fund_fail")
        return False
    try:
        json.loads(raw)  # валидация
    except Exception:
        bump("fund_fail")
        return False
    with open(out, "wb") as f:
        f.write(raw)
    bump("fund_ok")
    # SEC просит <= 10 req/s; небольшая пауза на воркер
    time.sleep(0.12)
    return True


# ---------------------------------------------------------------------------
# Главный сценарий
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    setup_dirs()
    log("=== Financial AI dataset collector ===")
    log(f"DATA={DATA}  N_EQUITY={N_EQUITY}  N_FUND={N_FUND}  WORKERS={WORKERS}")

    log("Получаю список тикеров SEC ...")
    sec = get_sec_tickers()
    log(f"SEC тикеров: {len(sec)}")

    # сохраним справочник
    with open(os.path.join(DIRS["metadata"], "sec_tickers.json"), "w") as f:
        json.dump(sec, f)

    # Yahoo: тикер как есть, точки -> дефисы (BRK.B -> BRK-B)
    equities = [(r["ticker"].upper().replace(".", "-"), r["ticker"].upper().replace(".", "-"))
                for r in sec if r.get("ticker", "").isascii() and r.get("ticker")][:N_EQUITY]
    funds = [(r["cik_str"], r["ticker"].upper())
             for r in sec if r.get("ticker")][:N_FUND]

    tasks = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        # FRED макро
        for s in dict.fromkeys(FRED_SERIES):
            tasks.append(ex.submit(dl_fred, s))
        # индексы / крипта / форекс
        for sym, name in INDEX_SYMBOLS.items():
            tasks.append(ex.submit(dl_market, sym, name, "index"))
        for sym, name in CRYPTO_SYMBOLS.items():
            tasks.append(ex.submit(dl_market, sym, name, "crypto"))
        for sym, name in FOREX_SYMBOLS.items():
            tasks.append(ex.submit(dl_market, sym, name, "forex"))
        # акции
        for sym, name in equities:
            tasks.append(ex.submit(dl_market, sym, name, "equities"))
        # фундаментал SEC (отдельный пул со скромной нагрузкой)
        fund_pool = ThreadPoolExecutor(max_workers=min(8, WORKERS))
        for cik, tk in funds:
            tasks.append(fund_pool.submit(dl_fundamentals, cik, tk))

        done = 0
        total = len(tasks)
        for _ in as_completed(tasks):
            done += 1
            if done % 50 == 0 or done == total:
                with _counters_lock:
                    snap = dict(_counters)
                log(f"progress {done}/{total}  {snap}")
        fund_pool.shutdown(wait=True)

    # манифест
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "counters": _counters,
        "config": {"N_EQUITY": N_EQUITY, "N_FUND": N_FUND, "WORKERS": WORKERS},
        "sources": {
            "market_macro_index_crypto_forex": "Stooq (stooq.com)",
            "macro": "FRED (fred.stlouisfed.org)",
            "fundamentals": "SEC EDGAR (data.sec.gov)",
        },
        "layout": {k: os.path.relpath(v, ROOT) for k, v in DIRS.items()},
    }
    with open(os.path.join(DIRS["metadata"], "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    log("=== ГОТОВО ===")
    log(json.dumps(_counters, ensure_ascii=False))
    log(f"Время: {manifest['elapsed_sec']}s. Манифест: data/metadata/manifest.json")


if __name__ == "__main__":
    main()
