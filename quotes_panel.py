#!/usr/bin/env python3
"""
Агрегирует разрозненные CSV котировок в панельный (long) формат.

Вход: data/market/**/*.csv (по одному файлу на тикер)
Выход: panel_quotes_YYYY.csv (по годам) или одна большая таблица

Формат: Date, Ticker, Open, High, Low, Close, AdjClose, Volume
Индекс: (Date, Ticker)
"""

import csv
import glob
import os
import gzip
from collections import defaultdict
from datetime import datetime

DATA = "./data"
OUT = "./quotes"
os.makedirs(OUT, exist_ok=True)

# группируем по годам
by_year = defaultdict(list)

print("Слияние котировок...")
count_tickers = 0
count_rows = 0

# ходим по всем CSV в market/
for folder in ["equities", "index", "crypto", "forex"]:
    csv_files = glob.glob(os.path.join(DATA, "market", folder, "*.csv"))
    for csv_file in csv_files:
        ticker = os.path.basename(csv_file)[:-4]
        try:
            with open(csv_file, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    date_str = row.get("Date", "")
                    if not date_str:
                        continue
                    year = date_str.split("-")[0]
                    row["Ticker"] = ticker
                    by_year[year].append(row)
                    count_rows += 1
            count_tickers += 1
        except Exception as e:
            print(f"  skip {ticker}: {e}")

print(f"✓ Прочитано {count_tickers} тикеров, {count_rows} строк")

# пишем по годам (сжимаем для экономии)
for year in sorted(by_year.keys()):
    rows = by_year[year]
    # сортируем по (Дата, Тикер)
    rows.sort(key=lambda r: (r.get("Date", ""), r.get("Ticker", "")))

    out_file = os.path.join(OUT, f"quotes_{year}.csv.gz")
    with gzip.open(out_file, "wt", encoding="utf-8", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=["Date", "Ticker"] + list(rows[0].keys()))
            w.writeheader()
            for row in rows:
                # переставляем Дату и Тикер в начало
                rec = {k: row.get(k, "") for k in w.fieldnames}
                w.writerow(rec)
    print(f"  {year}: {len(rows)} строк → {out_file}")

print(f"✓ Сохранено в {OUT}/ (сжато gzip)")
