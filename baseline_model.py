#!/usr/bin/env python3
"""
Базовая модель для прогноза доходностей на основе датасета.

Использует только встроенные модули:
  - Скользящие средние (MA20, MA50) как признаки
  - Простая линейная регрессия "с нуля" (нормальные уравнения)
  - Cross-validation по акциям

Результат:
  - Коррелярия предсказаний и реальной доходности
  - Шарпе рацио (на валидации)
"""

import csv
import glob
import os
import math
from collections import defaultdict
from io import StringIO

DATA = "./data"


def mean(arr):
    return sum(arr) / len(arr) if arr else 0


def var(arr, mu=None):
    if not arr:
        return 0
    mu = mu or mean(arr)
    return sum((x - mu) ** 2 for x in arr) / len(arr)


def cov(x, y):
    if len(x) != len(y):
        return 0
    mx, my = mean(x), mean(y)
    return sum((x[i] - mx) * (y[i] - my) for i in range(len(x))) / len(x)


def linear_regression(x_list, y_list):
    """Минимизируем E[(y - a*x - b)^2] нормальными уравнениями."""
    if len(x_list) < 2:
        return 0, 0
    x = [v for v in x_list if v is not None]
    y = [y_list[i] for i, v in enumerate(x_list) if v is not None]
    if len(x) < 2:
        return 0, 0

    vx = var(x)
    if vx == 0:
        return 0, mean(y)
    a = cov(x, y) / vx
    b = mean(y) - a * mean(x)
    return a, b


def load_ticker(csv_file):
    """Загружает одну акцию, возвращает список dict (Date, O, H, L, C, AdjClose, Volume)."""
    rows = []
    try:
        with open(csv_file, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except Exception:
        pass
    return rows


def ma(prices, window):
    """Скользящее среднее."""
    if len(prices) < window:
        return None
    return mean(prices[-window:])


def build_features(rows):
    """Преобразует OHLCV в признаки.

    Возвращает список (дата, ret, ma20, ma50, volume_ratio)
    где ret = логарифмическая доходность.
    """
    prices = []
    features = []

    for i, row in enumerate(rows):
        try:
            adj_close = float(row.get("AdjClose", row.get("Close", 0)))
            volume = float(row.get("Volume", 0))
            date = row.get("Date", "")

            if adj_close <= 0:
                continue
            prices.append(adj_close)

            if i == 0:
                continue  # Не можем посчитать ret на первом баре

            ret = math.log(adj_close / prices[-2]) if prices[-2] > 0 else 0
            ma20_val = ma(prices, 20)
            ma50_val = ma(prices, 50)
            vol_ratio = (
                volume / mean([float(rows[max(0, j)].get("Volume", 1))
                               for j in range(max(0, i - 20), i)])
                if i > 0
                else 1
            )

            features.append(
                {
                    "date": date,
                    "ret": ret,
                    "ma20": ma20_val,
                    "ma50": ma50_val,
                    "vol_ratio": vol_ratio,
                    "close": prices[-1],
                }
            )
        except (ValueError, IndexError):
            continue

    return features


def main():
    print("=== Baseline model on financial dataset ===\n")

    csv_files = glob.glob(os.path.join(DATA, "market/equities/*.csv"))[:50]  # первых 50 акций
    print(f"Обучение на {len(csv_files)} тикерах...\n")

    all_preds = []
    all_true = []

    for i, csv_file in enumerate(csv_files):
        ticker = os.path.basename(csv_file)[:-4]
        rows = load_ticker(csv_file)
        if not rows or len(rows) < 100:
            continue

        # Строим признаки
        features = build_features(rows)
        if len(features) < 50:
            continue

        # Split: 80/20
        split = int(0.8 * len(features))
        train = features[:split]
        test = features[split:]

        if not train or not test:
            continue

        # Обучаем: признак MA20/MA50 ratio → целевая доходность через день
        x_train = [
            (f["ma20"] / (f["ma50"] + 1e-9) if f["ma50"] else 1)
            if f["ma20"] and f["ma50"]
            else None
            for f in train
        ]
        y_train = [train[min(i + 1, len(train) - 1)]["ret"] for i in range(len(train))]

        a, b = linear_regression(x_train, y_train)

        # Тест
        for j, f in enumerate(test):
            if f["ma20"] and f["ma50"]:
                x_pred = f["ma20"] / (f["ma50"] + 1e-9)
                y_pred = a * x_pred + b
                y_true = test[min(j + 1, len(test) - 1)]["ret"]
                all_preds.append(y_pred)
                all_true.append(y_true)

        print(f"  [{i+1}] {ticker}: {len(features)} obs, model a={a:.3f} b={b:.5f}")

    if all_preds:
        # Метрики
        correlation = cov(all_preds, all_true) / math.sqrt(
            var(all_preds) * var(all_true) + 1e-9
        )
        mean_ret = mean(all_true)
        std_ret = math.sqrt(var(all_true))
        sharpe = (mean_ret / (std_ret + 1e-9)) * math.sqrt(252)  # годовой

        print(f"\nВалидация ({len(all_preds)} наблюдений):")
        print(f"  Корреляция: {correlation:.3f}")
        print(f"  Доходность (тестовая): {mean_ret*100:.2f}% в день")
        print(f"  Волатильность: {std_ret*100:.2f}%")
        print(f"  Шарпе (годовой): {sharpe:.2f}")
        print(f"\n✓ Готово к использованию для ML-обучения!")
    else:
        print("\nНедостаточно данных для обучения.")


if __name__ == "__main__":
    main()
