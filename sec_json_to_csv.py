#!/usr/bin/env python3
"""
SEC companyfacts JSON → плоские CSV-таблицы.

Преобразует XBRL JSON (данные отчётности) в табличный формат:
  - features/ticker.csv: фичи по периодам (выручка, прибыль, активы…)
  - features/meta.csv: справочник фичей (description, unit…)

Используется только стандартная библиотека.
"""

import json
import csv
import glob
import os
from collections import defaultdict

DATA = "./data"
OUT = "./features"
os.makedirs(OUT, exist_ok=True)

def extract_features_from_xbrl(json_file):
    """Из companyfacts JSON достаёт табличные признаки.

    Возвращает (ticker, frames_dict) где frames_dict[frame_tag] = list[dict(концепт, значение, дата, ...)]
    """
    with open(json_file) as f:
        doc = json.load(f)

    ticker = doc.get("entityName", os.path.basename(json_file)[:-5])
    cik = doc.get("cik_str")
    frames = defaultdict(list)

    # перебираем все концепты (выручка, активы, задолженность…)
    for ns, concepts in doc.get("facts", {}).items():
        for concept, units_dict in concepts.items():
            for unit, observations in units_dict.items():
                for obs in observations or []:
                    frame = obs.get("frame", "instant")  # FY2023, CY2023Q1…
                    val = obs.get("val")
                    end = obs.get("end")
                    start = obs.get("start")
                    filed = obs.get("filed")

                    if val is None:
                        continue

                    rec = {
                        "concept": f"{ns}:{concept}",
                        "value": val,
                        "unit": unit,
                        "end": end,
                        "start": start,
                        "filed": filed,
                        "frame": frame,
                    }
                    frames[frame].append(rec)

    return ticker, frames


def main():
    json_files = glob.glob(os.path.join(DATA, "fundamentals", "*.json"))
    print(f"Обработка {len(json_files)} компаний...")

    # собираем справочник всех концептов и юнитов
    meta = {}
    ticker_data = defaultdict(dict)

    for json_file in json_files:
        try:
            ticker, frames = extract_features_from_xbrl(json_file)
            for frame_tag, recs in frames.items():
                if frame_tag not in ticker_data[ticker]:
                    ticker_data[ticker][frame_tag] = recs
        except Exception as e:
            print(f"  skip {os.path.basename(json_file)}: {e}")
            continue

    # пишем features/ticker.csv для каждой компании
    count = 0
    for ticker, frames in ticker_data.items():
        out_csv = os.path.join(OUT, f"{ticker}_features.csv")
        rows = []
        for frame_recs in frames.values():
            rows.extend(frame_recs)

        if rows:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            count += 1

    print(f"✓ Выписано CSV для {count} тикеров в {OUT}/")


if __name__ == "__main__":
    main()
