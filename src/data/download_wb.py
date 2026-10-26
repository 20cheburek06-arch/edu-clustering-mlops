"""Шаг 1. Скачивание данных из World Bank Indicators API.

Скачивает показатели из params.yaml за указанные годы и справочник стран.
Результат (исходные данные, далее не изменяются):
  data/raw/wb_education_long.csv — строка = страна × показатель × год
  data/raw/wb_countries.csv       — справочник: регион, группа дохода, признак агрегата
  data/raw_manifest.json          — файл-описание: дата выгрузки, число строк, контрольные суммы

Повторный запуск не перекачивает данные, если файлы уже есть (флаг --force — перекачать).
"""
import argparse
import hashlib
import json
import time
from datetime import datetime

import pandas as pd
import requests

from src.config import ROOT, load_params


def get_json(url: str, params: dict, tries: int = 5) -> list:
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, list) and len(data) == 2:
                return data
            raise ValueError(f"Неожиданный ответ API: {str(data)[:200]}")
        except Exception as e:
            if attempt == tries:
                raise
            print(f"  ошибка ({e}), повтор {attempt}/{tries - 1} через {2 * attempt} с")
            time.sleep(2 * attempt)


def fetch_all_pages(url: str, params: dict) -> list:
    meta, rows = get_json(url, {**params, "page": 1})
    rows = rows or []
    for page in range(2, int(meta.get("pages", 1)) + 1):
        rows += get_json(url, {**params, "page": page})[1] or []
    return rows


def md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="перекачать, даже если файлы есть")
    args = parser.parse_args(argv)

    params = load_params()
    cfg = params["download"]
    raw_dir = params["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    long_path, countries_path = raw_dir / "wb_education_long.csv", raw_dir / "wb_countries.csv"
    if long_path.exists() and countries_path.exists() and not args.force:
        print("Исходные данные уже скачаны (data/raw). Для повторной выгрузки: python run.py download --force")
        return

    base = cfg["source"].rstrip("/")
    y0, y1 = cfg["years"]

    print("Справочник стран...")
    countries = fetch_all_pages(f"{base}/country", {"format": "json", "per_page": 400})
    cdf = pd.DataFrame([{
        "country_code": c["id"],
        "country_name": c["name"],
        "region": (c.get("region") or {}).get("value", ""),
        "income_group": (c.get("incomeLevel") or {}).get("value", ""),
        "is_aggregate": (c.get("region") or {}).get("value", "") in ("Aggregates", ""),
    } for c in countries])
    cdf.to_csv(countries_path, index=False)
    print(f"  записей: {len(cdf)}, из них агрегатов (регионы, группы): {int(cdf['is_aggregate'].sum())}")

    rows = []
    for code, short in cfg["indicators"].items():
        print(f"Показатель {code} ({short})...")
        data = fetch_all_pages(f"{base}/country/all/indicator/{code}",
                               {"format": "json", "date": f"{y0}:{y1}", "per_page": 20000})
        for d in data:
            rows.append({
                "country_code": d.get("countryiso3code") or (d.get("country") or {}).get("id"),
                "country_name": (d.get("country") or {}).get("value"),
                "indicator_code": code,
                "indicator": short,
                "year": int(d["date"]),
                "value": d.get("value"),
            })
        print(f"  строк: {len(data)}, непустых: {sum(d.get('value') is not None for d in data)}")
    long_df = pd.DataFrame(rows)
    long_df.to_csv(long_path, index=False)

    manifest = {
        "source": base,
        "downloaded": datetime.now().isoformat(timespec="seconds"),
        "years": [y0, y1],
        "indicators": cfg["indicators"],
        "files": [{"name": p.name, "rows": int(n), "bytes": p.stat().st_size, "md5": md5(p)}
                  for p, n in [(long_path, len(long_df)), (countries_path, len(cdf))]],
        "non_empty_values": int(long_df["value"].notna().sum()),
    }
    (ROOT / "data" / "raw_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {len(long_df)} строк, непустых значений {manifest['non_empty_values']}")


if __name__ == "__main__":
    main()
