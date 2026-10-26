"""Шаг 3. Разбиение по времени на исходную часть и порции «новых» данных.

В данных есть год, поэтому делим по времени: ранние годы — исходная часть (~60 % непустых
значений), следующие годы — порции batch_01 … batch_N (каждая порция — несколько
последовательных лет, как очередная годовая публикация статистики).

Результат:
  data/processed/base.csv
  data/incoming/batch_01.csv …
  data/incoming/split_summary.json
"""
import json

import numpy as np
import pandas as pd

from src.config import load_params
from src.features.indicators import indicator_columns


def main():
    params = load_params()
    paths, cfg = params["paths"], params["split"]
    panel = pd.read_csv(paths["interim_dir"] / "panel.csv")
    cols = indicator_columns(params)

    # сколько непустых значений по странам (без агрегатов) даёт каждый год
    per_year = panel[~panel["is_aggregate"]].groupby("year")[cols].count().sum(axis=1).sort_index()
    share = per_year.cumsum() / per_year.sum()
    cutoff = int(share.index[np.searchsorted(share.to_numpy(), cfg["base_fraction"])])
    rest_years = [y for y in per_year.index if y > cutoff]

    paths["processed_dir"].mkdir(parents=True, exist_ok=True)
    paths["incoming_dir"].mkdir(parents=True, exist_ok=True)
    base = panel[panel["year"] <= cutoff]
    base.to_csv(paths["processed_dir"] / "base.csv", index=False)

    def info(df):
        real = df[~df["is_aggregate"]]
        return {"years": [int(df["year"].min()), int(df["year"].max())], "rows": len(df),
                "countries": int(real["country_code"].nunique()),
                "values": int(real[cols].count().sum())}

    summary = {"cutoff_year": cutoff, "base": info(base)}
    for i, years in enumerate(np.array_split(np.array(rest_years), cfg["n_batches"]), start=1):
        if len(years) == 0:
            continue
        batch = panel[panel["year"].isin(years)]
        name = f"batch_{i:02d}.csv"
        batch.to_csv(paths["incoming_dir"] / name, index=False)
        summary[name] = info(batch)

    (paths["incoming_dir"] / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(v["values"] for k, v in summary.items() if isinstance(v, dict))
    print(f"Граница исходной части: {cutoff} год")
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"{k:<14} годы {v['years'][0]}–{v['years'][1]}, строк {v['rows']:>5}, "
                  f"значений {v['values']:>6} ({v['values'] / total:.1%})")


if __name__ == "__main__":
    main()
