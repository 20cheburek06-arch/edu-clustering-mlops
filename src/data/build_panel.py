"""Шаг 2. Панель «страна × год».

Разворачивает длинную таблицу (страна × показатель × год) в панель:
одна строка = страна и год, столбцы = показатели. Добавляет регион, группу дохода
и признак агрегата (World, Euro area, High income и т. п. — это не страны).
Результат: data/interim/panel.csv
"""
import pandas as pd

from src.config import load_params
from src.features.indicators import indicator_columns


def main():
    params = load_params()
    raw, interim = params["paths"]["raw_dir"], params["paths"]["interim_dir"]
    interim.mkdir(parents=True, exist_ok=True)
    long_df = pd.read_csv(raw / "wb_education_long.csv")
    countries = pd.read_csv(raw / "wb_countries.csv")

    cols = indicator_columns(params)
    panel = (long_df.pivot_table(index=["country_code", "year"], columns="indicator", values="value", aggfunc="first")
             .reindex(columns=cols).reset_index())
    names = long_df.drop_duplicates("country_code").set_index("country_code")["country_name"]
    panel.insert(1, "country_name", panel["country_code"].map(names))
    meta = countries.set_index("country_code")
    panel.insert(2, "region", panel["country_code"].map(meta["region"]))
    panel.insert(3, "income_group", panel["country_code"].map(meta["income_group"]))
    # код, которого нет в справочнике, тоже считаем «не страной»
    panel.insert(4, "is_aggregate", panel["country_code"].map(meta["is_aggregate"]).fillna(True).astype(bool))
    panel["n_filled"] = panel[cols].notna().sum(axis=1)
    panel = panel.sort_values(["year", "country_code"]).reset_index(drop=True)
    panel.to_csv(interim / "panel.csv", index=False)

    real = panel[~panel["is_aggregate"]]
    print(f"Панель: {len(panel)} строк (страна × год), стран: {real['country_code'].nunique()}, "
          f"агрегатов: {panel.loc[panel['is_aggregate'], 'country_code'].nunique()}, "
          f"годы: {panel['year'].min()}–{panel['year'].max()}, показателей: {len(cols)}")
    print(f"Сохранено: {interim / 'panel.csv'}")


if __name__ == "__main__":
    main()
