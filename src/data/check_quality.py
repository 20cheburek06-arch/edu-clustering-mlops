"""Шаг 5. Проверка качества порции данных (требования DQ-01…DQ-08 из отчёта).

Пример:  python run.py check --batch data/incoming/batch_01.csv
Пишет reports/quality/<порция>_report.json и data/validated/<порция>_valid.csv.
Код возврата 1 — порция не обрабатывается.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_params
from src.features.indicators import PP_INDICATORS, RANGE_TYPE, indicator_columns


def check_batch(batch_path: Path, params: dict) -> dict:
    q, paths = params["quality"], params["paths"]
    cols = indicator_columns(params)
    batch = pd.read_csv(batch_path)
    base = pd.read_csv(paths["processed_dir"] / "base.csv")
    countries = pd.read_csv(paths["raw_dir"] / "wb_countries.csv")
    real_codes = set(countries.loc[~countries["is_aggregate"], "country_code"])

    report = {"batch": batch_path.name, "n_records": len(batch), "rules": [], "status": "accepted"}

    def rule(rid, text, n_bad, action, critical=False):
        report["rules"].append({"id": rid, "requirement": text, "violations": int(n_bad),
                                "action": action if n_bad else "—", "passed": bool(n_bad == 0)})
        if critical and n_bad:
            report["status"] = "rejected"

    # DQ-01: ключ (страна, год) уникален и не пуст → порция не обрабатывается
    bad = batch[["country_code", "year"]].isna().any(axis=1).sum() + batch.duplicated(["country_code", "year"]).sum()
    rule("DQ-01", "ключ (country_code, year) уникален и не пуст", bad, "порция не обрабатывается", critical=True)

    # DQ-02: состав столбцов совпадает с ожидаемым → порция не обрабатывается
    missing_cols = [c for c in cols + ["country_code", "year"] if c not in batch.columns]
    rule("DQ-02", "есть все ожидаемые показатели", len(missing_cols),
         f"порция не обрабатывается (нет: {missing_cols})", critical=True)
    if missing_cols:
        return report

    # DQ-03: годы порции новее исходной части → порция не обрабатывается
    overlap = batch["year"].le(base["year"].max()).sum()
    rule("DQ-03", f"годы порции позже {int(base['year'].max())} (нет пересечения с исходной частью)", overlap,
         "порция не обрабатывается", critical=True)

    # DQ-04: запись относится к стране, а не к агрегату → запись исключается
    agg = ~batch["country_code"].isin(real_codes)
    rule("DQ-04", "код относится к стране, а не к региону/группе стран", agg.sum(), "запись исключается, предупреждение")
    clean = batch[~agg].copy()

    # DQ-05: значения в допустимом диапазоне → значение заменяется пропуском
    n_bad = 0
    for c in cols:
        lo, hi = q["ranges"][RANGE_TYPE[c]]
        m = (clean[c] < lo) | (clean[c] > hi)
        n_bad += int(m.sum())
        clean.loc[m, c] = np.nan
    rule("DQ-05", "значения показателей в допустимых диапазонах", n_bad, "значение заменяется пропуском, предупреждение")

    # DQ-06: доля заполненных ячеек не ниже порога → порция не обрабатывается
    fill = clean[cols].notna().mean().mean() if len(clean) else 0
    rule("DQ-06", f"заполнено ≥ {q['min_batch_fill']:.0%} ячеек (факт {fill:.1%})",
         int(fill < q["min_batch_fill"]), "порция не обрабатывается", critical=True)

    # DQ-07: скачок за год не больше порога (для показателей в %) → предупреждение
    hist = pd.concat([base[~base["is_aggregate"]], clean]).sort_values("year")
    jumps = 0
    for c in [c for c in PP_INDICATORS if c in cols]:
        s = hist[["country_code", "year", c]].dropna()
        d = s.groupby("country_code")[c].diff().abs()
        dy = s.groupby("country_code")["year"].diff()
        m = (d / dy > q["max_jump_pp"]) & s["year"].isin(clean["year"].unique())
        jumps += int(m.sum())
    rule("DQ-07", f"изменение показателя ≤ {q['max_jump_pp']} п.п. в год", jumps,
         "предупреждение (возможна смена методики)")

    # DQ-08: страна встречалась в исходной части → предупреждение
    new = (~clean["country_code"].isin(base["country_code"])).sum()
    rule("DQ-08", "страна присутствует в исходной части", new, "предупреждение: нет истории для сравнения")

    report["n_excluded"] = int(agg.sum())
    report["n_valid"] = len(clean)
    report["fill_share"] = round(float(fill), 4)
    if report["status"] == "accepted":
        out = ROOT / "data" / "validated"
        out.mkdir(parents=True, exist_ok=True)
        clean.to_csv(out / batch_path.name.replace(".csv", "_valid.csv"), index=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, help="например data/incoming/batch_01.csv")
    args = parser.parse_args(argv)
    params = load_params()
    path = Path(args.batch)
    path = path if path.is_absolute() else ROOT / path
    report = check_batch(path, params)
    out_dir = params["paths"]["reports_dir"] / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / path.name.replace(".csv", "_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Порция {report['batch']}: {report['status'].upper()}, записей {report['n_records']}, "
          f"прошло {report.get('n_valid', 0)}, исключено {report.get('n_excluded', 0)}")
    for r in report["rules"]:
        print(f"  [{'OK ' if r['passed'] else 'ERR'}] {r['id']} {r['requirement']}: нарушений {r['violations']} {r['action']}")
    print(f"Отчёт: {out}")
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    sys.exit(main())
