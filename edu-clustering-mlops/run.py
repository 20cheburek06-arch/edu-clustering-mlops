#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Единая точка запуска проекта edu-clustering-mlops.

Запуск без аргументов выводит список доступных этапов:
    python run.py download     # выгрузка данных из World Bank API
    python run.py pipeline      # построение панели и разбиение base/test
    python run.py eda           # разведочный анализ (ПР № 2)
    python run.py train         # обучение и сравнение моделей (ПР № 3)
    python run.py report        # генерация отчёта .docx по ПР № 3
    python run.py all           # выполнить все этапы по порядку
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STAGES = {
    "download": "src/data/download_wb.py",
    "pipeline": "src/data/make_panel.py",
    "eda":      "src/eda/eda.py",
    "train":    "src/models/pr3_experiments.py",
    "report":   "src/models/pr3_generate_docx.py",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES and sys.argv[1] != "all":
        print(__doc__)
        print("Доступные этапы:", ", ".join(list(STAGES) + ["all"]))
        sys.exit(0)

    target = sys.argv[1]
    if target == "all":
        scripts = list(STAGES.values())
    else:
        scripts = [STAGES[target]]

    for s in scripts:
        path = ROOT / s
        if not path.exists():
            print(f"⚠ Скрипт не найден: {path}")
            continue
        print(f"\n=== Запуск: {s} ===")
        subprocess.run([PY, str(path)], check=False, cwd=ROOT)


if __name__ == "__main__":
    main()
