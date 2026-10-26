# Кластеризация стран по показателям системы образования

Учебный проект по дисциплине «Технологии и инструментарий машинного обучения» (РТУ МИРЭА).
Страны группируются по профилю системы образования (охват, завершение обучения, грамотность,
учителя, расходы), результат показывается аналитику на дашборде с картой.

Данные: World Bank Indicators API (показатели Education Statistics / WDI), 14 показателей, 2000–2023 годы.

## Структура

```
edu-clustering-mlops/
├── data/
│   ├── raw/                     # выгрузка из API: wb_education_long.csv, wb_countries.csv (не изменяется)
│   ├── raw_manifest.json        # файл-описание выгрузки: дата, строки, контрольные суммы
│   ├── interim/panel.csv        # панель «страна × год × показатели»
│   ├── processed/base.csv       # исходная часть (ранние годы, ~60 % значений)
│   ├── incoming/                # порции новых данных batch_01.csv … batch_04.csv (следующие годы)
│   └── validated/               # порции после проверки качества (создаётся автоматически)
├── docs/diagrams/               # диаграммы C4 и UML (PlantUML)
├── reports/
│   ├── figures/                 # графики EDA
│   ├── quality/                 # отчёты проверки порций
│   └── eda_summary.md           # сводка EDA с числами
├── src/
│   ├── data/download_wb.py      # шаг 1: скачивание из API
│   ├── data/build_panel.py      # шаг 2: панель страна × год
│   ├── data/split_data.py       # шаг 3: разбиение по годам
│   ├── eda/eda.py               # шаг 4: разведочный анализ
│   ├── data/check_quality.py    # шаг 5: проверка качества порции
│   └── features/                # справочник показателей, срез «профиль страны»
├── params.yaml                  # все параметры: показатели, годы, seed, доли, пороги
├── requirements.txt
└── run.py                       # единая точка запуска
```

## Запуск (Windows)

Подробная пошаговая инструкция: [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py all
```

## Воспроизводимость

- выгрузка сохраняется в `data/raw` один раз и дальше не меняется, её состояние — в `data/raw_manifest.json`;
- все параметры и `seed = 42` — в `params.yaml`;
- весь пайплайн запускается одной командой `python run.py all`.
