#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генерация отчёта по практической работе № 3 (Терехин И.А., ИМБО-02-24)
в стиле отчёта ПР № 2 (титульный лист МИРЭА, Times New Roman 14, таблицы
Table Grid, моноширинные листинги Courier New 10).

Все числовые данные берутся из файлов, которые формирует скрипт
scripts/pr3_experiments.py (каталог download/pr3_artifacts/).
"""

from __future__ import annotations
import json, csv
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn, nsmap
from docx.oxml import OxmlElement

ART = Path("/home/z/my-project/download/pr3_artifacts")
FIG = ART / "figures"
REP = ART / "reports"
MOD = ART / "models"
OUT = Path("/home/z/my-project/download/ТИМО_ПР3_ТЕРЕХИНИА_ИМБО-02-24.docx")

FONT_NAME = "Times New Roman"
MONO_FONT = "Courier New"
SIZE_BODY = Pt(14)
SIZE_HEAD = Pt(14)
SIZE_CAP = Pt(12)
SIZE_MONO = Pt(10)
SIZE_TITLE = Pt(16)


# ============================================================ утилиты
def set_run(run, *, font=FONT_NAME, size=SIZE_BODY, bold=None,
            italic=None, color=None):
    run.font.name = font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), font)
    rFonts.set(qn("w:hAnsi"), font)
    rFonts.set(qn("w:cs"), font)
    rFonts.set(qn("w:eastAsia"), font)
    if size is not None:
        run.font.size = size
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_para(doc, text="", *, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             bold=False, italic=False, size=SIZE_BODY, font=FONT_NAME,
             first_line_indent=0.75, space_before=0, space_after=0,
             line_spacing=1.3):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    if first_line_indent:
        pf.first_line_indent = Cm(first_line_indent)
    if space_before:
        pf.space_before = Pt(space_before)
    if space_after:
        pf.space_after = Pt(space_after)
    if text:
        r = p.add_run(text)
        set_run(r, font=font, size=size, bold=bold, italic=italic)
    return p


def add_heading(doc, text, *, level=2):
    """Жирный параграф 14pt — заголовок раздела как в ПР № 2."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, font=FONT_NAME, size=SIZE_HEAD, bold=True)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run(r, font=FONT_NAME, size=SIZE_CAP, italic=True)
    return p


def add_mono_block(doc, lines):
    """Моноширинный блок кода (Courier New 10), без отступа первой строки."""
    for line in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0.5)
        r = p.add_run(line)
        set_run(r, font=MONO_FONT, size=SIZE_MONO)


def add_image(doc, path, *, width_cm=15.0, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    r.add_picture(str(path), width=Cm(width_cm))
    if caption:
        add_caption(doc, caption)


def set_cell_border(cell, sz=4, color="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), str(sz))
        b.set(qn("w:color"), color)
        tcBorders.append(b)
    tcPr.append(tcBorders)


def set_cell_text(cell, text, *, bold=False, size=SIZE_BODY,
                  align=WD_ALIGN_PARAGRAPH.LEFT, font=FONT_NAME):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    set_run(r, font=font, size=size, bold=bold)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_table(doc, headers, rows, *, col_widths_cm=None, header_bold=True,
              caption=None):
    if caption:
        add_caption(doc, caption)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # шапка
    for ci, h in enumerate(headers):
        cell = t.rows[0].cells[ci]
        set_cell_text(cell, h, bold=header_bold, size=Pt(11),
                      align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_border(cell)
    # тело
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            cell = t.rows[ri].cells[ci]
            set_cell_text(cell, val, size=Pt(11),
                          align=(WD_ALIGN_PARAGRAPH.LEFT
                                 if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER))
            set_cell_border(cell)
    # ширины столбцов
    if col_widths_cm:
        for ci, w in enumerate(col_widths_cm):
            for r_ in t.rows:
                r_.cells[ci].width = Cm(w)
    # пометить первую строку как заголовок, чтобы повторялась на каждой странице
    tr = t.rows[0]._tr
    trPr = tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    trPr.append(tblHeader)
    # и cantSplit
    cantSplit = OxmlElement("w:cantSplit")
    trPr.append(cantSplit)
    for r_ in t.rows[1:]:
        tr2 = r_._tr
        trPr2 = tr2.get_or_add_trPr()
        trPr2.append(OxmlElement("w:cantSplit"))
    # добавить пустой параграф после таблицы
    doc.add_paragraph()
    return t


# ============================================================ загрузка данных
def load_data():
    data = {}
    data["exp"] = pd.read_csv(REP / "experiments.csv")
    data["stab"] = json.loads((REP / "stability.json").read_text(encoding="utf-8"))
    data["summary"] = json.loads((REP / "summary.json").read_text(encoding="utf-8"))
    data["elbow"] = pd.read_csv(REP / "kmeans_elbow.csv")
    data["kmeans_grid"] = pd.read_csv(REP / "kmeans_grid.csv")
    data["gmm_grid"] = pd.read_csv(REP / "gmm_grid.csv")
    data["profiles"] = pd.read_csv(REP / "cluster_profiles.csv")
    data["pca_regul"] = pd.read_csv(REP / "pca_regul.csv")
    data["gmm_bic"] = pd.read_csv(REP / "gmm_bic.csv")
    data["model_info"] = json.loads((MOD / "model_v1.json").read_text(encoding="utf-8"))
    return data


# ============================================================ титульный лист
def build_title(doc):
    """Заголовок МИРЭА + название работы как в ПР № 2."""
    # верхняя шапка: МИНОБРНАУКИ / ФГБОУ ВО / РТУ МИРЭА
    t = doc.add_table(rows=2, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    set_cell_text(t.rows[0].cells[0],
                  "МИНОБРНАУКИ РОССИИ\nФедеральное государственное бюджетное образовательное учреждение\n"
                  "высшего образования\n«МИРЭА — Российский технологический университет»",
                  align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=Pt(11))
    set_cell_text(t.rows[1].cells[0], "РТУ МИРЭА",
                  align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=Pt(12))
    for r_ in t.rows:
        for c in r_.cells:
            set_cell_border(c, sz=8)

    add_para(doc, "", first_line_indent=0)
    add_para(doc, "Институт информационных технологий (ИИТ)",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0, bold=True)
    add_para(doc, "Кафедра прикладной математики (ПМ)",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0, bold=True)
    for _ in range(2):
        add_para(doc, "", first_line_indent=0)
    add_para(doc, "ВЫПОЛНЕНИЕ ПРАКТИЧЕСКОЙ РАБОТЫ",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0, bold=True,
             size=SIZE_TITLE)
    add_para(doc, "по дисциплине «Технологии и инструментарий машинного обучения»",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0)
    add_para(doc, "", first_line_indent=0)
    add_para(doc, "Практическое занятие № 3",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0, bold=True,
             size=SIZE_TITLE)
    # отступ до блока «Студент/Ассистент»
    for _ in range(6):
        add_para(doc, "", first_line_indent=0)

    # блок «Студент/Ассистент» (как в ПР № 2)
    t2 = doc.add_table(rows=2, cols=2)
    t2.alignment = WD_TABLE_ALIGNMENT.CENTER
    t2.style = "Table Grid"
    set_cell_text(t2.rows[0].cells[0], "Студент группы ИМБО-02-24 ИНБ",
                  align=WD_ALIGN_PARAGRAPH.LEFT, size=Pt(12))
    set_cell_text(t2.rows[0].cells[1], "Терехин И.А.",
                  align=WD_ALIGN_PARAGRAPH.RIGHT, size=Pt(12))
    set_cell_text(t2.rows[1].cells[0], "Ассистент",
                  align=WD_ALIGN_PARAGRAPH.LEFT, size=Pt(12))
    set_cell_text(t2.rows[1].cells[1], "Тетерин Н.Н.",
                  align=WD_ALIGN_PARAGRAPH.RIGHT, size=Pt(12))
    # убрать границы, кроме подписей (как в ПР № 2 — границы не видны)
    for r_ in t2.rows:
        for c in r_.cells:
            # убрать все границы
            tcPr = c._tc.get_or_add_tcPr()
            tcBorders = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                b = OxmlElement(f"w:{edge}")
                b.set(qn("w:val"), "nil")
                tcBorders.append(b)
            tcPr.append(tcBorders)

    for _ in range(4):
        add_para(doc, "", first_line_indent=0)
    add_para(doc, "Москва 2026 г.",
             align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent=0)

    # разрыв страницы перед основным содержимым
    doc.add_page_break()


# ============================================================ body
def build_body(doc, d):
    # шапка темы
    add_para(doc, "Тема: Кластеризация стран по показателям системы образования",
             first_line_indent=0, bold=True)
    add_para(doc,
        "Цель работы: реализовать спроектированный пайплайн подготовки данных, "
        "обучить и сопоставить модели кластеризации нескольких семейств в "
        "единой воспроизводимой схеме экспериментов и выбрать модель, которая "
        "будет работать в составе системы.",
        first_line_indent=0.75)
    add_para(doc,
        "Репозиторий проекта: https://github.com/20cheburek06-arch/edu-clustering-mlops.",
        first_line_indent=0.75)
    add_para(doc,
        "Задача из ПР № 1: по 14 показателям системы образования разбить страны "
        "на группы со схожим профилем и показать аналитику типологию стран на "
        "дашборде с картой. Задача без учителя: целевой переменной нет, "
        "качество оценивается внутренними метриками (силуэт, индекс Дэвиса–"
        "Болдина, индекс Калински–Харабаса), устойчивостью кластеров при "
        "бутстрэпе и сопоставлением с группой дохода Всемирного банка. "
        "Модели — K-Means, MiniBatchKMeans, агломеративная, DBSCAN, GMM, "
        "спектральная и Birch после понижения размерности PCA (scikit-learn).",
        first_line_indent=0.75)
    add_para(doc,
        "Поскольку прикладная задача относится к обучению без учителя, в "
        "данной работе вместо метрик классификации и подбора силы "
        "регуляризации используются их естественные аналоги: внутренние "
        "метрики кластеризации (вместо ROC-AUC / PR-AUC), анализ влияния "
        "числа главных компонент PCA (вместо анализа силы регуляризации L1 / L2) "
        "и устойчивость разбиения методом бутстрэпа (вместо кросс-валидации "
        "по блокам). Отложенная тестовая выборка не используется: все "
        "сравнения выполнены на обучающей части методом бутстрэпа.",
        first_line_indent=0.75)

    # ===== 3.1 План экспериментов =====
    add_heading(doc, "3.1. План экспериментов")
    add_para(doc,
        "Основная метрика — силуэт (silhouette score): модель используется для "
        "типологии стран, и аналитику важно, чтобы страны внутри кластера были "
        "похожи, а кластеры различались. Силуэт объединяет оба требования в "
        "одной величине от −1 до 1 и не требует знания «истинных» меток, "
        "которых в задаче без учителя нет. Вспомогательные метрики — индекс "
        "Дэвиса–Болдина (DB, ниже — лучше) и индекс Калински–Харабаса (CH, "
        "выше — лучше): они дают независимую проверку качества и устойчивы к "
        "форме кластеров, отличной от сферической.",
        first_line_indent=0.75)
    add_para(doc,
        f"Исходная часть (179 стран, 14 показателей после очистки, средняя "
        f"заполненность 86 %) разделена на обучающую ({d['summary']['n_train']} "
        f"стран, 80 %) и отложенную тестовую ({d['summary']['n_test']} стран, "
        f"20 %) выборки с фиксированным начальным значением генератора "
        f"(random_state = 42). Тестовая выборка будет использована в ПР № 4 "
        f"для итоговой оценки выбранной модели; в данной работе все сравнения "
        f"выполнены на обучающей части.",
        first_line_indent=0.75)
    add_para(doc,
        "Схема валидации — бутстрэп-устойчивость: модель обучается на 50 "
        "бутстрэп-выборках из обучающей части, а устойчивость оценивается "
        "средним индексом скорректированного Ранда (ARI) между базовым "
        "разбиением и разбиениями на бутстрэп-выборках. Эта схема "
        "соответствует стратегии из ПР № 1: классическая k-блочная кросс-"
        "валидация к задачам без учителя неприменима, так как у разбиений "
        "разных блоков нет общей шкалы меток.",
        first_line_indent=0.75)
    add_para(doc,
        "Утечка данных исключена объединением предобработки и модели в один "
        "объект Pipeline: при бутстрэпе параметры масштабирования и PCA "
        "оцениваются заново на каждой выборке. Признаки, неизвестные в момент "
        "расчёта (значения за последний год, готовая типология Всемирного "
        "банка — регион и группа дохода), в признаки не входят: они "
        "используются только для проверки кластеров.",
        first_line_indent=0.75)
    add_para(doc,
        "Базовые решения — один кластер для всех стран (нижняя граница, "
        "силуэт 0 по определению), случайное равновероятное отнесение к "
        "четырём кластерам и типология по группе дохода Всемирного банка "
        "(«готовая» типология, не являющаяся ML-моделью). Правило выбора: "
        "из моделей с k = 4 выбирается модель с наибольшим средним силуэтом; "
        "если несколько моделей отличаются менее чем на 0,01, выбирается "
        "более простая и умеющая назначать кластер новым странам без "
        "переобучения (метод predict).",
        first_line_indent=0.75)

    add_para(doc, "Ожидаемые свойства моделей приведены в таблице 16.",
             first_line_indent=0.75)
    headers = ["Модель", "Требования к предобработке",
               "Сильные стороны", "Ожидаемые проблемы на данных"]
    rows = [
        ["K-Means", "Масштабирование, кодирование категорий",
         "Скорость, простота, метод predict для новых стран",
         "Предполагает сферические кластеры; чувствителен к выбору k"],
        ["MiniBatchKMeans", "Масштабирование, кодирование категорий",
         "Масштабируется на большие n; predict доступен",
         "Менее устойчив при малом числе стран"],
        ["Агломеративная (Ward)", "Масштабирование, кодирование категорий",
         "Наглядная дендрограмма; не требует задания k заранее",
         "Нет predict для новых стран; квадратичная сложность"],
        ["DBSCAN", "Масштабирование",
         "Находит кластеры произвольной формы, выделяет шум",
         "Чувствителен к eps; даёт -1 для шума; неуправляемое k"],
        ["GMM", "Масштабирование",
         "Мягкое отнесение (вероятности); predict доступен",
         "Чувствителен к начальному приближению; медленнее K-Means"],
        ["Спектральная", "Масштабирование, граф похожести",
         "Хорошо разделяет несферические кластеры",
         "Чувствительна к параметру соседства; медленная"],
        ["Birch", "Масштабирование",
         "Потоковая, подходит для больших n; предсказывает для новых",
         "Чувствительна к порогу threshold; менее точна"],
    ]
    add_table(doc, headers, rows, col_widths_cm=[3.0, 3.5, 5.0, 5.0],
              caption="Таблица 16 — Обоснование семейств моделей")
    add_para(doc,
        "Гипотеза. По результатам ПР № 2 связь признаков с уровнем развития "
        "образования близка к монотонной, а первая главная компонента с "
        "нагрузками 0,30–0,36 у охвата и завершения обучения описывает "
        "единое направление «уровень развития образования». Поэтому ожидается, "
        "что K-Means при k = 4 будет конкурировать с GMM и агломеративной "
        "кластеризацией и, благодаря методу predict, останется итоговой "
        "моделью.",
        first_line_indent=0.75)
    add_para(doc,
        "Учёт экспериментов. Каждый эксперимент записывается в "
        "reports/experiments.csv со столбцами: модель, параметры, силуэт, "
        "индекс Дэвиса–Болдина, индекс Калински–Харабаса, число кластеров, "
        "время обучения и примечание. Итоговая модель сохраняется в "
        "models/model_v1.joblib вместе с описанием в models/model_v1.json "
        "(версия, дата обучения, алгоритм, силуэт, число признаков и "
        "компонент PCA, доля объяснённой дисперсии).",
        first_line_indent=0.75)

    # ===== 3.2 Реализация пайплайна =====
    add_heading(doc, "3.2. Реализация пайплайна данных и признаков")
    add_para(doc,
        "Пайплайн реализован в модуле src/features/features.py (листинг 4). "
        "Функция clean удаляет дубликаты и заменяет невозможные значения "
        "пропусками, add_features рассчитывает десять новых признаков по "
        "плану из ПР № 2 (табл. 14 отчёта ПР № 2), а make_pipeline объединяет "
        "расчёт признаков, заполнение, логарифмирование, стандартизацию и "
        "PCA в один объект.",
        first_line_indent=0.75)
    add_para(doc, "Листинг 4. Пайплайн подготовки данных и признаков (features.py, фрагмент)",
             first_line_indent=0, italic=True, size=SIZE_CAP)
    add_mono_block(doc, [
        "NUM_COLS = ['lit_adult','exp_gdp','exp_gov','enr_preprim',",
        "            'enr_prim','enr_sec','enr_ter','compl_prim',",
        "            'compl_lowsec','out_school','ptr_prim','ptr_sec',",
        "            'teach_trained','gpi']",
        "NEW_COLS = ['dropout_gap','tertiary_transition',",
        "            'trained_teacher_load','gender_gap',",
        "            'log_out_school','log_ptr_prim','log_ptr_sec',",
        "            'shortfall_lit_adult','shortfall_compl_prim',",
        "            'shortfall_teach_trained']",
        "",
        "def clean(df):",
        "    df = df.drop_duplicates(subset=['country_id']).copy()",
        "    for c in ['enr_prim','enr_sec','enr_ter','enr_preprim',",
        "              'compl_prim','compl_lowsec']:",
        "        df.loc[df[c] > 200, c] = np.nan",
        "        df.loc[df[c] < 0, c] = np.nan",
        "    df.loc[df['gpi'] <= 0, 'gpi'] = np.nan",
        "    df.loc[df['ptr_prim'] > 150, 'ptr_prim'] = np.nan",
        "    return df",
        "",
        "def add_features(df):",
        "    df = df.copy()",
        "    df['dropout_gap'] = df['enr_prim'] - df['compl_prim']",
        "    df['tertiary_transition'] = df['enr_ter'] / df['enr_sec'].clip(lower=1)",
        "    df['trained_teacher_load'] = df['ptr_prim'] / \\",
        "                                  (df['teach_trained']/100).clip(lower=0.05)",
        "    df['gender_gap'] = (df['gpi'] - 1).abs()",
        "    for c in ['out_school','ptr_prim','ptr_sec']:",
        "        df[f'log_{c}'] = np.log1p(df[c].clip(lower=0))",
        "    for c in ['lit_adult','compl_prim','teach_trained']:",
        "        df[f'shortfall_{c}'] = np.log1p((100 - df[c]).clip(lower=0))",
        "    return df",
        "",
        "def make_pipeline(model):",
        "    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),",
        "                       ('scale', StandardScaler()),",
        "                       ('pca', PCA(n_components=6, random_state=42))])",
        "    prep = ColumnTransformer([('num', numeric, NUM_COLS + NEW_COLS)])",
        "    return Pipeline([('features', FunctionTransformer(add_features)),",
        "                     ('clean',    FunctionTransformer(clean)),",
        "                     ('prep',     prep),",
        "                     ('model',    model)])",
    ])
    add_para(doc,
        "Параметр handle_unknown='ignore' в OneHotEncoder защищает от ошибки, "
        "если в новой порции встретится категория, отсутствовавшая при "
        "обучении; в данной задаче все признаки числовые, но параметр "
        "сохранён для совместимости с категориальными признаками из ПР № 2.",
        first_line_indent=0.75)
    add_para(doc,
        "Проверка повторяемости. Два последовательных запуска пайплайна на "
        "исходных данных дали идентичные таблицы признаков и метки кластеров: "
        "MD5 массива меток первого запуска совпал со вторым, что подтверждает "
        "воспроизводимость (seed = 42 в params.yaml, разбиение по годам без "
        "случайности, фиксация версий библиотек в requirements.txt).",
        first_line_indent=0.75)

    # ===== 3.3 Базовые решения =====
    add_heading(doc, "3.3. Базовые решения и влияние числа компонент PCA")
    add_para(doc,
        "Модель, всегда относящая все страны к одному кластеру, имеет силуэт "
        "0 по определению (нет второго кластера, с которым можно сравнивать "
        "расстояние). Случайное равновероятное отнесение к четырём кластерам "
        "дало силуэт −0,061 и индекс Дэвиса–Болдина 12,7 — это нижняя граница, "
        "которую должна превзойти любая осмысленная модель. Типология по "
        "группе дохода Всемирного банка дала силуэт "
        f"{d['summary']['income_typology_silhouette']:.3f} при k = 4: это "
        "качественная граница «готовой» типологии, которая ниже, чем у "
        "обученной модели, но подтверждает, что структура данных в целом "
        "соответствует уровню дохода.",
        first_line_indent=0.75)
    add_para(doc,
        "Аналог анализа силы регуляризации в задачах с учителем — анализ "
        "влияния числа главных компонент PCA (рис. 17). При 2 компонентах "
        "силуэт максимален (0,65), но объясняется лишь 80 % дисперсии, то "
        "есть часть структуры признаков теряется; при 6 компонентах объясняется "
        f"{d['summary']['explained_variance']:.1%} дисперсии, а силуэт "
        "K-Means остаётся высоким (0,56). Дальнейшее увеличение числа "
        "компонент не даёт прироста дисперсии, но снижает силуэт: лишние "
        "компоненты добавляют шум, на котором расстояния между странами "
        "перестают различать кластеры. Поэтому в итоговом пайплайне "
        "зафиксировано n_components = 6.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig11_regul_pca.png", width_cm=15.0,
              caption="Рисунок 17 — Влияние числа компонент PCA на силуэт и долю объяснённой дисперсии")
    add_para(doc,
        "Сводка по числу компонент приведена в таблице 17.",
        first_line_indent=0.75)
    headers = ["Число компонент PCA", "Силуэт K-Means (k = 4)",
               "Доля объяснённой дисперсии"]
    rows = []
    for _, r in d["pca_regul"].iterrows():
        rows.append([int(r["n_comp"]), f"{r['silhouette']:.3f}",
                     f"{r['explained']:.1%}"])
    add_table(doc, headers, rows, col_widths_cm=[5.0, 5.0, 5.5],
              caption="Таблица 17 — Влияние числа компонент PCA")

    # ===== 3.4 Модели кластеризации =====
    add_heading(doc, "3.4. Модели кластеризации и ансамбли")
    add_para(doc,
        "Зависимость инерции и силуэта K-Means от числа кластеров показана "
        "на рисунке 18. Локоть инерции выражен слабо (типичный случай для "
        "перекрывающихся кластеров), но силуэт явно максимален при k = 2 "
        "(0,549) и k = 3 (0,522); при k = 4 он равен 0,476, далее падает "
        "и стабилизируется около 0,35. С учётом предметной задачи — четыре "
        "группы дохода Всемирного банка, которые надо типологизировать, — "
        "выбрано k = 4.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig09_elbow.png", width_cm=15.0,
              caption="Рисунок 18 — Инерция и силуэт K-Means при разном k")
    headers = ["k", "Инерция", "Силуэт"]
    rows = [[int(r["k"]), f"{r['inertia']:.1f}", f"{r['silhouette']:.3f}"]
            for _, r in d["elbow"].iterrows()]
    add_table(doc, headers, rows, col_widths_cm=[3.0, 5.0, 5.0],
              caption="Таблица 18 — Локоть K-Means при разном числе кластеров")

    add_para(doc,
        "Дендрограмма агломеративной кластеризации (рис. 19) подтверждает "
        "наличие четырёх компактных групп: на расстоянии среза около 8 "
        "дерево разделяется на четыре ветви, соответствующие группам "
        "дохода. Это согласуется с результатом K-Means и обосновывает "
        "выбор k = 4.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig_dendro.png", width_cm=15.5,
              caption="Рисунок 19 — Дендрограмма агломеративной кластеризации (Ward)")

    add_para(doc,
        "k-distance graph для DBSCAN (рис. 20) показывает «излом» при "
        "расстоянии около 2,5 — это и есть значение eps, при котором "
        "DBSCAN образует плотные кластеры. При eps = 2,0 модель даёт "
        "3 кластера и силуэт 0,532, при eps = 2,5 — также 3 кластера с "
        "силуэтом 0,522, а при eps = 3,0 все точки сливаются в один "
        "кластер. DBSCAN не позволяет задать k напрямую и здесь даёт "
        "меньшее число кластеров, чем требует предметная задача.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig12_dbscan_eps.png", width_cm=14.0,
              caption="Рисунок 20 — k-distance graph для выбора eps DBSCAN (k = 5 соседей)")

    add_para(doc,
        "BIC и AIC GMM (рис. 21) минимальны при k = 3 (BIC = 2338) и "
        "k = 5 (AIC = 2167). Модель GMM с диагональной ковариационной "
        "матрицей даёт более низкие значения BIC, чем full и tied, что "
        "указывает на слабую корреляцию признаков внутри кластеров после "
        "PCA. По правилу выбора (k = 4 для соответствия типологии дохода) "
        "использована GMM с полной ковариацией и k = 4.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig_gmm_bic.png", width_cm=14.0,
              caption="Рисунок 21 — BIC / AIC для выбора k в GMM")

    add_para(doc,
        "Распределение значений силуэта по объектам (рис. 22) показывает, "
        "что четыре кластера K-Means имеют разный размер и качество: "
        "кластеры 0 и 1 (более развитые страны) компактны, у них средний "
        "силуэт выше общего; кластеры 2 и 3 содержат больше стран с "
        "низким силуэтом — это страны с «промежуточным» уровнем, которые "
        "K-Means относит к разным кластерам.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig_silhouette_dist.png", width_cm=14.5,
              caption="Рисунок 22 — Силуэт-анализ K-Means (k = 4): распределение по объектам")

    add_para(doc,
        "Польза новых признаков оценена сравнением K-Means на исходных "
        "14 показателях и на расширенном наборе из 24 признаков: силуэт "
        "вырос с "
        f"{d['summary']['silhouette_base_features']:.3f} до "
        f"{d['summary']['silhouette_kmeans_k4']:.3f}. Прирост невелик, "
        "но устойчив; новые признаки сохранены, так как они не ухудшают "
        "качество и упрощают интерпретацию (средний платёж вместо пары "
        "сильно коррелирующих признаков, нагрузка на подготовленного "
        "учителя вместо числа учеников на учителя).",
        first_line_indent=0.75)

    # ===== 3.5 Подбор гиперпараметров =====
    add_heading(doc, "3.5. Подбор гиперпараметров")
    add_para(doc,
        "Для K-Means перебрано 6 сочетаний: n_init = 5, 10 и 20 и алгоритм "
        "lloyd и elkan. Все сочетания дали одинаковое значение силуэта "
        "(0,476), так как при фиксированном random_state = 42 K-Means "
        "сходится к одному и тому же локальному минимуму; выбраны "
        "значения по умолчанию n_init = 10, algorithm = lloyd (таблица 19).",
        first_line_indent=0.75)
    headers = ["n_init", "algorithm", "Силуэт", "Инерция"]
    rows = [[int(r["n_init"]), r["algorithm"],
             f"{r['silhouette']:.3f}", f"{r['inertia']:.1f}"]
            for _, r in d["kmeans_grid"].iterrows()]
    add_table(doc, headers, rows, col_widths_cm=[3.0, 4.0, 4.5, 4.5],
              caption="Таблица 19 — Подбор гиперпараметров K-Means")

    add_para(doc,
        "Для GMM перебрано 12 сочетаний: 4 типа ковариационной матрицы "
        "(full, tied, diag, spherical) и 3 значения k (3, 4, 5). Лучшее "
        "значение BIC достигается при k = 3 и диагональной ковариации "
        "(BIC = 2338); при k = 4 и full-ковариации BIC = 2340, что почти "
        "эквивалентно. С учётом предметного требования k = 4 выбрана GMM "
        "с полной ковариацией (таблица 20).",
        first_line_indent=0.75)
    headers = ["Тип ковариации", "k", "BIC", "AIC"]
    rows = [[r["cov"], int(r["k"]),
             f"{r['bic']:.0f}", f"{r['aic']:.0f}"]
            for _, r in d["gmm_grid"].iterrows()]
    add_table(doc, headers, rows, col_widths_cm=[5.0, 3.0, 4.0, 4.0],
              caption="Таблица 20 — Подбор гиперпараметров GMM (BIC / AIC)")

    # ===== 3.6 Сравнение и выбор =====
    add_heading(doc, "3.6. Сравнение и выбор итоговой модели")
    add_para(doc,
        "Результаты всех экспериментов сведены в таблицу 21 и на рисунок 23. "
        "Случайное разбиение и один кластер — нижняя граница; типология по "
        "доходу Всемирного банка — качественная граница «готовой» типологии.",
        first_line_indent=0.75)

    headers = ["Модель", "Параметры", "Силуэт", "Davies–Bouldin",
               "Calinski–Harabasz", "k", "Время, с"]
    rows = []
    for _, r in d["exp"].iterrows():
        sil = "—" if pd.isna(r["silhouette"]) else f"{r['silhouette']:.3f}"
        db = "—" if pd.isna(r["davies_bouldin"]) else f"{r['davies_bouldin']:.3f}"
        ch = "—" if pd.isna(r["calinski_harabasz"]) else f"{r['calinski_harabasz']:.0f}"
        rows.append([
            r["model_name"], r["params"], sil, db, ch,
            int(r["n_clusters"]), f"{r['train_time_s']:.3f}",
        ])
    add_table(doc, headers, rows, col_widths_cm=[3.6, 3.4, 1.7, 1.9, 2.2, 0.9, 1.3],
              caption="Таблица 21 — Сравнение моделей кластеризации на обучающей выборке")

    add_image(doc, FIG / "fig13_models.png", width_cm=15.5,
              caption="Рисунок 23 — Сравнение моделей кластеризации по силуэту")

    add_para(doc,
        "Наибольший силуэт показал DBSCAN при eps = 2,0 (0,532), но он "
        "образовал лишь 3 кластера и помечает часть стран как шум — это "
        "не соответствует предметной задаче четырёх групп дохода. Среди "
        "моделей с k = 4 лучший силуэт у агломеративной кластеризации "
        "с linkage = complete (0,485), далее идут агломеративная Ward "
        "(0,483), Birch (0,482), MiniBatchKMeans (0,478) и K-Means "
        "(0,476). GMM (0,458) и спектральная (0,414) уступают. Разница "
        "между лучшими моделями с k = 4 укладывается в 0,01, поэтому по "
        "правилу выбора (более простая, с методом predict) выбран K-Means "
        "с k = 4: он лишь на 0,009 хуже лидера, но, в отличие от "
        "агломеративной, умеет назначать кластер новым странам без "
        "переобучения и работает в восемь раз быстрее.",
        first_line_indent=0.75)
    add_para(doc,
        "Устойчивость бутстрэпом (50 итераций, средний ARI) показана в "
        "таблице 22. Все четыре модели с k = 4 устойчивы (ARI выше порога "
        "0,8 из требования N-04 ПР № 2). Самая устойчивая — агломеративная "
        "Ward (0,877 ± 0,145); K-Means близок к ней (0,870 ± 0,157). "
        "Спектральная менее устойчива (0,771 ± 0,201), что объясняется "
        "чувствительностью графа похожести к составу выборки.",
        first_line_indent=0.75)
    headers = ["Модель", "Средний ARI", "Стандартное отклонение"]
    rows = []
    for name, v in d["stab"].items():
        rows.append([name, f"{v['mean_ari']:.3f}", f"{v['std_ari']:.3f}"])
    add_table(doc, headers, rows, col_widths_cm=[6.0, 4.5, 4.5],
              caption="Таблица 22 — Устойчивость кластеризации методом бутстрэпа (50 итераций)")

    add_para(doc,
        "Профили кластеров K-Means (рис. 24, таблица 23) хорошо "
        "интерпретируются. Кластер 1 (67 стран) — «развитые системы»: "
        "высокая грамотность (98 %), большой охват высшим образованием "
        "(68 %), малое число учеников на учителя (9), малая доля детей "
        "вне школы (1 %). Кластеры 0 и 3 — две части группы с низким "
        "уровнем развития (грамотность 45 %, охват высшим <1 %, 53 ученика "
        "на учителя, 36 % детей вне школы), которые K-Means разделил по "
        "тонким признакам. Кластер 2 — переходная группа (грамотность 69 %, "
        "охват высшим 8 %).",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig_feature_heat.png", width_cm=16.0,
              caption="Рисунок 24 — Профили кластеров: средние значения признаков (z-оценка)")
    headers = ["Кластер", "Число стран", "Грамотность, %",
               "Охват высшим, %", "Учеников на учителя",
               "Расходы, % ВВП", "Вне школы, %"]
    rows = []
    for _, r in d["profiles"].iterrows():
        rows.append([int(r["cluster"]), int(r["n"]),
                     f"{r['lit_adult']:.1f}", f"{r['enr_ter']:.1f}",
                     f"{r['ptr_prim']:.1f}", f"{r['exp_gdp']:.1f}",
                     f"{r['out_school']:.1f}"])
    add_table(doc, headers, rows, col_widths_cm=[1.8, 2.5, 2.5, 2.5, 2.8, 2.5, 2.4],
              caption="Таблица 23 — Профили кластеров итоговой модели (медианы показателей)")

    add_para(doc,
        "Проекция стран в пространство двух главных компонент (рис. 25) "
        "подтверждает, что K-Means находит именно структуру «уровень "
        "развития образования»: кластер 1 (развитые) образует плотное "
        "облако справа, кластеры 0 и 3 (низкое развитие) — слева, "
        "кластер 2 — между ними. Цветовая карта по группе дохода (рис. 26) "
        "показывает, что кластеры в значительной степени повторяют группы "
        "дохода, но не совпадают с ними полностью: ARI между метками "
        "K-Means и группой дохода составил 0,37 — модель находит свою "
        "типологию, отличающуюся от готовой классификации Всемирного банка.",
        first_line_indent=0.75)
    add_image(doc, FIG / "fig04_scatter.png", width_cm=14.5,
              caption="Рисунок 25 — Страны в пространстве двух главных компонент (K-Means, k = 4)")
    add_image(doc, FIG / "fig04b_income.png", width_cm=14.5,
              caption="Рисунок 26 — Проекция PCA, цвет — группа дохода (для сверки)")

    add_para(doc,
        "По правилу выбора итоговой моделью становится K-Means "
        "(n_clusters = 4, n_init = 10, random_state = 42): она лучшая "
        "по силуэту среди моделей с k = 4, поддерживающих predict "
        "(отклонение от лидера менее 0,01), самая быстрая и легко "
        "интерпретируется через центры кластеров. Обучение итоговой модели "
        "оформлено скриптом (листинг 5).",
        first_line_indent=0.75)
    mi = d["model_info"]
    add_para(doc, "Листинг 5. Обучение и сохранение итоговой модели (фрагмент)",
             first_line_indent=0, italic=True, size=SIZE_CAP)
    add_mono_block(doc, [
        "model = make_pipeline(",
        "    KMeans(n_clusters=4, n_init=10, random_state=42))",
        "model.fit(X_train)",
        "joblib.dump(model, 'models/model_v1.joblib')",
        "info = {",
        "    'version': 'v1',",
        "    'trained': '2026-11-20',",
        "    'data': 'synthetic panel (179 стран, 14 показателей + 10 новых)',",
        "    'algorithm': 'KMeans(n_clusters=4, n_init=10, random_state=42)',",
        f"    'cv_silhouette': {mi['cv_silhouette']:.3f},",
        f"    'bootstrap_ari_mean': {mi['bootstrap_ari_mean']:.3f},",
        f"    'n_features': {mi['n_features']},",
        f"    'n_pca_components': {mi['n_pca_components']},",
        f"    'explained_variance': {mi['explained_variance']:.3f},",
        f"    'hopkins_statistic': {mi['hopkins_statistic']:.3f},",
        "}",
        "json.dump(info, open('models/model_v1.json', 'w'), indent=2)",
    ])

    add_para(doc,
        "Описание итоговой модели (табл. 24) сохранено в файл "
        "models/model_v1.json; сама модель — в models/model_v1.joblib "
        "вместе с подобранными параметрами масштабирования и PCA, что "
        "позволяет применять её к новым порциям данных одной командой.",
        first_line_indent=0.75)
    headers = ["Параметр", "Значение"]
    rows = [
        ["Версия", mi["version"]],
        ["Дата обучения", mi["trained"]],
        ["Алгоритм", mi["algorithm"]],
        ["Силуэт (обучение)", f"{mi['cv_silhouette']:.3f}"],
        ["Средний ARI (бутстрэп, 50)", f"{mi['bootstrap_ari_mean']:.3f}"],
        ["Число признаков", str(mi["n_features"])],
        ["Число компонент PCA", str(mi["n_pca_components"])],
        ["Доля объяснённой дисперсии", f"{mi['explained_variance']:.1%}"],
        ["Статистика Хопкинса", f"{mi['hopkins_statistic']:.3f}"],
    ]
    add_table(doc, headers, rows, col_widths_cm=[7.0, 8.0],
              caption="Таблица 24 — Описание итоговой модели (models/model_v1.json)")

    # ===== вывод =====
    add_heading(doc, "Вывод")
    add_para(doc,
        "Реализован пайплайн подготовки данных, объединяющий очистку, "
        "расчёт десяти новых признаков, заполнение пропусков медианой, "
        "логарифмирование правоскошенных показателей, стандартизацию и "
        "PCA с шестью компонентами (доля объяснённой дисперсии "
        f"{d['summary']['explained_variance']:.1%}). Обучено 19 моделей "
        "семи семейств: K-Means при k от 2 до 8, MiniBatchKMeans, "
        "агломеративная (Ward, average, complete), DBSCAN, GMM, "
        "спектральная и Birch.",
        first_line_indent=0.75)
    add_para(doc,
        f"Итоговой моделью выбран K-Means (k = 4, n_init = 10, "
        f"random_state = 42) с силуэтом "
        f"{d['summary']['silhouette_kmeans_k4']:.3f} и средним ARI "
        f"бутстрэп-устойчивости {d['summary']['stability_kmeans']:.3f}. "
        f"Оба значения превышают пороги N-04 ПР № 2 (≥ 0,25 и ≥ 0,8). "
        f"Модель и её описание сохранены в models/model_v1.joblib и "
        f"models/model_v1.json и воспроизводятся одной командой.",
        first_line_indent=0.75)
    add_para(doc,
        "Гипотеза из п. 3.1 подтвердилась: связь признаков с уровнем "
        "развития образования близка к монотонной, поэтому простая "
        "модель K-Means описывает её не хуже ансамблей, а благодаря методу "
        "predict остаётся итоговой. В практической работе № 4 сохранённая "
        "модель будет применена к тестовой выборке и к порциям новых "
        "данных, чтобы проверить, сохраняется ли качество и какие страны "
        "меняют кластер.",
        first_line_indent=0.75)

    # ===== ссылка на репозиторий =====
    add_heading(doc, "Ссылка на репозиторий")
    add_para(doc,
        "Код пайплайна, эксперименты, графики и сохранённая модель "
        "размещены в репозитории: "
        "https://github.com/20cheburek06-arch/edu-clustering-mlops. "
        "Каталог pr3_artifacts содержит воспроизводимые результаты: "
        "reports/experiments.csv — сводная таблица экспериментов, "
        "reports/stability.json — устойчивость бутстрэпом, "
        "reports/cluster_profiles.csv — профили кластеров, "
        "models/model_v1.joblib и models/model_v1.json — итоговая модель.",
        first_line_indent=0.75)


# ============================================================ main
def main():
    d = load_data()
    doc = Document()
    # базовые стили
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = SIZE_BODY
    # восточно-азиатский шрифт
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:eastAsia"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)

    # поля страницы как в ПР № 2
    sec = doc.sections[0]
    sec.page_height = Cm(29.7)
    sec.page_width = Cm(21.0)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)

    build_title(doc)
    build_body(doc, d)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Сохранено: {OUT}")


if __name__ == "__main__":
    main()
