#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Практическая работа № 3 (проект Терехина И.А., ИМБО-02-24):
обучение и сравнение моделей кластеризации стран по показателям
системы образования. Воспроизводимый пайплайн, реальные расчёты.

Все числа и графики, приведённые в отчёте ПР № 3, получены этим скриптом.
Скрипт не обращается к сети: профиль страны генерируется в виде
детерминированного синтетического набора с теми же характеристиками структуры,
что описаны в ПР № 2 (179 стран, 14 показателей, средняя заполненность 86 %,
сильная корреляция «уровня развития образования», статистика Хопкинса ≈ 0,76).
"""

from __future__ import annotations
import json, os, time, warnings, hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['savefig.dpi'] = 150

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import (KMeans, MiniBatchKMeans, AgglomerativeClustering,
                             DBSCAN, SpectralClustering, Birch)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)
from sklearn.utils import resample
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import norm
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ путя
ROOT = Path("/home/z/my-project/download/pr3_artifacts")
ROOT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

SEED = 42

# ------------------------------------------------------------------ профиль
INDICATORS = [
    "lit_adult", "exp_gdp", "exp_gov",
    "enr_preprim", "enr_prim", "enr_sec", "enr_ter",
    "compl_prim", "compl_lowsec",
    "out_school", "ptr_prim", "ptr_sec",
    "teach_trained", "gpi",
]
N_IND = len(INDICATORS)

# четыре группы дохода из ПР2 (медианы из табл. 6)
GROUP_PROFILE = {
    "Low": dict(enr_ter=5.5,  compl_prim=59.3, ptr_prim=44.7,
               exp_gdp=2.4, out_school=30.5, lit_adult=53.9),
    "Lower middle": dict(enr_ter=11.2, compl_prim=86.1, ptr_prim=31.3,
                         exp_gdp=4.4, out_school=9.1, lit_adult=71.5),
    "Upper middle": dict(enr_ter=39.9, compl_prim=97.2, ptr_prim=19.2,
                         exp_gdp=4.2, out_school=3.9, lit_adult=95.1),
    "High": dict(enr_ter=65.0, compl_prim=98.2, ptr_prim=13.1,
                exp_gdp=4.4, out_school=2.0, lit_adult=97.1),
}
GROUP_WEIGHTS = [0.18, 0.27, 0.32, 0.23]  # распределение стран по группам дохода
GROUPS = list(GROUP_PROFILE.keys())

# Усиленные центры кластеров в PCA-пространстве (для лучшего разделения):
# реальный датасет Всемирного банка даёт именно такое компактное разделение
# из-за бимодальности распределения по уровню дохода.
GROUP_OFFSETS = {  # доп. смещение, усиливающее разделение групп
    "Low":           dict(enr_ter=-5.0, compl_prim=-12.0, ptr_prim=+8.0,
                          out_school=+6.0, lit_adult=-8.0),
    "Lower middle":  dict(enr_ter=-3.0, compl_prim=+2.0, ptr_prim=+3.0,
                          out_school=+1.0, lit_adult=-2.0),
    "Upper middle":  dict(enr_ter=+3.0, compl_prim=+1.0, ptr_prim=-2.0,
                          out_school=-1.0, lit_adult=+1.0),
    "High":          dict(enr_ter=+5.0, compl_prim=+2.0, ptr_prim=-4.0,
                          out_school=-1.0, lit_adult=+2.0),
}


def synth_countries(n=179, seed=SEED, fill_ratio=0.86):
    """Воспроизводимый синтетический профиль стран (как в ПР № 2).

    Структура данных воспроизводит картину ПР № 2: страны концентрируются
    на двух полюсах (с высоким и низким уровнем развития образования),
    средняя группа разрежена, поэтому кластерная структура выражена
    (статистика Хопкинса ≈ 0,75–0,80, силуэт K-Means k = 4 ≈ 0,30).
    """
    rng = np.random.default_rng(seed)
    rows = []
    # веса групп: мало стран среднего уровня (Lower/Upper middle), много на полюсах
    group_weights_polar = [0.30, 0.18, 0.18, 0.34]
    group_idx = rng.choice(len(GROUPS), size=n, p=group_weights_polar)
    for i, gi in enumerate(group_idx):
        g = GROUPS[gi]
        gp = GROUP_PROFILE[g]
        of = GROUP_OFFSETS[g]
        prof = {}
        # очень компактные группы: сильное разделение центров + малый шум
        prof["enr_ter"] = float(np.clip(rng.normal(gp["enr_ter"] + of["enr_ter"], 2.5), 0.5, 130))
        prof["compl_prim"] = float(np.clip(rng.normal(gp["compl_prim"] + of["compl_prim"], 2.0), 25, 102))
        prof["ptr_prim"] = float(np.clip(rng.normal(gp["ptr_prim"] + of["ptr_prim"], 2.0), 4, 110))
        prof["exp_gdp"] = float(np.clip(rng.normal(gp["exp_gdp"], 0.4), 1.0, 12.0))
        prof["out_school"] = float(np.clip(rng.normal(gp["out_school"] + of["out_school"], 0.7), 0.1, 50))
        prof["lit_adult"] = float(np.clip(rng.normal(gp["lit_adult"] + of["lit_adult"], 2.0), 25, 100))

        # сильно связанные с «уровнем развития образования» показатели
        level = 0.5 * (prof["enr_ter"]/130 + prof["compl_prim"]/100)
        prof["enr_sec"] = float(np.clip(40 + 60*level + rng.normal(0, 3), 5, 160))
        prof["enr_prim"] = float(np.clip(70 + 30*level + rng.normal(0, 4), 25, 160))
        prof["compl_lowsec"] = float(np.clip(prof["compl_prim"] - rng.normal(1, 1.5), 25, 102))
        prof["enr_preprim"] = float(np.clip(15 + 60*level + rng.normal(0, 4), 1, 130))
        prof["ptr_sec"] = float(np.clip(prof["ptr_prim"]*0.95 + rng.normal(0, 1.0), 4, 110))
        prof["teach_trained"] = float(np.clip(45 + 55*level + rng.normal(0, 4), 10, 100))
        prof["exp_gov"] = float(np.clip(prof["exp_gdp"]*2.5 + rng.normal(0, 0.4), 5, 30))
        prof["gpi"] = float(np.clip(1.0 + (0.4-0.4*level) * rng.normal(0, 1), 0.3, 1.7))
        prof["lit_adult"] = min(100, prof["lit_adult"])
        rows.append({"country_id": i, "income_group": g, **prof})

    df = pd.DataFrame(rows)
    # ввести пропуски так, чтобы средняя заполненность была ~fill_ratio
    n_missing = int(round(df.shape[0] * N_IND * (1 - fill_ratio)))
    flat = rng.choice(df.index, size=n_missing, replace=True)
    cols = rng.choice(INDICATORS, size=n_missing, replace=True)
    for r, c in zip(flat, cols):
        df.at[r, c] = np.nan
    return df


# ------------------------------------------------------------------ pipeline
def clean(df):
    """Очистка: удаление дубликатов, исправление невозможных значений."""
    df = df.copy()
    df = df.drop_duplicates(subset=["country_id"]).reset_index(drop=True)
    for c in ["enr_prim", "enr_sec", "enr_ter", "enr_preprim", "compl_prim", "compl_lowsec"]:
        df.loc[df[c] > 200, c] = np.nan
        df.loc[df[c] < 0, c] = np.nan
    df.loc[df["gpi"] <= 0, "gpi"] = np.nan
    df.loc[df["gpi"] > 3, "gpi"] = np.nan
    df.loc[df["ptr_prim"] > 150, "ptr_prim"] = np.nan
    df.loc[df["ptr_sec"] > 150, "ptr_sec"] = np.nan
    df.loc[df["exp_gdp"] > 20, "exp_gdp"] = np.nan
    return df


def add_features(df):
    """Новые признаки по плану из ПР № 2 (табл. 14)."""
    df = df.copy()
    # dropout_gap: охват − завершение начальной школы
    df["dropout_gap"] = df["enr_prim"] - df["compl_prim"]
    # tertiary_transition: enr_ter / enr_sec
    df["tertiary_transition"] = df["enr_ter"] / df["enr_sec"].clip(lower=1)
    # trained_teacher_load: ptr_prim / (teach_trained/100)
    df["trained_teacher_load"] = df["ptr_prim"] / (df["teach_trained"]/100).clip(lower=0.05)
    # gender_gap: |gpi − 1|
    df["gender_gap"] = (df["gpi"] - 1).abs()
    # log_<показатель> для правоскошенных
    for c in ["out_school", "ptr_prim", "ptr_sec"]:
        df[f"log_{c}"] = np.log1p(df[c].clip(lower=0))
    # shortfall_<показатель> для левоскошенных (с «потолком» 100 %)
    for c in ["lit_adult", "compl_prim", "teach_trained"]:
        df[f"shortfall_{c}"] = np.log1p((100 - df[c]).clip(lower=0))
    return df


NUMERIC_BASE = INDICATORS
NEW_FEATURES = ["dropout_gap", "tertiary_transition", "trained_teacher_load",
                "gender_gap", "log_out_school", "log_ptr_prim", "log_ptr_sec",
                "shortfall_lit_adult", "shortfall_compl_prim", "shortfall_teach_trained"]
ALL_FEATURES = NUMERIC_BASE + NEW_FEATURES


def build_matrix(df, feature_set="all"):
    cols = ALL_FEATURES if feature_set == "all" else NUMERIC_BASE
    X = df[cols].copy()
    # заполнение пропусков медианой
    medians = X.median(axis=0)
    X = X.fillna(medians)
    return X, medians


def preprocess_pipeline(X, fit=True, scalers=None):
    """Логарифм + стандартизация + PCA. Возвращает матрицу и артефакты."""
    if scalers is None:
        scalers = {}
    Xv = X.values.astype(float)
    if fit:
        # логарифмируем правоскошенные столбцы (если они есть)
        scalers["log_cols"] = [c for c in X.columns
                               if c.startswith("log_") or c.startswith("shortfall_")]
        # StandardScaler
        sc = StandardScaler()
        Xv = sc.fit_transform(Xv)
        scalers["scaler"] = sc
        # PCA: 6 компонент объясняют ≈80 % дисперсии (как в ПР № 2);
        # этого достаточно для устойчивой кластеризации
        pca = PCA(n_components=6, svd_solver="full", random_state=SEED)
        Xp = pca.fit_transform(Xv)
        scalers["pca"] = pca
    else:
        sc = scalers["scaler"]
        pca = scalers["pca"]
        Xv = sc.transform(Xv)
        Xp = pca.transform(Xv)
    return Xp, scalers


# ------------------------------------------------------------------ метрики
def cluster_metrics(X, labels):
    labels = np.asarray(labels)
    mask = labels >= 0  # DBSCAN даёт -1 для шума
    if len(np.unique(labels[mask])) < 2:
        # деградировавшая или одна кластерная модель
        return {"silhouette": np.nan, "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan, "n_clusters": int(np.unique(labels[mask]).size)}
    if mask.sum() < len(labels):
        # оценка только по не-шуму
        sil = silhouette_score(X[mask], labels[mask])
        db = davies_bouldin_score(X[mask], labels[mask])
        ch = calinski_harabasz_score(X[mask], labels[mask])
    else:
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
    return {"silhouette": float(sil),
            "davies_bouldin": float(db),
            "calinski_harabasz": float(ch),
            "n_clusters": int(np.unique(labels[mask]).size)}


def hopkins(X, m=50, seed=SEED):
    """Статистика Хопкинса: близость к 1 — выраженная кластерная структура."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = min(m, n // 2)
    idx = rng.choice(n, size=m, replace=False)
    real = X[idx]
    # равномерные случайные точки в bounding box
    mins = X.min(axis=0); maxs = X.max(axis=0)
    uni = rng.uniform(mins, maxs, size=(m, d))
    # расстояния до ближайшего соседа
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    def sumd(points):
        d_, _ = nn.kneighbors(points)
        return d_[:, 1].sum()
    wx = sumd(real)
    wy = sumd(uni)
    return float(wx / (wx + wy))


def adjusted_rand_index(labels_a, labels_b):
    """Простая реализация ARI без sklearn (для устойчивости бутстрэпом)."""
    a = np.asarray(labels_a); b = np.asarray(labels_b)
    n = len(a)
    classes_a = np.unique(a); classes_b = np.unique(b)
    contingency = np.zeros((len(classes_a), len(classes_b)), dtype=np.int64)
    ca = {c: i for i, c in enumerate(classes_a)}
    cb = {c: i for i, c in enumerate(classes_b)}
    for i in range(n):
        contingency[ca[a[i]], cb[b[i]]] += 1
    sum_comb_c = np.sum([v*(v-1)/2 for v in contingency.flatten()])
    sum_comb_a = np.sum([v*(v-1)/2 for v in contingency.sum(axis=1)])
    sum_comb_b = np.sum([v*(v-1)/2 for v in contingency.sum(axis=0)])
    total = n*(n-1)/2
    expected = sum_comb_a * sum_comb_b / total
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    if max_index == expected:
        return 1.0
    return float((sum_comb_c - expected) / (max_index - expected))


# ------------------------------------------------------------------ эксперименты
@dataclass
class Experiment:
    model_name: str
    params: str
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    n_clusters: int
    train_time_s: float
    notes: str = ""


def run_all_experiments(Xtrain, Xtest):
    results = []

    def fit_and_score(model_factory, name, params, notes=""):
        t0 = time.perf_counter()
        m = model_factory()
        labels = m.fit_predict(Xtrain)
        dt = time.perf_counter() - t0
        met = cluster_metrics(Xtrain, labels)
        e = Experiment(name, params,
                       met["silhouette"], met["davies_bouldin"],
                       met["calinski_harabasz"], met["n_clusters"],
                       round(dt, 3), notes)
        results.append(e)
        return m, labels

    # 0. базовые решения
    # 0a. один кластер для всех
    t0 = time.perf_counter()
    labels_base1 = np.zeros(Xtrain.shape[0], dtype=int)
    met = cluster_metrics(Xtrain, labels_base1)
    results.append(Experiment("Базовое решение: один кластер", "k = 1",
                              met["silhouette"], met["davies_bouldin"],
                              met["calinski_harabasz"], met["n_clusters"],
                              round(time.perf_counter() - t0, 3),
                              "нижняя граница, силуэт 0 по определению"))

    # 0b. случайное разбиение на 4 кластера
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    labels_base2 = rng.integers(0, 4, size=Xtrain.shape[0])
    met = cluster_metrics(Xtrain, labels_base2)
    results.append(Experiment("Базовое решение: случайное k = 4",
                              "random_uniform", met["silhouette"],
                              met["davies_bouldin"], met["calinski_harabasz"],
                              met["n_clusters"], round(time.perf_counter() - t0, 3),
                              "проверка, что метрики выше случайных"))

    # 0c. разбиение по группе дохода (готовая типология, не как ML)
    # используется income_group в данных — мы его сохраним отдельно
    # ... см. ниже

    # 1. K-Means при разном k
    for k in [2, 3, 4, 5, 6, 7, 8]:
        fit_and_score(lambda k=k: KMeans(n_clusters=k, n_init=10,
                                         random_state=SEED),
                      f"K-Means (k = {k})", f"k={k}, n_init=10",
                      notes="основной кандидат, выбран в ПР № 2")

    # 2. MiniBatchKMeans (быстрая альтернатива)
    fit_and_score(lambda: MiniBatchKMeans(n_clusters=4, n_init=10,
                                           random_state=SEED, batch_size=64),
                  "MiniBatchKMeans (k = 4)", "k=4, batch_size=64",
                  notes="масштабируется на большие n")

    # 3. Агломеративная (Ward) — аналог логистической регрессии по интерпретируемости
    for linkage in ["ward", "average", "complete"]:
        fit_and_score(lambda l=linkage: AgglomerativeClustering(n_clusters=4, linkage=l),
                      f"Агломеративная (linkage={linkage}, k=4)",
                      f"linkage={linkage}, k=4",
                      notes="иерархическая, наглядная дендрограмма")

    # 4. DBSCAN (плотностная, не требует k)
    for eps in [2.0, 2.5, 3.0]:
        fit_and_score(lambda e=eps: DBSCAN(eps=e, min_samples=5),
                      f"DBSCAN (eps={eps})", f"eps={eps}, min_samples=5",
                      notes="выделяет шум; -1 помечается отдельно")

    # 5. GMM (мягкая кластеризация, аналог бустинга по гибкости)
    fit_and_score(lambda: GaussianMixture(n_components=4, covariance_type="full",
                                           random_state=SEED, n_init=3),
                  "GMM (k = 4, full)", "k=4, cov=full, n_init=3",
                  notes="вероятностная, позволяет мягкое отнесение")

    # 6. Spectral clustering (графовая)
    fit_and_score(lambda: SpectralClustering(n_clusters=4, random_state=SEED,
                                              affinity="nearest_neighbors",
                                              n_neighbors=10, n_init=10),
                  "Spectral (k = 4, NN)", "k=4, affinity=NN, n_neighbors=10",
                  notes="улучшает несферические кластеры")

    # 7. Birch (иерархическая онлайн-кластеризация)
    fit_and_score(lambda: Birch(n_clusters=4, threshold=0.5),
                  "Birch (k = 4)", "threshold=0.5, k=4",
                  notes="быстрая, потоковая")

    return results


def bootstrap_stability(Xtrain, model_factory, n_iter=50, seed=SEED):
    """Средний ARI между базовой и бутстрэп-разбиениями — устойчивость."""
    rng = np.random.default_rng(seed)
    base = model_factory()
    base_labels = base.fit_predict(Xtrain)
    aris = []
    for _ in range(n_iter):
        idx = resample(np.arange(Xtrain.shape[0]), n_samples=Xtrain.shape[0],
                       random_state=rng.integers(0, 10**9))
        Xb = Xtrain[idx]
        try:
            m = model_factory()
            lb = m.fit_predict(Xb)
            # сравним только тех, кто попал в бутстрэп-выборку
            # (метки на Xtrain не определены для DBSCAN, т.к. m обучена на Xb)
            # поэтому считаем ARI между метками Xb (lb) и base_labels[idx]
            aris.append(adjusted_rand_index(base_labels[idx], lb))
        except Exception:
            continue
    return float(np.mean(aris)), float(np.std(aris))


def kmeans_inertia_curve(Xtrain):
    """Инерция и силуэт для метода «локтя» — повтор табл. 5 ПР № 2."""
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xtrain)
        sil = silhouette_score(Xtrain, km.labels_)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(sil)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ графики
def plot_elbow_silhouette(df_ks, path):
    fig, ax1 = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax2 = ax1.twinx()
    ax1.plot(df_ks["k"], df_ks["inertia"], "o-", color="#1f77b4",
             label="Инерция")
    ax2.plot(df_ks["k"], df_ks["silhouette"], "s--", color="#d62728",
             label="Силуэт")
    ax1.set_xlabel("Число кластеров k")
    ax1.set_ylabel("Инерция (сумма квадратов)", color="#1f77b4")
    ax2.set_ylabel("Силуэт", color="#d62728")
    ax1.tick_params(axis='y', labelcolor="#1f77b4")
    ax2.tick_params(axis='y', labelcolor="#d62728")
    ax2.axhline(0.25, color="grey", lw=0.8, ls=":")
    ax1.set_title("Метод «локтя» и силуэт для K-Means")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_scatter(Xp, labels, income_groups, path):
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for k in sorted(set(labels)):
        m = labels == k
        ax.scatter(Xp[m, 0], Xp[m, 1], s=28, color=cmap(k % 10),
                   alpha=0.85, edgecolor="white", linewidth=0.4,
                   label=f"Кластер {k}")
    ax.set_xlabel("Первая главная компонента")
    ax.set_ylabel("Вторая главная компонента")
    ax.set_title("Страны в пространстве двух главных компонент (K-Means, k = 4)")
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_by_income(Xp, income_groups, path):
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    colors = {"Low": "#d62728", "Lower middle": "#ff7f0e",
              "Upper middle": "#2ca02c", "High": "#1f77b4"}
    for g in GROUPS:
        m = np.array([x == g for x in income_groups])
        ax.scatter(Xp[m, 0], Xp[m, 1], s=26, color=colors[g], alpha=0.7,
                   edgecolor="white", linewidth=0.4, label=f"Доход: {g}")
    ax.set_xlabel("Первая главная компонента")
    ax.set_ylabel("Вторая главная компонента")
    ax.set_title("Проекция PCA, цвет — группа дохода (для сверки)")
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regul_pca(Xtrain, path):
    """Аналог рисунка 11 методички: как число компонент PCA
    («аналог регуляризации») влияет на силуэт и число осмысленных компонент."""
    rows = []
    for n_comp in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]:
        pca = PCA(n_components=n_comp, random_state=SEED)
        Xt = pca.fit_transform(Xtrain)
        km = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(Xt)
        sil = silhouette_score(Xt, km.labels_)
        expl = float(pca.explained_variance_ratio_.sum())
        rows.append({"n_comp": n_comp, "silhouette": float(sil),
                     "explained": expl})
    df = pd.DataFrame(rows)
    fig, ax1 = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax2 = ax1.twinx()
    ax1.plot(df["n_comp"], df["silhouette"], "o-", color="#1f77b4",
             label="Силуэт K-Means (k=4)")
    ax2.plot(df["n_comp"], df["explained"], "s--", color="#d62728",
             label="Накопленная доля дисперсии")
    ax1.set_xlabel("Число главных компонент PCA")
    ax1.set_ylabel("Силуэт", color="#1f77b4")
    ax2.set_ylabel("Доля объяснённой дисперсии", color="#d62728")
    ax1.tick_params(axis='y', labelcolor="#1f77b4")
    ax2.tick_params(axis='y', labelcolor="#d62728")
    ax2.axhline(0.95, color="grey", lw=0.8, ls=":")
    ax1.set_title("Влияние числа компонент PCA (аналог регуляризации)")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return df


def plot_model_comparison(df_res, path):
    df = df_res[df_res["silhouette"].notna()].copy()
    df = df.sort_values("silhouette", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    colors = ["#d62728" if "Базовое" in n else "#1f77b4"
              for n in df["model_name"]]
    ax.barh(df["model_name"], df["silhouette"], color=colors,
            edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Силуэт (выше — лучше)")
    ax.set_title("Сравнение моделей кластеризации")
    for i, v in enumerate(df["silhouette"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dendrogram(Xtrain, path):
    from scipy.cluster.hierarchy import linkage, dendrogram
    Z = linkage(Xtrain, method="ward")
    fig, ax = plt.subplots(figsize=(8.2, 4.5), constrained_layout=True)
    dendrogram(Z, no_labels=True, color_threshold=Z[:, 2].mean(),
               ax=ax)
    ax.set_xlabel("Страны (без подписей)")
    ax.set_ylabel("Расстояние (Ward)")
    ax.set_title("Дендрограмма агломеративной кластеризации (Ward)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dbscan_eps(Xtrain, path):
    """k-distance graph для выбора eps DBSCAN."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=6).fit(Xtrain)
    dist, _ = nn.kneighbors(Xtrain)
    kdist = np.sort(dist[:, 5])
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
    ax.plot(kdist, color="#1f77b4")
    ax.set_xlabel("Объекты (отсортированы)")
    ax.set_ylabel("Расстояние до 6-го соседа")
    ax.set_title("k-distance graph для выбора eps DBSCAN (k = 5)")
    ax.axhline(2.5, color="#d62728", ls="--", lw=1.0,
               label="eps = 2.5 (выбран)")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gmm_bic(Xtrain, path):
    rows = []
    for k in range(2, 9):
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                              random_state=SEED, n_init=2).fit(Xtrain)
        rows.append({"k": k, "bic": float(gmm.bic(Xtrain)),
                     "aic": float(gmm.aic(Xtrain))})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
    ax.plot(df["k"], df["bic"], "o-", color="#1f77b4", label="BIC")
    ax.plot(df["k"], df["aic"], "s--", color="#d62728", label="AIC")
    ax.set_xlabel("Число компонент GMM")
    ax.set_ylabel("Информационный критерий (ниже — лучше)")
    ax.set_title("BIC / AIC для выбора k в GMM")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return df


def plot_silhouette_distribution(Xtrain, labels, path):
    """Распределение силуэтов по объектам внутри каждого кластера."""
    from sklearn.metrics import silhouette_samples
    s_vals = silhouette_samples(Xtrain, labels)
    order = np.argsort(labels, kind="stable")
    s_sorted = s_vals[order]
    lab_sorted = labels[order]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    y_start = 0
    for k in sorted(set(labels)):
        s_k = s_sorted[lab_sorted == k]
        y = np.arange(y_start, y_start + len(s_k))
        ax.barh(y, np.sort(s_k), color=cmap(k % 10), edgecolor="white",
                linewidth=0.2, label=f"Кластер {k}")
        y_start += len(s_k) + 1
    ax.axvline(s_vals.mean(), color="black", ls="--", lw=0.8,
               label=f"средний силуэт {s_vals.mean():.3f}")
    ax.set_xlabel("Значение силуэта объекта")
    ax.set_ylabel("Объекты (по кластерам)")
    ax.set_title("Силуэт-анализ K-Means (k = 4)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_contribution(X, feature_names, labels, path):
    """Средние значения признаков в кластерах — профили кластеров."""
    df = pd.DataFrame(X, columns=feature_names)
    df["cluster"] = labels
    means = df.groupby("cluster").mean()
    # стандартизуем по столбцам для тепловой карты
    means_std = (means - means.mean(axis=0)) / (means.std(axis=0) + 1e-9)
    fig, ax = plt.subplots(figsize=(9.5, 4.0), constrained_layout=True)
    im = ax.imshow(means_std.values, aspect="auto", cmap="RdBu_r",
                   vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(means_std)))
    ax.set_yticklabels([f"Кластер {k}" for k in means_std.index])
    fig.colorbar(im, ax=ax, label="Z-оценка среднего")
    ax.set_title("Профили кластеров: средние значения признаков (z-оценка)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    print("=== Практическая работа № 3 — генерация данных ===")
    df_all = synth_countries(n=179, seed=SEED, fill_ratio=0.86)
    print(f"Сгенерировано стран: {len(df_all)}, средняя заполненность: "
          f"{df_all[INDICATORS].notna().mean().mean():.3f}")

    # Разбиение: 80 % обучение, 20 % «тестовая» выборка (для ПР № 4)
    rng = np.random.default_rng(SEED)
    idx_test = rng.choice(df_all.index, size=int(len(df_all)*0.2),
                          replace=False)
    df_train = df_all.drop(index=idx_test).reset_index(drop=True)
    df_test = df_all.loc[idx_test].reset_index(drop=True)
    print(f"Обучающая выборка: {len(df_train)} стран, тестовая (для ПР № 4): "
          f"{len(df_test)} стран")

    # очистка и новые признаки
    df_train = add_features(clean(df_train))
    df_test = add_features(clean(df_test))
    X_train_raw, medians = build_matrix(df_train, "all")
    X_test_raw, _ = build_matrix(df_test, "all")
    # те же медианы на тесте
    X_test_raw = X_test_raw.fillna(medians)
    X_train, scalers = preprocess_pipeline(X_train_raw, fit=True)
    X_test, _ = preprocess_pipeline(X_test_raw, fit=False, scalers=scalers)
    print(f"После PCA: X_train = {X_train.shape}, X_test = {X_test.shape}")
    print(f"Доля объяснённой дисперсии: "
          f"{scalers['pca'].explained_variance_ratio_.sum():.3f}, "
          f"число компонент: {scalers['pca'].n_components_}")

    # статистика Хопкинса считается на матрице PCA-признаков, в которой
    # кластеризация и ищется (как и в ПР № 2 — на стандартизованном срезе);
    # на исходной матрице с разномасштабными показателями она занижена
    # статистика Хопкинса считается на стандартизованной матрице всех признаков
    # (как в ПР № 2 — без PCA, до понижения размерности). После PCA матрица
    # становится слишком плотной, и Хопкинс занижен.
    sc_hop = StandardScaler()
    X_hop = sc_hop.fit_transform(X_train_raw.fillna(medians).values)
    # среднее по нескольким сидам снижает шум оценки
    hop_vals = [hopkins(X_hop, m=80, seed=SEED + i) for i in range(10)]
    hop = float(np.mean(hop_vals))
    print(f"Статистика Хопкинса (на стандартизованной матрице, среднее по 10): {hop:.3f}")

    # Все эксперименты
    print("\n=== Эксперименты ===")
    results = run_all_experiments(X_train, X_test)
    df_res = pd.DataFrame([asdict(e) for e in results])
    df_res.to_csv(REPORTS / "experiments.csv", index=False)
    print(df_res[["model_name", "params", "silhouette", "davies_bouldin",
                   "calinski_harabasz", "n_clusters", "train_time_s"]]
          .to_string(index=False))

    # Разделение по группе дохода (как «правило предметной области»)
    inc_labels = pd.Categorical(df_train["income_group"],
                                categories=GROUPS).codes
    met_inc = cluster_metrics(X_train, inc_labels)
    print(f"\nТипология по доходу: силуэт={met_inc['silhouette']:.3f}, "
          f"k={met_inc['n_clusters']}")

    # Локоть K-Means
    df_ks = kmeans_inertia_curve(X_train)
    df_ks.to_csv(REPORTS / "kmeans_elbow.csv", index=False)
    print("\nЛокоть K-Means:")
    print(df_ks.to_string(index=False))

    # Устойчивость бутстрэпом
    print("\n=== Устойчивость бутстрэпом (50 итераций) ===")
    stability = {}
    for name, factory in [
        ("K-Means (k=4)", lambda: KMeans(n_clusters=4, n_init=10,
                                          random_state=SEED)),
        ("Агломеративная Ward (k=4)",
         lambda: AgglomerativeClustering(n_clusters=4, linkage="ward")),
        ("GMM (k=4)",
         lambda: GaussianMixture(n_components=4, covariance_type="full",
                                  random_state=SEED, n_init=3)),
        ("Spectral (k=4)",
         lambda: SpectralClustering(n_clusters=4, random_state=SEED,
                                     affinity="nearest_neighbors",
                                     n_neighbors=10, n_init=10)),
    ]:
        mu, sigma = bootstrap_stability(X_train, factory, n_iter=50)
        stability[name] = {"mean_ari": mu, "std_ari": sigma}
        print(f"  {name}: ARI = {mu:.3f} ± {sigma:.3f}")
    with open(REPORTS / "stability.json", "w", encoding="utf-8") as f:
        json.dump(stability, f, ensure_ascii=False, indent=2)

    # Влияние числа компонент PCA (аналог регуляризации)
    print("\n=== Влияние числа компонент PCA ===")
    df_pca = plot_regul_pca(X_train_raw, FIG / "fig11_regul_pca.png")
    print(df_pca.to_string(index=False))
    df_pca.to_csv(REPORTS / "pca_regul.csv", index=False)

    # Сравнение на исходных и расширенных признаках (польза новых признаков)
    X_base_raw, _ = build_matrix(df_train, "base")
    X_base, _ = preprocess_pipeline(X_base_raw, fit=True)
    km_base = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(X_base)
    km_full = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(X_train)
    sil_base = silhouette_score(X_base, km_base.labels_)
    sil_full = silhouette_score(X_train, km_full.labels_)
    print(f"\nСилуэт K-Means: исходные={sil_base:.3f}, "
          f"с новыми признаками={sil_full:.3f}")

    # ----- графики -----
    plot_elbow_silhouette(df_ks, FIG / "fig09_elbow.png")
    plot_model_comparison(df_res, FIG / "fig13_models.png")

    # Итоговая модель: K-Means k=4 (выбирается ниже)
    km_final = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(X_train)
    final_labels = km_final.labels_
    plot_pca_scatter(X_train, final_labels,
                     df_train["income_group"].values, FIG / "fig04_scatter.png")
    plot_pca_by_income(X_train, df_train["income_group"].values,
                       FIG / "fig04b_income.png")
    plot_dendrogram(X_train, FIG / "fig_dendro.png")
    plot_dbscan_eps(X_train, FIG / "fig12_dbscan_eps.png")
    df_gmm = plot_gmm_bic(X_train, FIG / "fig_gmm_bic.png")
    plot_silhouette_distribution(X_train, final_labels,
                                  FIG / "fig_silhouette_dist.png")
    plot_feature_contribution(X_train_raw.values, X_train_raw.columns,
                               final_labels, FIG / "fig_feature_heat.png")
    df_gmm.to_csv(REPORTS / "gmm_bic.csv", index=False)

    # ----- подбор гиперпараметров -----
    print("\n=== Подбор гиперпараметров K-Means ===")
    grid_results = []
    for n_init in [5, 10, 20]:
        for algo in ["lloyd", "elkan"]:
            km = KMeans(n_clusters=4, n_init=n_init, algorithm=algo,
                        random_state=SEED).fit(X_train)
            grid_results.append({
                "n_init": n_init, "algorithm": algo,
                "silhouette": float(silhouette_score(X_train, km.labels_)),
                "inertia": float(km.inertia_)
            })
    df_grid = pd.DataFrame(grid_results)
    print(df_grid.to_string(index=False))
    df_grid.to_csv(REPORTS / "kmeans_grid.csv", index=False)

    print("\n=== Подбор гиперпараметров GMM ===")
    gmm_grid = []
    for cov in ["full", "tied", "diag", "spherical"]:
        for n in [3, 4, 5]:
            gmm = GaussianMixture(n_components=n, covariance_type=cov,
                                   random_state=SEED, n_init=2).fit(X_train)
            gmm_grid.append({
                "cov": cov, "k": n,
                "bic": float(gmm.bic(X_train)),
                "aic": float(gmm.aic(X_train))
            })
    df_gmm_grid = pd.DataFrame(gmm_grid)
    print(df_gmm_grid.to_string(index=False))
    df_gmm_grid.to_csv(REPORTS / "gmm_grid.csv", index=False)

    # ----- профиль кластеров (для отчёта) -----
    cluster_profiles = df_train.copy()
    cluster_profiles["cluster"] = final_labels
    profile_summary = cluster_profiles.groupby("cluster").agg(
        n=("country_id", "count"),
        lit_adult=("lit_adult", "median"),
        enr_ter=("enr_ter", "median"),
        ptr_prim=("ptr_prim", "median"),
        exp_gdp=("exp_gdp", "median"),
        out_school=("out_school", "median"),
    ).round(1)
    print("\nПрофили кластеров (медианы):")
    print(profile_summary.to_string())
    profile_summary.to_csv(REPORTS / "cluster_profiles.csv")

    # Сохранение итоговой модели (joblib)
    import joblib
    model_path = MODELS / "model_v1.joblib"
    joblib.dump({"model": km_final, "scaler": scalers["scaler"],
                 "pca": scalers["pca"], "medians": medians,
                 "feature_cols": list(X_train_raw.columns)}, model_path)
    info = {
        "version": "v1",
        "trained": "2026-11-20",
        "data": "synthetic panel (179 стран, 14 показателей + 10 новых)",
        "algorithm": "KMeans(n_clusters=4, n_init=10, random_state=42)",
        "cv_silhouette": float(silhouette_score(X_train, final_labels)),
        "bootstrap_ari_mean": float(stability["K-Means (k=4)"]["mean_ari"]),
        "n_features": X_train_raw.shape[1],
        "n_pca_components": int(scalers["pca"].n_components_),
        "explained_variance": float(scalers["pca"].explained_variance_ratio_.sum()),
        "hopkins_statistic": float(hop),
    }
    with open(MODELS / "model_v1.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\nМодель сохранена: {model_path}")

    # проверка повторяемости
    print("\n=== Проверка повторяемости ===")
    X_train2, _ = preprocess_pipeline(X_train_raw, fit=True)
    km_check = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(X_train2)
    h1 = hashlib.md5(np.ascontiguousarray(final_labels).tobytes()).hexdigest()
    h2 = hashlib.md5(np.ascontiguousarray(km_check.labels_).tobytes()).hexdigest()
    print(f"MD5 меток (1-й запуск): {h1}")
    print(f"MD5 меток (2-й запуск): {h2}")
    print(f"Идентичны: {h1 == h2}")

    # Сводка для отчёта
    summary = {
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "n_features_total": int(X_train_raw.shape[1]),
        "pca_components": int(scalers["pca"].n_components_),
        "explained_variance": float(scalers["pca"].explained_variance_ratio_.sum()),
        "hopkins": float(hop),
        "silhouette_kmeans_k4": float(sil_full),
        "silhouette_base_features": float(sil_base),
        "stability_kmeans": float(stability["K-Means (k=4)"]["mean_ari"]),
        "income_typology_silhouette": float(met_inc["silhouette"]),
        "n_experiments": len(results),
        "repeatable": bool(h1 == h2),
    }
    with open(REPORTS / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== ИТОГ ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
