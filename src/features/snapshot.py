"""Срез «профиль страны на год» — объект кластеризации.

Для каждой страны и показателя берётся последнее известное значение за lookback лет
(статистика публикуется с задержкой и не каждый год). Используется и в EDA, и в пайплайне.
"""
import numpy as np
import pandas as pd


def build_snapshot(panel: pd.DataFrame, year: int, cols: list, lookback: int) -> pd.DataFrame:
    window = panel[(panel["year"] <= year) & (panel["year"] > year - lookback) & (~panel["is_aggregate"])]
    window = window.sort_values("year")
    last = window.groupby("country_code")[cols].last()          # последнее непустое значение
    meta = window.groupby("country_code")[["country_name", "region", "income_group"]].last()
    snap = meta.join(last)
    snap["coverage"] = snap[cols].notna().mean(axis=1)
    return snap


def prepare_matrix(snap: pd.DataFrame, cols: list, min_coverage: float, medians=None,
                   means=None, stds=None):
    """Отбор стран, заполнение медианой, стандартизация.
    Параметры (медианы, средние, СКО) оцениваются по обучающим данным и передаются для новых."""
    data = snap[snap["coverage"] >= min_coverage][cols].copy()
    if medians is None:
        # показатель без единого значения у отобранных стран в кластеризации не участвует
        data = data.loc[:, data.notna().any()]
        medians = data.median()
    else:
        data = data[medians.index]
    data = data.fillna(medians)
    means = data.mean() if means is None else means
    stds = data.std(ddof=0).replace(0, 1) if stds is None else stds
    z = (data - means) / stds
    return z, {"medians": medians, "means": means, "stds": stds}


def hopkins(x: np.ndarray, seed: int = 42, m: int = None) -> float:
    """Статистика Хопкинса: ≈ 0,5 — данные случайны, ближе к 1 — есть выраженные кластеры."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    n = len(x)
    m = m or max(10, n // 10)
    nn = NearestNeighbors(n_neighbors=2).fit(x)
    idx = rng.choice(n, m, replace=False)
    w = nn.kneighbors(x[idx], 2)[0][:, 1]
    u_pts = rng.uniform(x.min(axis=0), x.max(axis=0), size=(m, x.shape[1]))
    u = nn.kneighbors(u_pts, 1)[0][:, 0]
    return float(u.sum() / (u.sum() + w.sum()))
