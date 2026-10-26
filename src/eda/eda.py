"""Шаг 4. Разведочный анализ исходной части (data/processed/base.csv).

Графики — reports/figures/, сводка с числами для отчёта — reports/eda_summary.md.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import load_params
from src.features.indicators import DESCRIPTION, RANGE_TYPE, indicator_columns
from src.features.snapshot import build_snapshot, hopkins, prepare_matrix

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
INCOME_ORDER = ["Low income", "Lower middle income", "Upper middle income", "High income"]
INCOME_RU = {"Low income": "низкий", "Lower middle income": "ниже среднего",
             "Upper middle income": "выше среднего", "High income": "высокий"}
COLORS = ["#c0392b", "#e07b39", "#3a9d5d", "#2a6fb0"]

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def save(fig, name, fig_dir):
    fig.tight_layout()
    fig.savefig(fig_dir / name, bbox_inches="tight")
    plt.close(fig)
    say(f"  ↳ график: reports/figures/{name}")


def main():
    params = load_params()
    paths, seed = params["paths"], params["seed"]
    fig_dir = paths["reports_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cols = indicator_columns(params)
    snap_cfg = params["snapshot"]

    base_all = pd.read_csv(paths["processed_dir"] / "base.csv")
    panel_all = pd.read_csv(paths["interim_dir"] / "panel.csv")
    base = base_all[~base_all["is_aggregate"]]
    last_year = int(base["year"].max())
    # для анализа структуры невозможные значения (вне допустимых диапазонов) заменяем пропусками;
    # их число показано в разделе «Качество данных»
    base_clean = base_all.copy()
    for c in cols:
        lo, hi = params["quality"]["ranges"][RANGE_TYPE[c]]
        base_clean.loc[(base_clean[c] < lo) | (base_clean[c] > hi), c] = np.nan

    # ---------------- 1. Структура ----------------
    say("# Сводка разведочного анализа (исходная часть)\n")
    say("## 1. Структура набора")
    say(f"- Строк (страна × год) в исходной части: {len(base_all)}, годы {base_all['year'].min()}–{last_year}")
    say(f"- Стран: {base['country_code'].nunique()}; строк-агрегатов (регионы, группы стран): "
        f"{int(base_all['is_aggregate'].sum())} ({base_all.loc[base_all['is_aggregate'], 'country_code'].nunique()} кодов)")
    say(f"- Примеры агрегатов: {', '.join(base_all.loc[base_all['is_aggregate'], 'country_name'].dropna().unique()[:8])}")
    say(f"- Показателей: {len(cols)}; ячеек показателей у стран: {base[cols].size}, заполнено: "
        f"{int(base[cols].count().sum())} ({base[cols].notna().mean().mean():.1%})")
    say(f"- Регионов: {base['region'].nunique()}; групп дохода: {base['income_group'].value_counts().to_dict()}")
    say("\n| Признак | Тип | Смысл | Заполнено | Медиана | Мин | Макс |\n|---|---|---|---|---|---|---|")
    for c in cols:
        s = base[c]
        say(f"| {c} | float | {DESCRIPTION[c]} | {s.notna().mean():.1%} | {s.median():.1f} | {s.min():.1f} | {s.max():.1f} |")

    # ---------------- 2. «Целевая переменная»: кластерная структура ----------------
    say("\n## 2. Целевая переменная (её нет — задача без учителя): кластерная структура")
    snap = build_snapshot(base_clean, last_year, cols, snap_cfg["lookback_years"])
    z, _ = prepare_matrix(snap, cols, snap_cfg["min_coverage"])
    say(f"- Срез на {last_year} год (последнее значение за {snap_cfg['lookback_years']} лет): стран {len(snap)}, "
        f"с покрытием показателей ≥ {snap_cfg['min_coverage']:.0%}: {len(z)}")
    say(f"- Медианное покрытие показателей у стран в срезе: {snap['coverage'].median():.0%}")
    x = z.to_numpy()
    h = hopkins(x, seed=seed)
    say(f"- Статистика Хопкинса: {h:.3f} (0,5 — случайные данные, ближе к 1 — выраженная кластерная структура)")
    ks = list(range(2, 9))
    sils, inertias = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        sils.append(silhouette_score(x, km.labels_))
        inertias.append(km.inertia_)
    best_k = ks[int(np.argmax(sils))]
    say("| k | Силуэт | Инерция |\n|---|---|---|")
    for k, s_, i_ in zip(ks, sils, inertias):
        say(f"| {k} | {s_:.3f} | {i_:.0f} |")
    say(f"- Наибольший силуэт при k = {best_k} ({max(sils):.3f})")
    pca = PCA(random_state=seed).fit(x)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n80 = int(np.searchsorted(cum, 0.8) + 1)
    say(f"- PCA: первые 2 компоненты объясняют {cum[1]:.1%} дисперсии, для 80 % нужно {n80} компонент")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ks, sils, "o-", color=COLORS[3])
    ax[0].set_xlabel("Число кластеров k")
    ax[0].set_title("Силуэт K-Means")
    ax2 = ax[0].twinx()
    ax2.plot(ks, inertias, "s--", color=COLORS[1], alpha=0.7)
    ax2.set_ylabel("Инерция", color=COLORS[1])
    ax2.grid(False)
    ax[1].bar(range(1, len(cum) + 1), pca.explained_variance_ratio_, color=COLORS[3], alpha=0.7)
    ax[1].plot(range(1, len(cum) + 1), cum, "o-", color=COLORS[0])
    ax[1].axhline(0.8, ls=":", color="gray")
    ax[1].set_xlabel("Главная компонента")
    ax[1].set_title("PCA: доля объяснённой дисперсии")
    save(fig, "fig06_clusterability.png", fig_dir)

    pcs = pca.transform(x)[:, :2]
    inc = snap.loc[z.index, "income_group"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for g, c in zip(INCOME_ORDER, COLORS):
        m = (inc == g).to_numpy()
        ax.scatter(pcs[m, 0], pcs[m, 1], s=22, color=c, label=INCOME_RU[g], alpha=0.8)
    for code in ["RUS", "FIN", "USA", "CHN", "IND", "NER", "BRA", "DEU"]:
        if code in z.index:
            i = list(z.index).index(code)
            ax.annotate(code, pcs[i], fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(title="Уровень дохода")
    ax.set_title(f"Страны в пространстве двух главных компонент (срез {last_year})")
    save(fig, "fig07_pca_income.png", fig_dir)
    loadings = pd.Series(pca.components_[0], index=z.columns).sort_values()
    say(f"- Наибольшие нагрузки PC1: {loadings.tail(3).round(2).to_dict()} и {loadings.head(3).round(2).to_dict()}")

    # ---------------- 3. Качество данных ----------------
    say("\n## 3. Качество данных")
    miss = base[cols].isna().mean().sort_values(ascending=False)
    say("| Показатель | Пропусков |\n|---|---|")
    for c, v in miss.items():
        say(f"| {c} | {v:.1%} |")
    say(f"- Строк страна×год без единого значения: {(base['n_filled'] == 0).sum()} из {len(base)}")
    say(f"- Дубликатов (страна, год): {base_all.duplicated(['country_code', 'year']).sum()}")
    rng_cfg = params["quality"]["ranges"]
    bad_total = 0
    for c in cols:
        lo, hi = rng_cfg[RANGE_TYPE[c]]
        bad = ((base[c] < lo) | (base[c] > hi)).sum()
        bad_total += bad
        if bad:
            say(f"- Невозможные значения {c} (вне [{lo}, {hi}]): {bad}")
    say(f"- Всего невозможных значений: {bad_total}")
    q1, q3 = base[cols].quantile(0.25), base[cols].quantile(0.75)
    out = ((base[cols] < q1 - 3 * (q3 - q1)) | (base[cols] > q3 + 3 * (q3 - q1))).sum()
    say(f"- Сильных выбросов (за 3 IQR) по показателям: {out[out > 0].to_dict()}")
    top_out = {c: base.loc[base[c].idxmax(), "country_name"] + f" ({base[c].max():.0f})" for c in ["enr_ter", "ptr_prim", "exp_gdp"]}
    say(f"- Максимумы: {top_out}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([f"{c}" for c in miss.index[::-1]], miss.values[::-1] * 100, color=COLORS[3])
    ax.set_xlabel("Доля пропусков, %")
    ax.set_title("Пропуски по показателям (страна × год, исходная часть)")
    save(fig, "fig01_missing_by_indicator.png", fig_dir)

    fill = panel_all[~panel_all["is_aggregate"]].groupby("year")[cols].apply(lambda d: d.notna().mean() * 100).T
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(fill, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_yticks(range(len(cols)), cols)
    ax.set_xticks(range(len(fill.columns)), fill.columns, rotation=90)
    ax.axvline(list(fill.columns).index(last_year) + 0.5, color="red", lw=2)
    fig.colorbar(im, ax=ax, label="% стран с данными")
    ax.set_title("Заполненность показателей по годам (красная линия — граница исходной части)")
    ax.grid(False)
    save(fig, "fig02_completeness_heatmap.png", fig_dir)

    # ---------------- 4. Распределения и связь с группой дохода ----------------
    say("\n## 4. Распределения признаков")
    sk = snap[cols].skew().round(2)
    say(f"- Асимметрия (срез {last_year}): {sk.to_dict()}")
    say(f"- Сильно скошенные (|skew| > 1): {list(sk[sk.abs() > 1].index)}")
    fig, axes = plt.subplots(4, 4, figsize=(13, 10))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(snap[c].dropna(), bins=25, color=COLORS[3], alpha=0.8)
        ax.set_title(c, fontsize=9)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle(f"Распределения показателей (срез {last_year}, по странам)", y=1.01)
    save(fig, "fig03_distributions.png", fig_dir)

    key = ["enr_ter", "compl_prim", "ptr_prim", "exp_gdp", "out_school", "lit_adult"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    say("| Показатель | " + " | ".join(INCOME_RU[g] for g in INCOME_ORDER) + " |\n|---|---|---|---|---|")
    for ax, c in zip(axes.ravel(), key):
        data = [snap.loc[snap["income_group"] == g, c].dropna() for g in INCOME_ORDER]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, 5), [INCOME_RU[g] for g in INCOME_ORDER], rotation=20)
        ax.set_title(f"{c}: {DESCRIPTION[c]}", fontsize=9)
        say(f"| {c} | " + " | ".join(f"{d.median():.1f}" for d in data) + " |")
    fig.suptitle("Показатели по группам дохода (медианы и квартили)", y=1.01)
    save(fig, "fig04_by_income.png", fig_dir)

    # ---------------- 5. Взаимосвязи ----------------
    say("\n## 5. Взаимосвязи между признаками")
    corr = snap[cols].corr(method="spearman").round(2)
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(key=abs, ascending=False)
    say(f"- Самые сильные связи (Спирмен): {pairs.head(8).to_dict()}")
    say(f"- Пар с |r| > 0,7: {(pairs.abs() > 0.7).sum()} из {len(pairs)}")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Корреляция Спирмена (срез {last_year})")
    ax.grid(False)
    save(fig, "fig05_correlation.png", fig_dir)

    # ---------------- 6. Утечки и недоступные признаки ----------------
    say("\n## 6. Признаки, недоступные в момент расчёта или подменяющие задачу")
    lag = panel_all[~panel_all["is_aggregate"]].groupby("year")[cols].count().sum(axis=1)
    say(f"- Непустых значений по годам (все годы): {lag.to_dict()}")
    say("- income_group и region — внешние метки (типология Всемирного банка), используются только для "
        "проверки кластеров, но не как признаки")

    # ---------------- 7. Гипотезы ----------------
    say("\n## 7. Проверка гипотез (уровень значимости 0.05)")
    groups = [snap.loc[snap["income_group"] == g, "enr_ter"].dropna() for g in INCOME_ORDER]
    h1 = stats.kruskal(*groups)
    say(f"- H1. Охват высшим образованием зависит от уровня дохода. Краскел–Уоллис: H={h1.statistic:.1f}, "
        f"p={h1.pvalue:.2e}, медианы по группам: {[round(float(g.median()), 1) for g in groups]} → "
        + ("подтверждается" if h1.pvalue < 0.05 else "не подтверждается"))
    recent = lag.loc[lag.index > lag.index.max() - 2].mean()
    typical = lag.loc[(lag.index <= lag.index.max() - 2) & (lag.index > lag.index.max() - 12)].median()
    say(f"- H2. Данные за последние годы неполны (задержка публикации): среднее за 2 последних года "
        f"{recent:.0f} значений против медианы {typical:.0f} за 10 предыдущих лет ({recent / typical:.0%}) → "
        + ("подтверждается" if recent < 0.8 * typical else "не подтверждается"))
    pair = snap[["ptr_prim", "compl_prim"]].dropna()
    r3 = stats.spearmanr(pair["ptr_prim"], pair["compl_prim"])
    say(f"- H3. Чем больше учеников на учителя, тем ниже завершение начальной школы: r={r3.statistic:.2f}, "
        f"p={r3.pvalue:.2e}, стран {len(pair)} → " + ("подтверждается" if r3.statistic < 0 and r3.pvalue < 0.05 else "не подтверждается"))
    pair = snap[["exp_gdp", "enr_ter"]].dropna()
    r4 = stats.spearmanr(pair["exp_gdp"], pair["enr_ter"])
    say(f"- H4. Доля расходов на образование в ВВП слабо связана с охватом высшим образованием (|r| < 0,3): "
        f"r={r4.statistic:.2f}, p={r4.pvalue:.2e}, стран {len(pair)} → "
        + ("подтверждается" if abs(r4.statistic) < 0.3 else "не подтверждается"))
    say(f"- H5. В данных есть кластерная структура: статистика Хопкинса {h:.3f} → "
        + ("подтверждается" if h > 0.7 else "выражена слабо"))

    # ---------------- 8. Пример: динамика по нескольким странам ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c in zip(axes, ["enr_ter", "compl_prim", "exp_gdp"]):
        for code in ["RUS", "FIN", "USA", "CHN", "IND", "BRA"]:
            s = panel_all[panel_all["country_code"] == code].set_index("year")[c].dropna()
            if len(s):
                ax.plot(s.index, s.values, marker=".", label=code)
        ax.axvline(last_year + 0.5, color="red", ls=":")
        ax.set_title(c, fontsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle("Динамика показателей по странам (красная линия — граница исходной части)", y=1.03)
    save(fig, "fig08_country_dynamics.png", fig_dir)

    out_path = paths["reports_dir"] / "eda_summary.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nСводка сохранена: {out_path}")


if __name__ == "__main__":
    main()
