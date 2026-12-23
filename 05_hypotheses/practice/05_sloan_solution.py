"""Воркшоп по анализу данных. Самостоятельная работа по Sloan (1996).

Запустите из терминала: python 05_sloan_solution.py
Или откройте Jupyter в папке с заданием и выполните %run 05_sloan_solution.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def panel(raw):
    """Строго соседние годы. Отчёт за прошлый год даёт активы на начало года."""
    x = raw.sort_values(["code", "year"]).copy()
    assert not x.duplicated(["code", "year"]).any()
    x["assets"] = x["assets"].where(x.assets > 0)

    g = x.groupby("code")
    consecutive = g.year.diff().eq(1)
    previous_assets = g.assets.shift(1).where(consecutive)
    x["avg_assets"] = (previous_assets + x.assets) / 2

    # Отношения приведены в долях, например, 0.1 означает 10%.
    x["E"] = x.net_income / x.avg_assets
    x["CF"] = x.ocf / x.avg_assets
    x["ACC"] = (x.net_income - x.ocf) / x.avg_assets

    # Будущая прибыль делится на средние активы будущего года.
    # До этого шага не отбрасываем строки с отсутствующим OCF.
    next_year = g.year.shift(-1).eq(x.year + 1)
    x["E_next"] = x.groupby("code").E.shift(-1).where(next_year)
    x = x.dropna(subset=["E", "ACC", "CF", "E_next"]).copy()
    np.testing.assert_allclose(x.E, x.ACC + x.CF, atol=1e-12)
    return x


def ols(x, factors, year_effects):
    """МНК с константой и ковариационной матрицей CR1 по эмитентам."""
    design = x[factors].copy()
    design.insert(0, "const", 1.0)
    if year_effects:
        years = pd.get_dummies(x.year, drop_first=True, dtype=float)
        design = pd.concat([design, years], axis=1)

    X, y = design.to_numpy(dtype=float), x.E_next.to_numpy()
    n, k = X.shape
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == k

    # Сначала складываем вклады наблюдений внутри компании.
    u = y - X @ b
    scores = pd.DataFrame(X * u[:, None]).groupby(x.code.to_numpy()).sum()
    G = len(scores)
    S = scores.to_numpy()
    inv = np.linalg.inv(X.T @ X)
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V = correction * inv @ (S.T @ S) @ inv
    return pd.Series(b, index=design.columns), V


def compare(x, label, year_effects=False):
    """Сравниваем коэффициенты двух компонент в одной регрессии."""
    baseline, _ = ols(x, ["E"], year_effects)
    b, V = ols(x, ["ACC", "CF"], year_effects)
    diff = b["CF"] - b["ACC"]
    se = np.sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2])
    df = x.code.nunique() - 1
    p_value = 2 * student_t.sf(abs(diff / se), df)
    radius = student_t.ppf(0.975, df) * se

    # Замена ACC на E даёт тот же контраст в коэффициенте при CF.
    alt, cov = ols(x, ["E", "CF"], year_effects)
    np.testing.assert_allclose([alt["CF"], np.sqrt(cov[2, 2])], [diff, se])
    print(f"\n{label} · {len(x)} наблюдений, {x.code.nunique()} компаний")
    print(f"Модель 1. E = {baseline['E']:.4f}")
    print(f"Модель 2. ACC = {b['ACC']:.4f}, CF = {b['CF']:.4f}")
    print(f"Разность CF − ACC = {diff:.4f}, SE = {se:.4f}, p = {p_value:.4f}")
    print(f"95%-й интервал [{diff - radius:.4f}, {diff + radius:.4f}]")


def main():
    raw = pd.read_csv(Path(__file__).with_name("05_sloan.csv"))
    x = panel(raw)
    print("Число наблюдений по текущему году")
    print(x.groupby("year").size().to_string())
    print("\nПример X5")
    print(x.loc[x.code == "X5", ["year", "avg_assets", "E", "ACC", "CF", "E_next"]]
          .round(6).to_string(index=False))
    compare(x, "Вся выборка")
    compare(x, "С эффектами года", year_effects=True)

    # Дополнительная проверка. У каждого эмитента должны быть все три пары лет.
    complete = x.groupby("code").year.transform("nunique").eq(3)
    compare(x[complete], "Сбалансированная панель", year_effects=True)


if __name__ == "__main__":
    main()
