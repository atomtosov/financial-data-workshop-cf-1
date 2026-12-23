"""МНК с поглощением фиксированных эффектов. Поправка CR1 учитывает ранг индикаторов."""

import numpy as np
import pandas as pd
from scipy.stats import t as student
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

returns = ["r0", "r1", "r2", "r3", "r4", "r26_5"]
controls = [r + tag for r in returns for tag in ["p", "n"]] + ["sd"]


# Винзоризация внутри одного периода. У отрицательных доходностей сохраняем знак.
def prepare(raw):
    d = raw.reset_index(drop=True).copy()
    cont = ["ratio", "trade_ratio"] + returns + ["sd"]
    x = d[cont]
    w = x.clip(x.quantile(0.01), x.quantile(0.99), axis=1)
    d["vol_w"] = w.ratio
    d["trades_w"] = w.trade_ratio
    d["logvol"] = np.log(d.ratio)
    for r in returns:
        d[r + "p"] = w[r].clip(lower=0)
        d[r + "n"] = w[r].clip(upper=0)
    d["sd"] = w.sd
    return d


def codes(v):
    return pd.factorize(v, sort=True)[0]


# Вычитаем средние по группам до сходимости. В несбалансированной панели одного прохода мало.
def within(mat, groups, mode):
    if mode == "none":
        return mat - mat.mean(0), 1
    gs = groups[:1] if mode == "stock" else groups
    ns = [np.bincount(g) for g in gs]
    x = mat.astype(float, copy=True)
    for k in range(1000):
        largest = 0
        for g, n in zip(gs, ns):
            means = (
                np.stack([np.bincount(g, weights=z) for z in x.T], axis=1) / n[:, None]
            )
            largest = max(largest, abs(means).max())
            x -= means[g]
        if len(gs) == 1 or largest < 1e-10:
            break
    else:
        raise RuntimeError("FE did not converge")
    # Для двух наборов эффектов ранг равен числу уровней минус число связных компонент.
    rank = sum(map(len, ns))
    if len(gs) > 1:
        graph = coo_matrix(
            (np.ones(len(x)), (gs[0], gs[1] + len(ns[0]))), shape=(rank, rank)
        )
        rank -= connected_components(graph, directed=False, return_labels=False)
    return x, rank


def fit(d, vars, fe="both", y="vol_w"):
    gs = [codes(d[c]) for c in ("ticker", "week")]
    assert not d.duplicated(["ticker", "week"]).any()
    z, rk = within(d[[y] + vars].to_numpy(dtype=float), gs, fe)
    x = z[:, 1:]
    dep = z[:, 0]
    n, m = x.shape
    beta, _, rank, _ = np.linalg.lstsq(x, dep, rcond=None)
    if rank < m:
        raise ValueError(("rank", rank, m))
    u = dep - x @ beta
    inv = np.linalg.inv(x.T @ x)
    influence = (x * u[:, None]) @ inv

    def cr(g):
        sums = np.stack([np.bincount(g, weights=v) for v in influence.T], axis=1)
        G = len(sums)
        return (sums.T @ sums) * (G / (G - 1)) * ((n - 1) / (n - m - rk))

    # Для двух кластеров складываем матрицы ковариаций по каждой оси и вычитаем пересечение.
    v1 = cr(gs[0])
    v2 = v1 + cr(gs[1]) - (influence.T @ influence) * (n / (n - m - rk))
    ns = [max(g) + 1 for g in gs]

    # Линейный контраст учитывает ковариацию оценок коэффициентов.
    def lincomb(label, weights=None):
        w = np.array([(weights or {label: 1}).get(c, 0) for c in vars])
        assert abs(w).sum() > 0
        b = w @ beta
        row = dict(
            variable=label,
            beta=b,
            n=n,
            stocks=ns[0],
            weeks=ns[1],
            within_r2=1 - u @ u / (dep @ dep),
            fe=fe,
        )
        for tag, V, G in [("firm", v1, ns[0]), ("two", v2, min(ns))]:
            var = w @ V @ w
            se = np.sqrt(var) if var > 0 else np.nan
            q = student.ppf(0.975, G - 1)
            row.update(
                {
                    tag + "_se": se,
                    tag + "_p": 2 * student.sf(abs(b / se), G - 1),
                    tag + "_lo": b - q * se,
                    tag + "_hi": b + q * se,
                }
            )
        return row

    return lincomb


def highlow(d, model, rhs=controls, fe="both", y="vol_w"):
    f = fit(d, ["MAX", "MIN"] + rhs, fe, y)
    return [
        dict(model=model, **r)
        for r in (f("MAX"), f("MIN"), f("MAX-MIN", {"MAX": 1, "MIN": -1}))
    ]


# M1–M5 всегда используют один и тот же набор строк.
def ladder(d):
    models = [
        ("M1", [], "none"),
        ("M2", controls[:2], "none"),
        ("M3", controls, "none"),
        ("M4", controls, "stock"),
        ("M5", controls, "both"),
    ]
    return sum([highlow(d, k, c, fe) for k, c, fe in models], [])
