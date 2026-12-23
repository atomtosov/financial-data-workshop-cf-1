"""Дневные обороты TQBR для занятий 07_03 и 07_04.
Денежные величины в рублях. Доли от 0 до 1. Работает с локальными данными.
"""
import numpy as np
import pandas as pd
from engine import DATA


def daily_market():
    """Строка — торговая сессия, столбец — тикер. Нулевые обороты сохраняем."""
    raw = pd.read_csv(DATA / "common_tqbr.csv.gz", parse_dates=["TRADEDATE"])
    assert not raw.duplicated(["TRADEDATE", "SECID"]).any()
    assert raw["VALUE"].ge(0).all()
    daily = raw.pivot(index="TRADEDATE", columns="SECID", values="VALUE").sort_index()
    return daily.loc[daily.sum(axis=1) > 0]


def prior_adv(d, daily, window=60):
    """Вернуть календарь, тикеры и ADV в порядке бумаг d.names на контрольном периоде."""
    # Для заседания в нерабочую дату двигаемся только назад.
    labels = d.prev[d.cut:]
    pos = daily.index.get_indexer(labels, method="ffill")
    if window < 1 or pos.min() < window:
        raise ValueError("Недостаточно сессий на начало периода.")

    calendar = pd.DataFrame({
        "period": d.dates[d.cut:],
        "label": labels,
        "session": daily.index[pos],
        "first": daily.index[pos - window],
        "last": daily.index[pos - 1],
    })
    assert (calendar["last"] < calendar["session"]).all()
    assert (calendar["session"] <= calendar["label"]).all()

    # Нет совпадения в справочнике — оставляем NaN в том же столбце.
    link = pd.read_csv(DATA / "bridge.csv").set_index("name")["ticker"]
    assert link.index.is_unique and link.is_unique
    tickers = link.reindex(d.names)
    avg = daily.rolling(window, min_periods=window).mean().iloc[pos - 1]
    adv = avg.reindex(columns=tickers.tolist()).to_numpy()
    return calendar, tickers.to_numpy(), adv


def launch_bounds(w, adv, capital=5e9, days=3, participation=.10, position_limit=.10):
    """Ограничения для отдельных запусков с нулевых позиций.

    Строки w и adv относятся к одним и тем же датам, столбцы — к одним и тем же
    бумагам. В fixed сохраняем целевые веса. В flexible можно перераспределять
    деньги по тому же списку бумаг в пределах position_limit на каждое имя.
    Код не оценивает доходность фактически исполненных сделок.
    """
    w = np.asarray(w)
    adv = np.asarray(adv)
    assert w.ndim == 2 and w.shape == adv.shape
    assert np.isfinite(w).all() and (w >= 0).all() and (w.sum(axis=1) <= 1+1e-10).all()
    assert capital > 0 and days > 0 and 0 < participation <= 1 and 0 < position_limit <= 1
    assert (adv[np.isfinite(adv)] >= 0).all()

    in_portfolio = w > 0
    known = np.isfinite(adv)
    fraction = days * participation * adv / capital
    result = pd.DataFrame({
        "stocks": in_portfolio.sum(axis=1),
        "unknown": (in_portfolio & ~known).sum(axis=1),
    })

    for label, budget in [("fixed", w), ("flexible", in_portfolio * position_limit)]:
        # Известные бумаги ограничены одновременно спросом и оборотом.
        part = np.where(known, np.minimum(budget, fraction), 0).sum(axis=1)
        # Оптимистичный случай даёт неизвестной бумаге весь её допустимый вес.
        unknown = np.where(known, 0, budget).sum(axis=1)
        result[label + "_known"] = np.minimum(1, part)
        result[label + "_upper"] = np.minimum(1, part + unknown)
    return result
