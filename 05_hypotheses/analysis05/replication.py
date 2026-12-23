"""Проверки устойчивости. Из корня пакета запустите python -m analysis05.replication."""

import numpy as np
import pandas as pd
from .panel import ROOT, DATA, make_panel
from .estimate import controls, highlow, ladder, fit, prepare


def robustness(d):
    rows = []

    def add(name, s=d, **params):
        rows.extend(highlow(s, name, **params))

    add("M5")
    add("unclipped_y", y="ratio")
    add("raw_without_RGSS", d[d.ticker != "RGSS"], y="ratio")
    add("without_RGSS", d[d.ticker != "RGSS"])
    add("without_largest_1", d.drop(index=d.ratio.idxmax()), y="ratio")
    # Меняем только порог винзоризации зависимой переменной.
    for q in [0.005, 0.025, 0.05]:
        h = d.copy()
        h["yw"] = d.ratio.clip(*d.ratio.quantile([q, 1 - q]).values)
        add("winsor_" + str(q), h, y="yw")
    add("log_ratio", y="logvol")
    add("number_trades", y="trades_w")
    add("drop_thin", d[(d.median_rub >= 1_000_000) & (d.activity >= 0.95)])
    add("tight_break", d[d.clean2])
    add("liquid_10m", d[d.median_rub >= 10_000_000])
    add("thin_10m", d[d.median_rub < 10_000_000])
    add("prior_activity", d[d.activity >= 0.98])
    # Эффект через две разные подвыборки сравниваем прямым тестом в общей модели.
    inter = d.copy()
    inter["liquid"] = (inter.median_rub >= 10_000_000).astype(int)
    names = ["MAX", "MIN"] + controls
    for k in names:
        inter[k + "_liq"] = inter[k] * inter.liquid
    f = fit(inter, names + ["liquid"] + [k + "_liq" for k in names])
    for k in ["MAX", "MIN"]:
        rows.append(dict(model="liquid_minus_thin", **f(k, {k + "_liq": 1})))
    add("only_5_sessions", d[d.days.eq(5)])
    for yr in sorted(d.date.dt.year.unique()):
        add(f"omit_{yr}", d[d.date.dt.year != yr])
    # Все альтернативные окна сравниваем с M5 на тех же строках.
    for wh in [48, 26, 52, 104]:
        sub = d.dropna(subset=[f"MAX{wh}", f"MIN{wh}"]).copy()
        add("paired_" + str(wh), sub)
        for k in ["MAX", "MIN"]:
            sub[k] = sub[f"{k}{wh}"]
        add("range_" + str(wh), sub)
    # Допускаем более гибкую связь активности с доходностями.
    nc = []
    z = d.copy()
    for c in controls[:-1]:
        z[c + "_sq"] = z[c] ** 2
        nc.append(c + "_sq")
    add("quadratic", z, rhs=controls + nc)
    for lag in (1, 2, 3, 4):
        z["lv" + str(lag)] = (
            z.groupby("ticker")
            .vol_w.shift(lag)
            .where(z.groupby("ticker").week.diff(lag).dt.days == 7 * lag)
        )
    lv = ["lv" + str(lag) for lag in range(1, 5)]
    # Проверка при контроле инерции объёмов, отдельно от основных спецификаций.
    zz = z.dropna(subset=lv)
    add("paired_lags", zz)
    add("lag_volume", zz, rhs=controls + lv)
    # Аналог первого этапа статьи. Собственный объём исключён из среднего рынка.
    z = d.copy()
    peers = z.groupby("week").vol_w
    z["market"] = (peers.transform("sum") - z.vol_w) / (peers.transform("size") - 1)
    g = z.groupby("ticker")
    m = z.market - g.market.transform("mean")
    y = z.vol_w - g.vol_w.transform("mean")
    coef = (m * y).groupby(z.ticker).transform("sum") / (m * m).groupby(
        z.ticker
    ).transform("sum")
    z["abn"] = y - m * coef
    z = z.dropna(subset=["abn"])
    add("market_residual", z, fe="none", y="abn")
    add("market_residual_fe", z, y="abn")
    return rows


def windows(d):
    # Отдельно меняем длину истории и дату её окончания на общей выборке.
    cases = [
        (48, 20, ""),
        (52, 20, "52_lag20"),
        (48, 5, "48"),
        (48, 1, "48_lag1"),
        (52, 1, "52"),
    ]
    z = d.dropna(subset=[s + suffix for _, _, suffix in cases for s in ["MAX", "MIN"]])
    out = []
    for length, lag, suffix in cases:
        x = z.copy()
        for k in ["MAX", "MIN"]:
            x[k] = z[k + suffix]
        for row in ladder(x):
            out.append(
                dict(
                    length=length,
                    lag=lag,
                    high=int(x.MAX.sum()),
                    low=int(x.MIN.sum()),
                    **row,
                )
            )
    return out


def boundaries(d):
    z = d.copy()
    # Десять состояний внутри и два экстремума. База — пятый дециль.
    idx = np.ceil(z.pct / 10).clip(1, 10).astype(int)
    idx = idx.mask(z.MIN == 1, 0).mask(z.MAX == 1, 11)
    labels = ["MIN"] + ["D" + str(i) for i in range(1, 11)] + ["MAX"]
    others = [k for k in labels if k != "D5"]
    for i, k in enumerate(labels):
        if k != "D5":
            z[k] = (idx == i).astype(int)
    calc = fit(z, others + controls)
    result = []
    for i, k in enumerate(labels):
        r = calc(k) if k != "D5" else {"variable": "D5", "beta": 0}
        result.append(dict(group_n=int((idx == i).sum()), **r))
    result += [
        calc("MAX-D10", {"MAX": 1, "D10": -1}),
        calc("MIN-D1", {"MIN": 1, "D1": -1}),
    ]
    for name in ["MAX", "MIN"]:
        # На границах ±2% и ±5% убираем погрешность деления цен в float64.
        distance = (z.near_high if name == "MAX" else -z.near_low).round(12)
        for band in [0.02, 0.05]:
            keep = distance.abs() <= band
            sub = z[keep].copy()
            sub["distance"] = distance[keep]
            sub["pos"] = sub.distance.clip(lower=0)
            sub = sub.loc[(sub.near_high.abs() != 0) & (sub.near_low.abs() != 0)]
            # Локальная линейная проверка в узком диапазоне, без интерпретации как RDD.
            fun = fit(sub, [name, "distance", "pos"] + controls)
            result.append(
                dict(
                    group_n=int(sub[name].sum()),
                    **fun(f"{name}_local_{int(100 * band)}", {name: 1}),
                )
            )
    return result


def entry(d):
    z = d.copy()
    good = z.groupby("ticker").week.diff().dt.days.eq(7)
    z = z[good].copy()
    for k in ["MAX", "MIN"]:
        z["other_" + k] = z[k] - z["enter_" + k]
    names = ["enter_MAX", "other_MAX", "enter_MIN", "other_MIN"]
    f = fit(z, names + controls)
    rows = [dict(group_n=int(z[k].sum()), **f(k)) for k in names]
    for k in ["MAX", "MIN"]:
        rows.append(f("diff_" + k, {"enter_" + k: 1, "other_" + k: -1}))
    return rows


def events(d):
    # Берём первые подходящие входы по календарю, разделяя центры минимум 21 неделей.
    # Требуем все 21 наблюдение. Контрольные недели — все строки вне отобранных окон.
    z = d.sort_values(["ticker", "week"]).reset_index(drop=True).copy()
    time = np.zeros(len(z), int) - 99
    who = np.full(len(z), "", dtype="<U3")
    saved = []
    for ticker, grp in z.groupby("ticker"):
        loc = {day: i for day, i in zip(grp.week, grp.index)}
        most_recent = None
        for j in grp[(grp.enter_MAX == 1) | (grp.enter_MIN == 1)].itertuples():
            if most_recent is not None and (j.week - most_recent).days < 147:
                continue
            ids = [loc.get(j.week + pd.Timedelta(weeks=h)) for h in range(-10, 11)]
            if None in ids:
                continue
            assert np.all(time[ids] == -99)
            side = "MAX" if j.enter_MAX else "MIN"
            who[ids] = side
            time[ids] = np.arange(-10, 11)
            most_recent = j.week
            saved.append(dict(ticker=ticker, date=j.date, side=side))
    names = []
    for side in ("MAX", "MIN"):
        for h in range(-10, 11):
            field = f"{side}_{h}"
            names.append(field)
            z[field] = ((who == side) & (time == h)).astype(int)
    f = fit(z, names + controls)
    out = []
    for side in ["MAX", "MIN"]:
        for h in range(-10, 11):
            field = f"{side}_{h}"
            out.append(dict(side=side, h=h, events=int(z[field].sum()), **f(field)))
        out.append(
            dict(
                side=side,
                h=99,
                events=int(z[side + "_0"].sum()),
                **f(side + "_jump", {side + "_0": 1, side + "_-1": -1}),
            )
        )
    return out, saved


def run(rebuild=False, dest=None):
    """Пересчитать таблицы. При rebuild=True собираем панель непосредственно из дневных данных."""
    dest = ROOT / "results" if dest is None else dest
    dest.mkdir(parents=True, exist_ok=True)
    if rebuild:
        raw = make_panel()
        raw.to_csv(dest / "weekly_rebuilt.csv.gz", index=False)
    else:
        raw = pd.read_csv(
            DATA / "weekly.csv.gz",
            parse_dates=["date", "week", "ref_end"],
            float_precision="round_trip",
        )
    records = {
        k: []
        for k in [
            "regressions",
            "robustness",
            "deciles",
            "entry",
            "event_profile",
            "events",
            "summary",
            "annual",
            "coefficients",
            "windows",
        ]
    }
    for period, sub in [
        ("2016-2021", raw[raw.date.dt.year < 2022]),
        ("2023-2025", raw[raw.date.dt.year >= 2023]),
    ]:
        d = prepare(sub)

        def save(key, vals):
            records[key].extend([dict(period=period, **r) for r in vals])

        print(
            period,
            "| строк",
            len(d),
            "| недель",
            d.week.nunique(),
            "| акций",
            d.ticker.nunique(),
            flush=True,
        )
        save("regressions", ladder(d))
        save("windows", windows(d))
        f = fit(d, ["MAX", "MIN"] + controls)
        save("coefficients", [f(k) for k in ["MAX", "MIN"] + controls])
        save("robustness", robustness(d))
        save("deciles", boundaries(d))
        save("entry", entry(d))
        profile, es = events(d)
        save("event_profile", profile)
        save("events", es)
        for k, g in [
            ("All", d),
            ("MAX", d[d.MAX == 1]),
            ("MIN", d[d.MIN == 1]),
            ("Inside", d[d.MAX + d.MIN == 0]),
        ]:
            save(
                "summary",
                [
                    dict(
                        group=k,
                        n=len(g),
                        stocks=g.ticker.nunique(),
                        weeks=g.week.nunique(),
                        mean_w=g.vol_w.mean(),
                        raw_median=g.ratio.median(),
                        raw_mean=g.ratio.mean(),
                        abs_return=g.r0.abs().mean(),
                        mean_max=g.MAX.mean(),
                        mean_min=g.MIN.mean(),
                        y01=g.ratio.quantile(0.01),
                        y99=g.ratio.quantile(0.99),
                    )
                ],
            )
        for yr, a in d.groupby(d.date.dt.year):
            save(
                "annual",
                [
                    dict(year=yr, high=int(a.MAX.sum()), low=int(a.MIN.sum()), **r)
                    for r in highlow(a, "M5")
                ],
            )
    frames = {name: pd.DataFrame(rows) for name, rows in records.items()}
    for key, df in frames.items():
        df.to_csv(dest / (key + ".csv"), index=False)
    return frames


def check(frames):
    """Сверка с сохранёнными результатами пилота. Эталоны никогда не заменяем."""
    for name, df in frames.items():
        expected = pd.read_csv(ROOT / "reference" / (name + ".csv"))
        actual = df.copy()
        if name == "events":
            actual["date"] = pd.to_datetime(actual.date).dt.strftime("%Y-%m-%d")
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-7
        )
    return len(frames)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="Пересобрать панель из дневных данных"
    )
    output = run(rebuild=parser.parse_args().rebuild)
    print("Таблиц совпало с эталоном:", check(output))
