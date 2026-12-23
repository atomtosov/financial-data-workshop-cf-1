"""Панель по обыкновенным акциям TQBR. Исходные данные не изменяются."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def make_panel():
    raw = pd.read_csv(DATA / "common_tqbr.csv.gz", parse_dates=["TRADEDATE"])
    assert not raw.duplicated(["TRADEDATE", "SECID"]).any()
    # Субботы с торгами входят в календарь, дни без сделок по всему рынку исключаются.
    d = raw[raw.TRADEDATE.isin(raw.loc[raw.NUMTRADES > 0, "TRADEDATE"])]
    w = d.pivot(
        index="TRADEDATE",
        columns="SECID",
        values=["CLOSE", "VOLUME", "NUMTRADES", "VALUE"],
    )
    price = w["CLOSE"].where(w["CLOSE"] > 0)
    dates = price.index
    sessions = pd.Series(np.arange(len(dates)), index=dates)
    wk = sessions.resample("W-SUN")
    last = wk.last().dropna().astype(int)
    # Отсутствие сделки в последний торговый день недели не подменяем старой ценой.
    p = price.iloc[last.values].set_axis(last.index).reindex(wk.size().index)
    ret = p.pct_change(fill_method=None)
    features = {
        "close": p,
        "prior": p.shift(1),
        "r26_5": p.shift(5) / p.shift(27) - 1,
        "sd": ret.shift().rolling(26, min_periods=20).std() * np.sqrt(52),
    }
    for j in range(5):
        features["r" + str(j)] = ret.shift(j)
    # Новая непрерывная история после ценового разрыва или длинной приостановки.
    rel = price / price.ffill().shift()
    ti = pd.DataFrame(
        np.broadcast_to((dates - dates[0]).days.to_numpy()[:, None], price.shape),
        index=dates,
        columns=price.columns,
    )
    valid_day = ti.where(price.notna())
    gap = ti - valid_day.ffill().shift()

    def last_break(k):
        br = (gap.isna() | (gap > 60) | (rel > k) | (rel < 1 / k)) & price.notna()
        return ti.where(br).ffill().to_numpy()

    breaks = last_break(4)
    strict = last_break(2)
    arr = price.to_numpy()
    vol = w.VOLUME.to_numpy()
    ntr = w.NUMTRADES.to_numpy()
    val = w.VALUE.to_numpy()
    calendar = dates.values.astype("datetime64[D]").astype("int64")
    rows = []
    for sunday, t in last.items():
        end = dates[t]
        if end.year < 2016:
            continue
        if end.year == 2022:
            continue
        # В знаменатель включены 52 календарные недели до понедельника.
        monday = (
            (sunday - pd.Timedelta(days=6))
            .to_datetime64()
            .astype("datetime64[D]")
            .astype(int)
        )
        q = calendar.searchsorted(monday)
        b = calendar.searchsorted(monday - 364)
        u = t - 20
        a = calendar.searchsorted(calendar[u] - 336, side="right")
        prior = vol[b:q]
        cnt = np.isfinite(prior).sum(axis=0)
        cur = vol[q : t + 1]
        cp = arr[t]
        history = arr[a : u + 1]
        nvalid = np.isfinite(history).sum(axis=0)
        mx = np.max(np.where(np.isfinite(history), history, -np.inf), axis=0)
        mn = np.min(np.where(np.isfinite(history), history, np.inf), axis=0)
        # Первое наблюдение не позже начала обоих окон.
        bound = calendar[min(a, b)] - calendar[0]
        ready = (
            (breaks[t] <= bound) & (cnt >= 0.95 * (q - b)) & (nvalid >= 200) & (mx > mn)
        )
        ready &= np.isfinite(cur).all(axis=0) & np.isfinite(cp)
        data = {k: f.loc[sunday].to_numpy() for k, f in features.items()}
        for s in data.values():
            ready &= np.isfinite(s)
        ids = np.nonzero(ready)[0]
        if not len(ids):
            continue
        row = pd.DataFrame({k: s[ids] for k, s in data.items()})
        row["ticker"] = p.columns[ids]
        row["date"] = end
        row["week"] = sunday
        row["ref_end"] = dates[u]
        row["days"] = t - q + 1
        row["nprice"] = nvalid[ids]
        row["clean2"] = strict[t, ids] <= bound
        row["high"] = mx[ids]
        row["low"] = mn[ids]
        row["MAX"] = (cp[ids] >= mx[ids]).astype(int)
        row["MIN"] = (cp[ids] <= mn[ids]).astype(int)
        row["pct"] = 100 * (history[:, ids] <= cp[ids]).sum(axis=0) / nvalid[ids]
        row["near_high"] = cp[ids] / mx[ids] - 1
        row["near_low"] = cp[ids] / mn[ids] - 1
        row["activity"] = (prior[:, ids] > 0).sum(axis=0) / cnt[ids]
        row["median_rub"] = np.nanmedian(val[b:q, ids], axis=0)
        row["volume"] = cur[:, ids].mean(axis=0)
        row["base"] = np.nanmean(prior[:, ids], axis=0)
        row["ratio"] = row.volume / row.base
        row["trade_ratio"] = ntr[q : t + 1, ids].mean(axis=0) / np.nanmean(
            ntr[b:q, ids], axis=0
        )
        # Альтернативы. Последняя сессия наблюдаемой недели исключена при lag=1.
        for weeks, lag in [(48, 5), (26, 20), (104, 20), (52, 1), (48, 1), (52, 20)]:
            j = t - lag
            i = calendar.searchsorted(calendar[j] - 7 * weeks, side="right")
            h = arr[i : j + 1, ids]
            hi = np.max(np.where(np.isfinite(h), h, -np.inf), axis=0)
            lo = np.min(np.where(np.isfinite(h), h, np.inf), axis=0)
            ok = (
                (calendar[j] - calendar[0] >= 7 * weeks)
                & (breaks[t, ids] <= calendar[i] - calendar[0])
                & (np.isfinite(h).sum(axis=0) >= int(200 * weeks / 48))
                & (hi > lo)
            )
            label = (
                f"{weeks}_lag{lag}"
                if (weeks, lag) in [(48, 1), (52, 20)]
                else str(weeks)
            )
            row["MAX" + label] = np.where(ok, cp[ids] >= hi, np.nan)
            row["MIN" + label] = np.where(ok, cp[ids] <= lo, np.nan)
        rows.append(row)
    out = (
        pd.concat(rows, ignore_index=True)
        .sort_values(["ticker", "week"])
        .reset_index(drop=True)
    )
    by = out.groupby("ticker")
    consecutive = by.week.diff().dt.days.eq(7)
    for k in ["MAX", "MIN"]:
        # Первое пересечение текущей границы после наблюдаемой недели внутри или с другой стороны.
        cross = out.prior.lt(out.high) if k == "MAX" else out.prior.gt(out.low)
        out["enter_" + k] = (
            consecutive & out[k].eq(1) & by[k].shift().eq(0) & cross
        ).astype(int)
    assert (out.MAX + out.MIN <= 1).all() and (out.ratio > 0).all()
    assert not out.duplicated(["ticker", "week"]).any()
    return out
