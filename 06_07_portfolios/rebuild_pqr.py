"""Повторное создание российского эталона PQR 0.4.1 для занятия 06.

Выполните python rebuild_pqr.py в отдельном процессе. Входные файлы в data/.
Готовый pqr_reference.npz входит в комплект. Запуск скрипта заменяет его.
Для пересчёта понадобятся зависимости PQR, которые указаны в README.md.
"""

import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PQR_SHA = "dc6e14fef79c2b0fd7e8fe0867d2acf4ed4166563efdab5f5788320dccb87b75"


def read_files():
    frames = []
    for name in ("close_price", "pe", "mcap"):
        a = pd.read_csv(DATA / (name + ".csv"), index_col=0, parse_dates=True)
        assert (
            a.index.is_unique
            and a.index.is_monotonic_increasing
            and a.columns.is_unique
        )
        frames.append(a)
    return frames


def reference(raw, tmp):
    """Те же вызовы PQR, что в оригинальном блокноте. Только российские входы."""
    pkg = DATA / "pqr-0.4.1.tar.gz"
    if hashlib.sha256(pkg.read_bytes()).hexdigest() != PQR_SHA:
        raise ValueError("Ожидался исходный архив PQR 0.4.1 из комплекта.")
    with tarfile.open(pkg) as f:
        f.extractall(tmp, filter="data")
    folder = Path(tmp) / "pqr-0.4.1"
    sys.path.insert(0, str(folder))
    try:
        import pqr as q

        if not Path(q.__file__).resolve().is_relative_to(folder):
            raise ImportError("Запустите rebuild_pqr.py в отдельном процессе Python.")
    finally:
        sys.path.pop(0)
    price, pe, cap = q.utils.align(*q.utils.replace_with_nan(*raw, to_replace=0))
    u = price > 1
    calc = q.utils.partial(
        q.calculate_returns, universe_returns=q.prices_to_returns(price)
    )
    partial = q.utils.partial
    compose = q.utils.compose
    signal = compose(
        partial(q.factors.filter, universe=u),
        partial(q.factors.look_back_mean, period=0),
        partial(q.factors.lag, period=1),
        partial(q.factors.hold, period=6),
    )(pe)
    ew = q.factors.backtest_factor_portfolios(
        signal,
        q.factors.split_quantiles(4, "less"),
        q.equal_weights,
        calc,
        add_wml=True,
    )
    by_cap = compose(partial(q.normalized_weights, base_weights=cap.shift(1)))
    vw = q.factors.backtest_factor_portfolios(
        signal, q.factors.split_quantiles(4, "less"), by_cap, calc, add_wml=False
    )
    portfolios = {}
    for family, group in (("EW", ew), ("VW", vw)):
        for p in group:
            portfolios[family + "_" + p.name] = (p.holdings, p.returns)
    # Benchmark.from_universe выдаёт лишь доходности. Веса берём у исходного allocator.
    for family, alloc in (("EW", q.equal_weights), ("VW", by_cap)):
        name = family + "_Benchmark"
        bench = q.Benchmark.from_universe(
            universe=u, allocator=alloc, calculator=calc, name=name
        )
        portfolios[name] = (alloc(u.astype("int8")), bench.returns)
    inv = pe.copy()
    inv[inv < 0] = 0
    inv = 1 / inv
    weighted_signal = compose(
        partial(q.factors.look_back_mean, period=0),
        partial(q.factors.lag, period=1),
        partial(q.factors.hold, period=1),
    )(inv)
    smart = q.factors.backtest_factor_portfolios(
        signal,
        q.factors.split_quantiles(1, "more"),
        compose(partial(q.normalized_weights, base_weights=weighted_signal)),
        calc,
        add_wml=False,
    )[0]
    portfolios["Smart_Beta"] = (smart.holdings, smart.returns)
    return portfolios, signal

def main():
    raw = read_files()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        # На первых датах P/E отсутствует по всем бумагам.
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        warnings.filterwarnings(
            "ignore",
            message="The 'axis' keyword in DataFrame.rolling is deprecated",
            category=FutureWarning,
        )
        portfolios, signal = reference(raw, tmp)
    assert len(portfolios) == 12
    fields = {
        "names": np.array(list(portfolios), dtype=str),
        "stocks": signal.columns.to_numpy(dtype=str),
        "signal": signal.to_numpy(dtype=float),
        "signal_dates": signal.index.to_numpy(dtype="datetime64[ns]"),
    }
    for key, (weights, returns) in portfolios.items():
        assert weights.columns.equals(signal.columns)
        assert weights.index.equals(returns.index)
        fields[key + "_dates"] = weights.index.to_numpy(dtype="datetime64[ns]")
        fields[key + "_w"] = weights.to_numpy(dtype=float)
        fields[key + "_r"] = returns.to_numpy(dtype=float)
    np.savez_compressed(DATA / "pqr_reference.npz", **fields)
    print("Сохранён эталон PQR 0.4.1 для 12 рядов в data/pqr_reference.npz")


if __name__ == "__main__":
    main()
