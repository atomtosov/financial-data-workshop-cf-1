"""Блокнот 06–07. Расчёт портфелей по месячным ценам. Все функции используют только локальные файлы."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT/"data", ROOT/"results"
RES.mkdir(exist_ok=True)
TRAIN, TEST, ALL = "2008–2015", "2016–08.2021", "2008–08.2021"
RATES = [0,10,25,50,100]


def read(key):
    x = pd.read_csv(DATA/(key+".csv"), index_col=0, parse_dates=True)
    assert x.index.is_unique and x.columns.is_unique
    assert (np.diff(x.index.to_period("M").asi8) == 1).all()
    return x.where(x > 0)


class Inputs:
    def __init__(self):
        # Имена без P/E могут участвовать в чистом Momentum.
        p = read("close_price").sort_index(axis=1)
        v, m, pe = [read(k).reindex_like(p) for k in ("trading_volume","mcap","pe")]
        self.all_dates = p.index
        self.names = p.columns.to_numpy()
        self.frame = (p,v,m,pe)
        self.start = p.index.searchsorted("2008-01-01")
        sl = slice(self.start,None)
        self.sl = sl
        self.dates = p.index[sl]
        self.prev = p.index[self.start-1:-1]
        self.info = p.index[self.start-2:-2]
        self.cut = self.dates.searchsorted("2016-01-01")
        assert self.cut==96 and len(self.dates)==164
        self.periods = {TRAIN:slice(0,self.cut),TEST:slice(self.cut,None), ALL:slice(None)}
        self.raw = p.pct_change(fill_method=None).to_numpy()[sl]
        self.ret = np.nan_to_num(self.raw, nan=0)
        self.alive = v.notna().to_numpy()[sl]
        self.active_at_trade = v.notna().shift(1).to_numpy()[sl].astype(bool)
        self.price_at_trade = p.notna().shift(1).to_numpy()[sl].astype(bool)
        self.cap = m.shift(2).to_numpy()[sl]
        self.pe = pe.shift(2).to_numpy()[sl]
        self.liq = (p*v/1000).rolling(6).median().shift(2).to_numpy()[sl]
        self.valuation = np.isfinite(self.pe)
        self.allowed = (m.notna() & v.notna()).shift(2).to_numpy()[sl].astype(bool)

    def signal(self, length=12, skip=1):
        p = self.frame[0]
        # При L=12, S=1 и доходности за t используем закрытия t−13 и t−2.
        strength = (p.shift(skip+1) / p.shift(length+1) - 1).to_numpy()[self.sl]
        contiguous = p.rolling(length-skip+1).min().shift(skip+1).notna().to_numpy()[self.sl]
        return strength, self.allowed & contiguous & np.isfinite(strength)


def ordered(signal, mask):
    """Ранг 0 соответствует лучшей бумаге. Устойчивое разрешение совпадений по имени."""
    x = np.where(mask, -signal, np.inf)
    order = np.argsort(x,axis=1,kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:,None],order] = np.arange(order.shape[1])
    return rank,mask.sum(axis=1)[:,None]


def choose(rank,n,q):
    # Первые ceil(q*N), включая возможный неполный квантиль.
    return rank < np.ceil(n*q-1e-10)


def bucket(rank,n,group):
    # Пять непересекающихся квинтилей.
    return choose(rank,n,group/5) & ~choose(rank,n,(group-1)/5)


def weights(selected,base=None,limit=None):
    raw = selected.astype(float) if base is None else np.where(selected,base,0.)
    assert np.isfinite(raw).all() and (raw>=0).all()
    total = raw.sum(axis=1,keepdims=True)
    w = np.divide(raw,total,out=np.zeros_like(raw),where=total>0)
    # Лимит применяем только к исходным равным весам, остаток остаётся в деньгах.
    if limit is not None:
        assert base is None
        w = np.minimum(w,limit)
    return w


def band(rank,n):
    inside, keep = choose(rank,n,.2),choose(rank,n,.4)
    for i in range(1,len(n)):
        inside[i] |= (inside[i-1] & keep[i])
    return inside


def simulate(w,ret,freq=1):
    """Независимые веса на каждую дату пересмотра. Без пересмотра портфель дрейфует."""
    assert w.shape==ret.shape and np.isfinite(w).all() and np.isfinite(ret).all()
    assert w.min()>=0 and w.sum(axis=1).max() < 1+1e-10
    dates,width = w.shape
    at_open = np.empty_like(w)
    pretrade = np.zeros_like(w)
    gross = np.zeros(dates)
    # Доли на входе в t после торговли. Денежная часть не приносит процента.
    if freq==1:
        at_open[:] = w
        gross[:] = np.sum(w*ret,axis=1)
        pretrade[1:] = (w[:-1]*(1+ret[:-1]))/(1+gross[:-1,None])
    else:
        for i in range(dates):
            at_open[i] = w[i] if i%freq==0 else pretrade[i]
            gross[i] = at_open[i] @ ret[i]
            if i+1<dates:
                pretrade[i+1] = at_open[i]*(1+ret[i])/(1+gross[i])
    assert (gross > -1).all()
    change = at_open-pretrade
    traded = np.abs(change).sum(axis=1)
    if freq>1: assert np.max(traded[np.arange(dates)%freq!=0])==0
    return dict(pre=pretrade,w=at_open,delta=change,g=gross,traded=traded)


def net(run,bps=25):
    # Пропорциональная оценка издержек на каждую сторону в долях начального NAV.
    # При покупке с нуля на весь капитал списывается bps/10000, не удвоенная ставка.
    return run["g"]-run["traded"]*bps/1e4


def sharpe(r):
    s=r.std(ddof=1)
    return np.sqrt(12)*r.mean()/s if s>1e-12 else np.nan


def measure(r):
    wealth=np.r_[1.,np.cumprod(1+r)]
    return dict(cagr=wealth[-1]**(12/len(r))-1,annual_mean=12*r.mean(),
                vol=np.sqrt(12)*r.std(ddof=1),sr0=sharpe(r),
                drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),
                wealth=wealth[-1])
