"""Positive-funding leg, daily, per PROTOCOL.md section 3 (2-year panel, time-varying capacity and cost).
Long spot + short equal-qty perp. Forecast = 30-day forward annualised funding; models (a) rolling linear, (b) linear + premium, (c) GBDT,
all refit monthly on the trailing 365 days of matured targets. Model chosen on 2024-11..2025-10 only."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from npml import GBDT, Ridge
Z = np.load(H / 'data' / 'panel.npz', allow_pickle=True); COINS = list(Z['coins']); S0 = pd.Timestamp(str(Z['start']))
T, N = Z['sc'].shape; idx_h = pd.date_range(S0, periods=T, freq='h')
def daily(a, how='sum'):
    df = pd.DataFrame(a, index=idx_h, columns=COINS); g = df.resample('D')
    return g.sum(min_count=1) if how == 'sum' else (g.last() if how == 'last' else g.mean())
# funding history: panel events only (the older 2023-01..2025-06 archive splice is disabled: dA is empty), daily sums
# daily settled funding from the panel (datapack funding.parquet, settlement-time accounting)
evd = daily(np.where(Z['ivh'] > 0, Z['ev'], np.nan))
dA = evd.iloc[:0]
D = pd.concat([dA, evd]).reindex(columns=COINS); D = D[~D.index.duplicated(keep='last')].sort_index()
D = D.reindex(pd.date_range(D.index[0], pd.Timestamp('2026-10-31', tz='UTC'), freq='D'))
DAYS = D.index
def onD(df): return df.reindex(DAYS)
advs = onD(daily(Z['sq']).rolling(7, min_periods=3).mean().shift(1)); advf = onD(daily(Z['fq']).rolling(7, min_periods=3).mean().shift(1))
oi = onD(daily(Z['oih'], 'last').shift(1)); px = onD(daily(Z['fc'], 'last'))
ret = np.log(px / px.shift(1)); sig = ret.rolling(30, min_periods=10).std().shift(1)
prem1 = onD(daily(Z['prem'], 'mean').shift(1)) * 3 * 365; prem7 = prem1.rolling(7, min_periods=5).mean()
hs_s, hs_f = Z['hs_s'], Z['hs_f']
A = 365
def m(w): return D.rolling(w, min_periods=max(1, int(w * .8))).mean().shift(1) * A
FEAT = {'f1': m(1), 'f3': m(3), 'f7': m(7), 'f14': m(14), 'f30': m(30), 'pos30': (D > 0).rolling(30, min_periods=24).mean().shift(1),
        'sd30': D.rolling(30, min_periods=24).std().shift(1) * A, 'prem1': prem1, 'prem7': prem7}
mk = FEAT['f7'].median(1); FEAT['mkt7'] = pd.DataFrame(np.repeat(mk.values[:, None], N, 1), index=DAYS, columns=COINS)
mk30 = FEAT['f30'].median(1); FEAT['mkt30'] = pd.DataFrame(np.repeat(mk30.values[:, None], N, 1), index=DAYS, columns=COINS)
HZ = 30; Yf = D[::-1].rolling(HZ, min_periods=HZ).mean()[::-1] * A
SETS = {'a': ['f7', 'f30'], 'b': ['f7', 'f30', 'prem1', 'prem7'], 'c': list(FEAT)}
def forecast(model, start='2024-11-01', end='2026-11-01'):
    names = SETS[model]; out = pd.DataFrame(np.nan, index=DAYS, columns=COINS)
    for M in pd.date_range(start, end, freq='MS', tz='UTC'):
        tr = (DAYS >= M - pd.Timedelta(days=365)) & (DAYS < M - pd.Timedelta(days=HZ))
        X = np.stack([FEAT[k].loc[tr].values.ravel() for k in names], 1); y = Yf.loc[tr].values.ravel()
        ok = np.isfinite(y) & np.isfinite(X[:, 0]) & np.isfinite(X[:, 1]); X, y = X[ok], np.clip(y[ok], -1, 1)
        if model in 'ab':
            Xi = X.copy(); Xi[~np.isfinite(Xi)] = 0
            b = np.linalg.lstsq(np.c_[np.ones(len(y)), Xi], y, rcond=None)[0]
        else:
            if len(y) > 60000: ix = np.random.default_rng(M.month).choice(len(y), 60000, replace=False); X, y = X[ix], y[ix]
            g = GBDT(n=150, lr=0.05, depth=3, min_leaf=300).fit(X, y)
        te = (DAYS >= M) & (DAYS < M + pd.offsets.MonthBegin(1))
        Xt = np.stack([FEAT[k].loc[te].values.ravel() for k in names], 1)
        if model in 'ab':
            Xt2 = Xt.copy(); Xt2[~np.isfinite(Xt2)] = 0; p = b[0] + Xt2 @ b[1:]
        else: p = g.predict(Xt)
        p[~np.isfinite(Xt[:, 0]) | ~np.isfinite(Xt[:, 1])] = np.nan
        out.loc[te] = p.reshape(te.sum(), N)
    return out

def cost(n, d, Ys=1.0, Yf_=0.46, cm=1.0):
    n = np.maximum(n, 0); a_s = np.maximum(np.nan_to_num(advs.loc[d].values), 1); a_f = np.maximum(np.nan_to_num(advf.loc[d].values), 1)
    s = np.nan_to_num(sig.loc[d].values, nan=0.05)
    # orders are worked in 24 hourly slices (same convention as the negative leg / RC2): impact per unit = Y*sigma*sqrt((n/24)/ADV)
    return cm * (n * (0.00025 + 0.00017 + hs_s + hs_f) + Ys * s * n * np.sqrt(n / 24 / a_s) + Yf_ * s * n * np.sqrt(n / 24 / a_f))

def run(Fc, budget_usdt, lev=3.0, buffer=0.25, k=0.1, oi_cap=0.025, adv_cap=0.05, build=0.02, cm=1.0, Ys=1.0, start='2024-11-01', end='2026-11-01', bf=0.03):
    occ = 1 + (1 / lev) * (1 + buffer)
    days = DAYS[(DAYS >= pd.Timestamp(start, tz='UTC')) & (DAYS < pd.Timestamp(end, tz='UTC'))]
    Nn = np.zeros(N); rows = []
    for d in days:
        bud = max(0.0, float(budget_usdt.loc[d]) if hasattr(budget_usdt, 'loc') else budget_usdt) / occ
        F = Fc.loc[d].values; rate = D.loc[d].values; known = np.isfinite(rate)
        okc = np.isfinite(F) & np.isfinite(advs.loc[d].values) & np.isfinite(advf.loc[d].values) & (advs.loc[d].values > 0)
        cap = np.minimum(oi_cap * np.nan_to_num(oi.loc[d].values), adv_cap * np.minimum(np.nan_to_num(advs.loc[d].values), np.nan_to_num(advf.loc[d].values)))
        kk = k * 0.01 * 1095 / np.where(oi.loc[d].values > 0, oi.loc[d].values, np.inf)
        size = np.where(okc, np.minimum(cap, np.maximum(0, F / np.maximum(2 * kk, 1e-12))), 0.0)
        v = (F - kk * size) * HZ / 365
        sl = np.minimum(size, build * np.minimum(np.nan_to_num(advs.loc[d].values), np.nan_to_num(advf.loc[d].values)))
        per = np.where(sl > 0, cost(sl, d, Ys=Ys, cm=cm) / np.maximum(sl, 1), 0.0)
        keep = np.minimum(Nn, size); tgt = np.zeros(N); room = bud
        pcs = [(v[i], i, keep[i]) for i in np.nonzero(keep > 0)[0]] + [(v[i] - 2 * per[i], i, size[i] - keep[i]) for i in np.nonzero(size - keep > 1e4)[0]]
        for val, i, amt in sorted(pcs, key=lambda z: -z[0]):
            if val <= 0 or room <= 1e4: continue
            a = min(amt, room); tgt[i] += a; room -= a
        tgt = np.where((np.abs(tgt - Nn) < 0.2 * np.maximum(Nn, 1)) & (Nn > 0) & (tgt > 0), Nn, tgt)
        lim = build * np.minimum(np.nan_to_num(advs.loc[d].values), np.nan_to_num(advf.loc[d].values)); tgt = Nn + np.clip(tgt - Nn, -np.maximum(lim, Nn * (~okc)), lim)
        if tgt.sum() > bud and tgt.sum() > 0: tgt *= bud / tgt.sum()
        c = float(cost(np.abs(tgt - Nn), d, Ys=Ys, cm=cm).sum()); Nn = tgt
        fund = float(np.nansum(Nn * np.where(known, rate, 0.0))); own = -float(np.sum(kk * Nn * Nn) / 365)
        idle = max(0.0, (float(budget_usdt.loc[d]) if hasattr(budget_usdt, 'loc') else budget_usdt) - Nn.sum() * occ)
        rows.append(dict(day=d, fund=fund, own=own, cost=-c, net=fund + own - c, ntl=Nn.sum(), coins=int((Nn > 0).sum()), btceth=float(Nn[[COINS.index('BTCUSDT'), COINS.index('ETHUSDT')]].sum()), idle_bf=idle * bf / 365))
    return pd.DataFrame(rows).set_index('day')

def benchmark(start='2024-11-01', end='2026-11-01', ntl=1e7):
    """BTC/ETH 50/50, 1x hedge, held throughout; per-notional annualised yield after one entry and one exit."""
    days = DAYS[(DAYS >= pd.Timestamp(start, tz='UTC')) & (DAYS < pd.Timestamp(end, tz='UTC'))]
    b = [COINS.index('BTCUSDT'), COINS.index('ETHUSDT')]; r = D.loc[days].iloc[:, b].mean(1).fillna(0)
    c0 = cost(np.where(np.isin(np.arange(N), b), ntl / 2, 0), days[0]).sum() + cost(np.where(np.isin(np.arange(N), b), ntl / 2, 0), days[-1]).sum()
    return float((r.sum() * ntl - c0) / ntl * 365 / len(days)), r
