"""Positive leg 'best version' search under the 12-01 rules (proceeds usable, conditional borrowing up to 2x at 8%).
Part A, 2-year panel with full costs: BTC weight (100 / 75 / 50%) x ETH leg as ETH or WBETH x leverage off / on x idle yield 3% / 4% (RWUSD).
Part B, 2020-09..2026-10 funding only: BTC weight x leverage, by calendar year (out-of-sample check for weight and leverage).
Writes results/POS_BEST_panel.csv and results/POS_BEST_history.csv."""
import glob, itertools, os, sys, zipfile, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); coll = pd.Series(1e12, index=days)
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
negm = __import__('budget').prev(__import__('budget').neg_daily(z['cum'], z['ntl'])[1]); E.B = (2e7 + negm).rename('budget')
f30 = {w: E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([w, 1 - w]).sum(1) for w in (1.0, 0.75, 0.5)}
rows = []
for w, st, L, bf in itertools.product([1.0, 0.75, 0.5], [False, 'wbeth'], [1.0, 2.0], [0.03, 0.04]):
    if w == 1.0 and st: continue
    mon = f30[w].where(f30[w].index.weekday == 0).ffill()
    lw = (lambda d, mon=mon: bool(mon.get(d, -1) > 0.08 + 0.03)) if L > 1 else None
    o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=w, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=st,
              lev=3.0, buffer=0.25, coll=coll, bf=bf, borrow_lev=L, borrow_rate=0.08, lev_when=lw)
    s = E.summ(o); rows.append(dict(btc=w, eth_leg='WBETH' if st else 'ETH', L=L, idle=bf, IS=round(s['IS'] * 100, 2), OOS=round(s['OOS'] * 100, 2), worst30=round(s['worst30'] * 100, 2)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/POS_BEST_panel.csv', index=False)
FR = os.environ.get('FUNDING_ZIPS', 'data/funding_btceth')
def load(s):
    L_ = []
    for f in sorted(glob.glob(f'{FR}/{s}-fundingRate-*.zip')):
        zf = zipfile.ZipFile(f); d = pd.read_csv(zf.open(zf.namelist()[0]), header=None); L_.append(d[pd.to_numeric(d[0], errors='coerce').notna()])
    d = pd.concat(L_); t = pd.to_datetime(d[0].astype('int64'), unit='ms'); r = pd.Series(d[2].astype(float).values, index=t)
    return r[~r.index.duplicated()].resample('D').sum()
fb, fe = load('BTCUSDT').loc['2020-09-01':'2026-10-31'], load('ETHUSDT').loc['2020-09-01':'2026-10-31']
mon_ = fb.index.weekday == 0; rows = []
for w, L in itertools.product([1.0, 0.75, 0.5], [1.0, 2.0]):
    pb = pd.Series(np.where(mon_, (fb.rolling(30).mean().shift(1) > 0), np.nan), index=fb.index).ffill().fillna(0).astype(bool)
    pe = pd.Series(np.where(mon_, (fe.rolling(30).mean().shift(1) > 0), np.nan), index=fb.index).ffill().fillna(0).astype(bool)
    wb = np.where(pb, w, 0.0); we = np.where(pe, 1 - w, 0.0); tot = wb + we
    wb, we = np.where(tot > 0, wb / np.where(tot > 0, tot, 1), 0), np.where(tot > 0, we / np.where(tot > 0, tot, 1), 0)
    mix = wb * fb + we * fe; f30m = (w * fb + (1 - w) * fe).rolling(30).mean().shift(1) * 365; f7m = (w * fb + (1 - w) * fe).rolling(7).mean().shift(1) * 365
    lev = pd.Series(np.where(mon_, f30m > 0.11, np.nan), index=fb.index).ffill().fillna(0).astype(bool) & ~(f7m < 0.08)
    lev = np.where(lev & (tot > 0), L, 1.0)
    d = lev * mix - (lev - 1) * 0.08 / 365 + np.where(tot > 0, 0, 0.03 / 365) - np.abs(np.diff(np.r_[0, lev * (tot > 0)])) * 0.001
    d = pd.Series(np.asarray(d, float), index=fb.index); yr = d.groupby(d.index.year).sum() * 365 / d.groupby(d.index.year).count() * 100
    rows.append(dict(btc=w, L=L, **{str(k): round(v, 2) for k, v in yr.items() if k >= 2021}, avg=round(d.loc['2021':].mean() * 36500, 2), worst30=round(d.rolling(30).sum().min() * 100, 2)))
H = pd.DataFrame(rows); H.to_csv('results/POS_BEST_history.csv', index=False); print(H.to_string(index=False))
