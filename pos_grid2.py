"""Positive leg, second study (12-02) under the 12-01 rules (sale proceeds usable, USDT borrowing allowed).
Part A (2-year panel, full cost model, explore.sim): hold rule x leverage rule.
  hold:   trailing w-day funding (w in 14, 30) above thr (0 or 3% = what idle USDT earns), checked weekly
  lever:  borrow up to maxL (1.5 / 2 / 3) when the trailing s-day (7 / 30) 75/25 funding > rate + hurdle (1 / 3 / 5 pp),
          checked weekly; rate 5% or 8%. Budget = own USDT + negative sale proceeds (new rules).
  Reported: positive return on the unlevered budget, combined 40M annualised, borrow interest.
Part B (2020-09 .. 2026-10, Binance BTC/ETH funding only, no spot data): same rules with daily funding, 0.1% per unit of notional
  traded (round trip ~0.2%), borrow rate fixed 5/8/11% or linked to funding (5% + 0.5 x max(0, f30 - 5%)); idle at 3%.
  Return on own capital by calendar year. The 2-year panel cannot test leverage out of sample (never triggers after 2025-11),
  so B is the out-of-sample check for the leverage rule.
Writes results/POSGRID2_panel.csv and results/POSGRID2_history.csv."""
import glob, itertools, os, sys, zipfile, numpy as np, pandas as pd
sys.path.insert(0, '.')
part = sys.argv[1] if len(sys.argv) > 1 else 'both'
if part in ('panel', 'both'):
    import explore as E
    BF = 0.03; days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); coll = pd.Series(1e12, index=days)
    z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
    neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum()
    negm = __import__('budget').prev(__import__('budget').neg_daily(z['cum'], z['ntl'])[1])
    E.B = (2e7 + negm).rename('budget')
    sig = {s: E.fw[s][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1) for s in (7, 30)}
    mon = {s: v.where(v.index.weekday == 0).ffill() for s, v in sig.items()}
    rows = []
    cfgs = [dict(w=w, thr=t, L=1.0, s=None, hurdle=None, rate=0.0) for w, t in itertools.product([14, 30], [0.0, 0.03])]
    cfgs += [dict(w=w, thr=t, L=L, s=s, hurdle=h, rate=r) for w, t, L, s, h, r in itertools.product([14, 30], [0.0, 0.03], [1.5, 2.0, 3.0], [7, 30], [0.01, 0.03, 0.05], [0.05, 0.08])]
    for c in cfgs:
        lw = (lambda d, c=c: bool(mon[c['s']].get(d, -1) > c['rate'] + c['hurdle'])) if c['L'] > 1 else None
        o = E.sim(uni='btceth', filt=(c['w'], c['thr'], 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False,
                  lev=3.0, buffer=0.25, coll=coll, bf=BF, borrow_lev=c['L'], borrow_rate=c['rate'], lev_when=lw)
        df = pd.DataFrame({'neg': neg}).join(o, how='inner'); r = dict(c)
        for per, a, b in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31')]:
            x = df.loc[a:b]; n = len(x)
            r[per + '_pos'] = round(x.total.sum() / x.budget.mean() * 365 / n * 100, 2)
            r[per + '_combined'] = round((x.neg.sum() + x.total.sum()) * 365 / n / 4e7 * 100, 2)
            r[per + '_interest_wan'] = round(-x.borrow.sum() / 1e4, 1)
        r['worst30_pos'] = round(o.total.rolling(30).sum().min() / o.budget.mean() * 100, 2)
        rows.append(r)
    P = pd.DataFrame(rows); P.to_csv('results/POSGRID2_panel.csv', index=False); print('panel rows', len(P), flush=True)

if part in ('history', 'both'):
    FR = os.environ.get('FUNDING_ZIPS', 'data/funding_btceth')
    def load(s):
        L = []
        for f in sorted(glob.glob(f'{FR}/{s}-fundingRate-*.zip')):
            zf = zipfile.ZipFile(f); d = pd.read_csv(zf.open(zf.namelist()[0]), header=None); L.append(d[pd.to_numeric(d[0], errors='coerce').notna()])
        d = pd.concat(L); t = pd.to_datetime(d[0].astype('int64'), unit='ms'); r = pd.Series(d[2].astype(float).values, index=t)
        return r[~r.index.duplicated()].resample('D').sum()
    f = (0.75 * load('BTCUSDT') + 0.25 * load('ETHUSDT')).loc['2020-09-01':'2026-10-31']
    fw = {w: f.rolling(w).mean().shift(1) * 365 for w in (7, 14, 30)}
    monday = f.index.weekday == 0
    rows = []
    def run(w, thr, L, s, hurdle, rate_mode):
        hold = pd.Series(np.where(monday, fw[w] > thr, np.nan), index=f.index).ffill().fillna(0).astype(bool)
        if rate_mode == 'linked': rate = 0.05 + 0.5 * (fw[30] - 0.05).clip(lower=0)
        else: rate = pd.Series(float(rate_mode), index=f.index)
        if L > 1:
            want = pd.Series(np.where(monday, fw[s] > rate + hurdle, np.nan), index=f.index).ffill().fillna(0).astype(bool)
            want &= ~(fw[7] < rate)                                    # de-lever as soon as 7d funding < borrow rate
            lev = np.where(want, L, 1.0)
        else: lev = np.ones(len(f))
        expo = np.where(hold, lev, 0.0)
        d = expo * f.values - np.where(hold, lev - 1, 0) * rate.values / 365 + np.where(hold, 0, 0.03 / 365)
        d -= np.abs(np.diff(np.r_[0, expo])) * 0.001
        return pd.Series(d, index=f.index)
    combos = [(w, t, 1.0, None, None, 'fixed0') for w, t in itertools.product([14, 30], [0.0, 0.03])]
    combos += list(itertools.product([30], [0.0, 0.03], [1.5, 2.0, 3.0], [7, 30], [0.01, 0.03, 0.05], ['0.05', '0.08', '0.11', 'linked']))
    for w, t, L, s, h, rm in combos:
        d = run(w, t, L, s, h, rm if L > 1 else '0.05'); yr = d.groupby(d.index.year).sum() * 365 / d.groupby(d.index.year).count() * 100
        r = dict(w=w, thr=t, L=L, s=s, hurdle=h, rate=rm if L > 1 else '-', **{str(k): round(v, 2) for k, v in yr.items() if k >= 2021},
                 avg_2021_2026=round(d.loc['2021-01-01':].mean() * 36500, 2), worst30=round(d.rolling(30).sum().min() * 100, 2))
        rows.append(r)
    Hh = pd.DataFrame(rows); Hh.to_csv('results/POSGRID2_history.csv', index=False); print('history rows', len(Hh))
