"""Review checks for the 12-03 report (target-sizing negative leg, add_mode size_inc:6):
 1. capacity x target sizing; 2. income model r7 vs GBDT under target sizing; 3. half-year and monthly P&L, drawdown and worst month
 of the recommended combined version (negative N3 + positive 75/25, 2x conditional borrowing at 8%, RWUSD 4%).
Writes results/FINAL_V5_CHECKS.csv and results/FINAL_V5_MONTHLY.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G, explore as E
h = G.OOS0 - G.IS0; inc = {m: np.load(f'data/inc_{m}.npy').astype(float) for m in ('gbdt', 'r7')}
rows = []
for nm, m, kw in [('目标加仓 5/5/3', 'gbdt', {}), ('目标加仓 7.5/10/5', 'gbdt', dict(oi_frac=0.075, vol_frac=0.10, pov=0.05)),
                  ('目标加仓 10/10/5', 'gbdt', dict(oi_frac=0.10, vol_frac=0.10, pov=0.05)), ('目标加仓 5/5/3，r7 模型', 'r7', {}),
                  ('RC2 规则 5/5/3，r7 模型', 'r7', dict(add_mode=None)), ('目标加仓 5/5/3，成本×1.5', 'gbdt', dict(cost_mult=1.5))]:
    kw = dict(dict(add_mode='size_inc:6'), **kw)
    r = G.run(inc[m], **kw); c = r['cum']
    rows.append(dict(case=nm, IS=round(c[h - 1] / 1e4), OOS=round((c[-1] - c[h - 1]) / 1e4), avg_ntl=round(r['avg_ntl'] / 1e4), cost=round(r['cost'] / 1e4),
                     maxdd=round((c - np.maximum.accumulate(c)).min() / 1e4), episodes=r['episodes'])); print(rows[-1], flush=True)
    if nm == '目标加仓 5/5/3': best = r
pd.DataFrame(rows).to_csv('results/FINAL_V5_CHECKS.csv', index=False)
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); coll = pd.Series(1e12, index=days)
hrs = pd.date_range('2024-11-01', periods=len(best['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, best['cum']]), index=hrs).resample('D').sum(); negm = pd.Series(best['ntl'], index=hrs).resample('D').max().reindex(days).fillna(0)
E.B = (2e7 + negm).rename('budget'); f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1); mon = f30.where(f30.index.weekday == 0).ffill()
o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False, lev=3.0, buffer=0.25,
          coll=coll, bf=0.04, borrow_lev=2.0, borrow_rate=0.08, lev_when=lambda d: bool(mon.get(d, -1) > 0.11))
df = pd.DataFrame({'neg': neg}).join(o, how='inner'); df['pos'] = df.trade + df.borrow; df['idle'] = df.bf; df['tot'] = df.neg + df.pos + df.idle
M = df[['neg', 'pos', 'idle', 'tot']].resample('MS').sum() / 1e4; M.index = M.index.strftime('%Y-%m'); M.round(1).to_csv('results/FINAL_V5_MONTHLY.csv')
cum = df.tot.cumsum(); print('daily maxdd 万', round((cum - cum.cummax()).min() / 1e4, 1), 'worst month 万', round(M.tot.min(), 1), M.tot.idxmin(), 'negative months', int((M.tot < 0).sum()))
for nm, a, b in [('IS H1', '2024-11-01', '2025-04-30'), ('IS H2', '2025-05-01', '2025-10-31'), ('OOS H1', '2025-11-01', '2026-04-30'), ('OOS H2', '2026-05-01', '2026-10-31')]:
    x = df.loc[a:b]; print(nm, 'ann 40m %.1f%%' % (x.tot.sum() / 4e7 * 365 / len(x) * 100), 'neg %.1f%%' % (x.neg.sum() / 4e7 * 365 / len(x) * 100))
print(M.tot.round(0).to_dict())
