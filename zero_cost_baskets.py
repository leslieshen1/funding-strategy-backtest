"""Fixed BTC/ETH ratio vs top-20 baskets, at cost coefficient 0.5 and 0 -> results/ZERO_COST_BASKETS.csv"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, beat_hold as H
N = H.N
def topeq(top):
    def f(d):
        v = H.vol30.loc[d].values; rk = np.argsort(-np.nan_to_num(v, nan=-1)); f30 = H.D.loc[d - pd.Timedelta(days=30):d - pd.Timedelta(days=1)].mean().values
        sel = [i for i in rk[:top] if f30[i] > 0]; w = np.zeros(N)
        if sel: w[sel] = 1 / len(sel)
        return w
    return f
rows = []
for cs in [0.5, 0.0]:
    for nm, fn, fq in [('BTC 75/ETH 25', H.fixed(0.75), 'QS'), ('BTC 100%', H.fixed(1.0), 'QS'), ('前20等权，只持30天为正', topeq(20), 'W-MON'), ('前20挑最稳3个，季度重选', H.stable(20, 365, 3, 'sharpe', 0.0), 'QS')]:
        r, _ = H.sim(fn, fq, cs=cs); rows.append(dict(cost=cs, case=nm, IS=round(r['IS'] * 100, 2), OOS=round(r['OOS'] * 100, 2))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/ZERO_COST_BASKETS.csv', index=False)
