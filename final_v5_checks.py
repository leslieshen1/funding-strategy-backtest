"""Review checks for the 12-03 report (target-sizing negative leg, add_mode size_inc:6):
 1. capacity x target sizing; 2. income model r7 vs GBDT under target sizing; 3. monthly P&L of the four combined sleeves (taken from results/FINAL_V4_DAILY.csv; halves and drawdown are in FINAL_V4.csv).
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
# monthly P&L of both recommended sleeves (from final_v4.py's daily ledger)
Dd = pd.read_csv('results/FINAL_V4_DAILY.csv', index_col=0, parse_dates=True)
M = (Dd.resample('MS').sum() / 1e4).round(2); M.index = M.index.strftime('%Y-%m'); M.to_csv('results/FINAL_V5_MONTHLY.csv'); print(M.to_string())
