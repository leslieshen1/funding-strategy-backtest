"""Selection-bias check for target sizing (12-03). Grid k in {2,3,4,6,8,12} (target = capacity x min(1, predicted income / (k x cost)),
adds only) plus the RC2 guard and no guard. (1) pick by in-sample only; (2) monthly walk-forward: each month use the k with the best
trailing 90/180/365-day P&L, out-of-sample 2025-11..2026-10 only. Also the share of hours the target binds (position stops below capacity).
Writes results/ADD_SIZING_WF.txt via stdout."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G
from wf import walk_forward
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0
R = []
for nm, kw in [('RC2', {}), ('no guard', dict(add_rules=False))] + [(f'k={k}', dict(add_mode=f'size_inc:{k}')) for k in (2, 3, 4, 6, 8, 12)]:
    r = G.run(inc, **kw); c = r['cum']
    R.append(dict(cfg={'name': nm}, IS=float(c[h - 1]), OOS=float(c[-1] - c[h - 1]), daily=r['daily'].tolist()))
    print(f"{nm:9s} IS {c[h-1]/1e4:6.0f}  OOS {(c[-1]-c[h-1])/1e4:6.0f}  avg {r['avg_ntl']/1e4:4.0f}  cost {r['cost']/1e4:5.0f}  maxdd {(c-np.maximum.accumulate(c)).min()/1e4:4.0f}", flush=True)
best_is = max(R, key=lambda x: x['IS']); print('pick by IS only:', best_is['cfg']['name'], 'OOS %.0f万' % (best_is['OOS'] / 1e4))
S = [x for x in R if x['cfg']['name'].startswith('k=')]
for look in (90, 180, 365):
    p, picks = walk_forward(S, '2024-11-01', look)
    print('walk-forward over k, look %dd: OOS %.0f万, picks %s' % (look, p / 1e4, sorted(set(json.loads(q)['name'] for q in picks))))
