import sys, json, numpy as np
sys.path.insert(0, '.')
import neg2y as G
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0; rows = []
for nm, kw in [('k=1', {'k': 1.0}), ('k=4', {'k': 4.0}), ('成本×1.5', {'cost_mult': 1.5}), ('成本×0.5', {'cost_mult': 0.5}), ('成本×0.25', {'cost_mult': 0.25}),
               ('持仓量2.5%/参与率1.5%', {'oi_frac': 0.025, 'pov': 0.015}), ('持仓量10%/参与率3%', {'oi_frac': 0.10}), ('持仓量10%/参与率5%', {'oi_frac': 0.10, 'pov': 0.05}),
               ('借币1000万', {'inv': 1e7}), ('不用模型过滤', {'gate': False}), ('门槛1.5倍成本', {'mult': 1.5}), ('门槛3倍成本', {'mult': 3.0})]:
    r = G.run(inc, **kw); rows.append(dict(case=nm, net=r['net'], IS=float(r['cum'][h - 1]), OOS=float(r['cum'][-1] - r['cum'][h - 1]), episodes=r['episodes'], avg_ntl=r['avg_ntl'], maxdd=float((r['cum'] - np.maximum.accumulate(r['cum'])).min())))
    print(nm, {k: round(v / 1e4, 1) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
json.dump(rows, open('results/NEG_scen.json', 'w'))
