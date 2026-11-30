import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
import deep_posswitch as S, explore as E
days = pd.date_range('2024-11-01', periods=730, freq='D', tz='UTC'); h = 365; rows = []
base_cfgs = [('持有 BTC/ETH 各半', dict(hurdle=1e9)), ('持有 BTC/ETH，按7天费率分配', dict(hurdle=1e9, core='dyn', cw=7)), ('持有 BTC/ETH，按30天费率分配', dict(hurdle=1e9, core='dyn', cw=30)),
             ('换仓 w7 H30 门槛1 单币10% 每周 前50', dict(w=7, H=30, hurdle=1.0, wmax=0.1, freq='W-MON', top=50)),
             ('换仓 w14 H30 门槛1 单币20% 每周 前20', dict(w=14, H=30, hurdle=1.0, wmax=0.2, freq='W-MON', top=20)),
             ('换仓 w30 H30 门槛1 单币10% 每周 前50', dict(w=30, H=30, hurdle=1.0, wmax=0.1, freq='W-MON', top=50)),
             ('换仓 w7 H14 门槛1 单币10% 每天 前50', dict(w=7, H=14, hurdle=1.0, wmax=0.1, freq='D', top=50)),
             ('换仓 w30 H60 门槛1.5 单币20% 每周 前20 + 动态核心', dict(w=30, H=60, hurdle=1.5, wmax=0.2, freq='W-MON', top=20, core='dyn', cw=30))]
for cs in [0.5, 0.25, 0.1, 0.0]:
    for nm, kw in base_cfgs:
        dly, alt = S.run(cs=cs, **kw); bud = E.B.reindex(days[:len(dly)]).values
        IS = dly[:h].sum() / bud[:h].mean(); OOS = dly[h:].sum() / bud[h:].mean() * 365 / (len(dly) - h)
        rows.append(dict(cost=cs, case=nm, IS=IS, OOS=OOS, alt=alt)); print(f'成本系数 {cs:4.2f} | {nm:38s} 样本内 {IS*100:5.2f}% 样本外 {OOS*100:5.2f}% 期末小币 {alt*100:3.0f}%', flush=True)
pd.DataFrame(rows).to_csv('results/DEEP_LOWCOST.csv', index=False)
