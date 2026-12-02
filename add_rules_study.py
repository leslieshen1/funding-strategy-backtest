"""How should the negative leg add to a position? (Leslie 12-02: 'once the position is at the right size, why add when funding narrows?')
Main income model (data/inc_gbdt.npy), report capacity (OI 5% / 24h vol 5% / hourly POV 3%), all other rules as in the report.
Modes: RC2 guard (never add after any narrowing, OI-drop guard), no guard, narrowing tolerance, stricter income hurdle for adds,
and target sizing: target = capacity x min(1, predicted income / (k x cost)) or x min(1, -r8 / x), with or without trimming down
to a shrinking target. Stress: cost x1.5 and own-impact k=4 for every mode. Writes results/ADD_RULES.csv."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0; o2 = h + (G.END - G.OOS0) // 2
modes = [('RC2 加仓保护', dict()), ('不设保护', dict(add_rules=False))]
modes += [(f'收窄容忍 {int(x*100)}%', dict(add_mode=f'tol:{x}')) for x in (0.1, 0.25, 0.5)]
modes += [(f'加仓门槛 {m} 倍成本', dict(add_mode=f'hurdle:{m}')) for m in (2.5, 3, 4)]
modes += [(f'目标按预测收入 k={k}{"，超出就减" if r else ""}', dict(add_mode=f'size_inc:{k}' + (':r' if r else ''))) for k in (3, 4, 6) for r in (False, True)]
modes += [(f'目标按资金费深度 {x*100:.1f}%{"，超出就减" if r else ""}', dict(add_mode=f'size_r8:{x}' + (':r' if r else ''))) for x in (0.003, 0.005, 0.01) for r in (False, True)]
rows = []
for nm, kw in modes:
    row = dict(mode=nm, cfg=json.dumps(kw))
    for sn, sk in [('', {}), ('stress_', dict(cost_mult=1.5, k=4.0))]:
        r = G.run(inc, **kw, **sk); c = r['cum']
        row.update({sn + 'IS': round(c[h - 1] / 1e4), sn + 'OOS': round((c[-1] - c[h - 1]) / 1e4)})
        if not sn:
            row.update(OOS_h1=round((c[o2 - 1] - c[h - 1]) / 1e4), OOS_h2=round((c[-1] - c[o2 - 1]) / 1e4), avg_ntl=round(r['avg_ntl'] / 1e4), cost=round(r['cost'] / 1e4),
                       maxdd=round((c - np.maximum.accumulate(c)).min() / 1e4), episodes=r['episodes'], win=round(r['win'], 2),
                       ret_on_ntl=round((c[-1] / 1e4) / (r['avg_ntl'] / 1e4) / 2 * 100, 1))
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv('results/ADD_RULES.csv', index=False)
