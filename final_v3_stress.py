"""Stress check: does removing the add-on guard (N1) still beat the report rules (N0) under worse cost / own-impact assumptions? -> stdout."""
import sys, numpy as np
sys.path.insert(0, '.')
import neg2y as G
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0; o2 = h + (G.END - G.OOS0) // 2
print('压力测试：加仓保护去掉（N1）是否在更差的成本假设下仍好于报告版（N0）。单位万，样本内 / 样本外 / 样本外前半 / 样本外后半')
for nm, kw in [('成本×1.5', dict(cost_mult=1.5)), ('自身影响 k=4', dict(k=4.0)), ('成本×1.5 且 k=4', dict(cost_mult=1.5, k=4.0)), ('基准', {})]:
    for v, ex in [('N0', {}), ('N1', dict(add_rules=False))]:
        c = G.run(inc, **kw, **ex)['cum']
        print(f"{nm:14s} {v}  IS {c[h-1]/1e4:6.0f}  OOS {(c[-1]-c[h-1])/1e4:6.0f}  OOS前半 {(c[o2-1]-c[h-1])/1e4:6.0f}  OOS后半 {(c[-1]-c[o2-1])/1e4:6.0f}  maxdd {(c-np.maximum.accumulate(c)).min()/1e4:5.0f}", flush=True)
