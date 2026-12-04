"""Price-triggered risk exits for the negative leg (12-04, after the early-December sell-off). Target sizing k=4, everything else unchanged.
Variants: full exit after a drop / rise of X% within H hours (perp close), halve the position on a drop, block new entries and adds after a
large move. Also: what happens after a 15%-in-4h drop on held coins. Hourly closes only -- intra-hour wicks, ADL and liquidations are not
simulated, so this measures the cost of the rule, not the tail it protects against. Prints to stdout (results/CRASH_EXIT.txt)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0
def show(lab, **kw):
    c = G.run(inc, add_mode='size_inc:4', **kw)['cum']; print('%-28s IS %5.0f  OOS %5.0f' % (lab, c[h - 1] / 1e4, (c[-1] - c[h - 1]) / 1e4), flush=True)
print('负向价格类风控规则的回测成本（k=4 目标加仓，单位万）')
show('基准（不加）')
for d, hh in [(0.10, 4), (0.15, 4), (0.20, 4), (0.20, 1), (0.30, 24)]: show(f'跌 {d*100:.0f}% / {hh}h 全部退出', crash_exit=(d, hh))
for d, hh in [(0.20, 4), (0.30, 4), (0.50, 24)]: show(f'涨 {d*100:.0f}% / {hh}h 全部退出', pump_exit=(d, hh))
for d in (0.15, 0.20): show(f'跌 {d*100:.0f}% / 4h 减到一半', crash_trim=(d, 4, 0.5))
for m in (0.15, 0.25): show(f'4h 内动 {m*100:.0f}% 不许新开/加仓', move_filter=(m, 4))
r = G.run(inc, add_mode='size_inc:4', log_from=G.IS0); C = {c: i for i, c in enumerate(G.COINS)}; fc = G.fc1; rows = []
for d in r['tlog']:
    t = d['t']
    for c, q in d['targets'].items():
        n = C[c]; w = fc[max(t - 4, 0):t + 1, n]
        if not len(w) or not np.isfinite(np.nanmax(w)) or not np.isfinite(fc[t, n]): continue
        f4 = fc[min(t + 4, G.T - 1), n]; f24 = fc[min(t + 24, G.T - 1), n]
        rows.append((fc[t, n] / np.nanmax(w) - 1, f4 / fc[t, n] - 1, f24 / fc[t, n] - 1))
D = pd.DataFrame(rows, columns=['dropx', 'fwd4', 'fwd24']); m = D.dropx <= -0.15
print('持仓期间 4 小时内跌超 15%%：%d 个币-小时（%.2f%%）；之后 4 小时中位 %+.1f%%，24 小时中位 %+.1f%%，24 小时后高于当时的比例 %.0f%%' %
      (m.sum(), m.mean() * 100, D.loc[m, 'fwd4'].median() * 100, D.loc[m, 'fwd24'].median() * 100, (D.loc[m, 'fwd24'] > 0).mean() * 100))
