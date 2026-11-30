"""Event study: top-100 coins (by trailing 30-day perp volume, point in time) whose latest settled funding is extremely positive
(>= +0.10% or +0.20% per 8h). Enter long spot + short perp at the close of the next hour; hold H hours or until the settled 8h rate falls below
an exit level. P&L per unit notional = funding received + basis change (perp-spot) - round-trip cost at the chosen size (fees, half spreads,
sqrt impact on both legs, worked over 24 hourly slices per side). Size capped by 2.5% OI / 5% of the lower leg's daily volume."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
Z = np.load('data/panel.npz', allow_pickle=True); C = list(Z['coins']); T, N = Z['sc'].shape; S0 = pd.Timestamp(str(Z['start']))
sc, fc, sq, fq, oih = (Z[k].astype(float) for k in ['sc', 'fc', 'sq', 'fq', 'oih']); ev = Z['ev'].astype(float); ivh = Z['ivh'].astype(float); r8 = np.nan_to_num(Z['r8'].astype(float))
hs_s, hs_f = Z['hs_s'], Z['hs_f']; cs = np.cumsum(ev, 0)
def trail(x, w):
    c = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(x), 0)]); o = np.zeros_like(x); o[w:] = c[w:T] - c[:T - w]; return o
v24s, v24f = trail(sq, 24), trail(fq, 24); v30 = trail(fq, 720)
ret = np.log(fc / np.roll(fc, 1, 0)); sig = pd.DataFrame(ret).rolling(336, min_periods=48).std().values * np.sqrt(24)
IS0 = int((pd.Timestamp('2024-11-01', tz='UTC') - S0).total_seconds() // 3600); OOS0 = IS0 + 365 * 24; END = OOS0 + 365 * 24
rank = np.zeros((T, N), bool)
for t in range(IS0, END, 24): rk = np.argsort(-np.where(v30[t] > 0, v30[t], -1)); m = np.zeros(N, bool); m[rk[:100]] = True; rank[t:t + 24] = m
def cost_rate(n, t, x):
    adv_s, adv_f = max(v24s[t, n], 1), max(v24f[t, n], 1); s = np.nan_to_num(sig[t, n], nan=0.05)
    one = 0.00025 + 0.00017 + hs_s[n] + hs_f[n] + 1.0 * s * np.sqrt(x / 24 / adv_s) + 0.46 * s * np.sqrt(x / 24 / adv_f)
    return 2 * one
rows = []
for thr in [0.001, 0.002]:
    trig = (r8 > thr) & (np.roll(r8, 1, 0) <= thr) & rank & np.isfinite(fc) & np.isfinite(sc) & (v24s > 0)     # first hour above threshold
    ts, ns = np.nonzero(trig[IS0:END]); ts = ts + IS0
    for t, n in zip(ts, ns):
        e = t + 1
        if e + 1 >= T or not (np.isfinite(fc[e, n]) and np.isfinite(sc[e, n])): continue
        cap = min(0.025 * np.nan_to_num(oih[t, n]), 0.05 * min(v24s[t, n], v24f[t, n]))
        for H in [8, 24, 72, 168]:
            x_end = min(e + H, T - 1)
            for exit_lvl in [None, 0.0001]:
                xe = x_end
                if exit_lvl is not None:
                    below = np.nonzero(r8[e + 1:x_end + 1, n] < exit_lvl)[0]
                    if len(below): xe = e + 1 + below[0]
                fund = cs[xe, n] - cs[e, n]
                b0 = (fc[e, n] - sc[e, n]) / sc[e, n]; b1 = (fc[xe, n] - sc[xe, n]) / sc[xe, n] if np.isfinite(fc[xe, n]) and np.isfinite(sc[xe, n]) else b0
                for size in [1e5, 5e5]:
                    x = min(size, cap)
                    if x < 1e4: continue
                    pnl = fund - (b1 - b0) - cost_rate(n, t, x)            # short perp gains when basis falls
                    rows.append(dict(thr=thr, coin=C[n], t=t, period='IS' if t < OOS0 else 'OOS', H=H, exit='到期' if exit_lvl is None else '费率回落到0.01%', size=size, x=x, cap=cap,
                                     fund=fund, dbasis=-(b1 - b0), cost=cost_rate(n, t, x), pnl=pnl, usd=pnl * x, held=xe - e))
R = pd.DataFrame(rows); R.to_csv('results/EXTREME_POS.csv', index=False)
ev_n = R[(R.H == 8) & (R.exit == '到期') & (R.size == 1e5)].groupby(['thr', 'period']).size()
print('事件数（每次首次冲过门槛，前100币）'); print(ev_n.to_string())
g = R.groupby(['thr', 'period', 'H', 'exit', 'size']).agg(n=('pnl', 'size'), 平均收益bp=('pnl', lambda x: x.mean() * 1e4), 中位bp=('pnl', lambda x: x.median() * 1e4), 胜率=('pnl', lambda x: (x > 0).mean()),
     资金费bp=('fund', lambda x: x.mean() * 1e4), 基差bp=('dbasis', lambda x: x.mean() * 1e4), 成本bp=('cost', lambda x: x.mean() * 1e4), 合计万=('usd', lambda x: x.sum() / 1e4), 平均仓位万=('x', lambda x: x.mean() / 1e4), 持有小时=('held', 'mean'))
pd.set_option('display.width', 250); print(g.round(2).to_string())
