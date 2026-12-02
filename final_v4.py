"""Combined result with the 12-02 'target sizing' add rule and the best positive version.
Negative: N0 report rules; N3 adds sized to a target = capacity x min(1, predicted income / (6 x cost)), never adds above it,
never trims down to it (exits unchanged). Positive (12-01 rules): budget = own USDT + sale proceeds, BTC 75 / ETH 25 held while
30-day funding > 0 (weekly), borrow to 2x when 30-day funding > 8% + 3pp, idle USDT in RWUSD at 4%; ETH leg as ETH or WBETH.
Denominators 40M and 20M (own USDT). Writes results/FINAL_V4.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G, explore as E
inc = np.load('data/inc_gbdt.npy').astype(float)
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); coll = pd.Series(1e12, index=days)
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1); mon = f30.where(f30.index.weekday == 0).ffill()
rows = []
for nk, kw in [('N0 报告版负向', {}), ('N3 负向按目标加仓（k=6，只加不减）', dict(add_mode='size_inc:6'))]:
    r = G.run(inc, **kw); hrs = pd.date_range('2024-11-01', periods=len(r['cum']), freq='h', tz='UTC')
    neg = pd.Series(np.diff(np.r_[0, r['cum']]), index=hrs).resample('D').sum(); negm = pd.Series(r['ntl'], index=hrs).resample('D').max().reindex(days).fillna(0)
    E.B = (2e7 + negm).rename('budget')
    for pk, st in [('正向 75/25 ETH', False), ('正向 75/25 WBETH', 'wbeth')]:
        o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=st, lev=3.0, buffer=0.25,
                  coll=coll, bf=0.04, borrow_lev=2.0, borrow_rate=0.08, lev_when=lambda d: bool(mon.get(d, -1) > 0.11))
        df = pd.DataFrame({'neg': neg}).join(o, how='inner')
        for per, a, b in [('样本内', '2024-11-01', '2025-10-31'), ('样本外', '2025-11-01', '2026-10-31'), ('两年', '2024-11-01', '2026-10-31')]:
            x = df.loc[a:b]; y = 365 / len(x); ng = x.neg.sum(); pos = (x.trade + x.stake + x.borrow).sum(); idle = x.bf.sum(); tot = ng + pos + idle
            rows.append(dict(negative=nk, positive=pk, period=per, neg_wan=round(ng / 1e4), pos_wan=round(pos / 1e4), idle_wan=round(idle / 1e4), total_wan=round(tot / 1e4),
                             ann_40m=round(tot * y / 4e7 * 100, 1), ann_20m=round(tot * y / 2e7 * 100, 1)))
R = pd.DataFrame(rows); R.to_csv('results/FINAL_V4.csv', index=False); pd.set_option('display.width', 250); print(R.to_string(index=False))
