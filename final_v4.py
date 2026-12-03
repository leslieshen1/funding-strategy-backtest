"""Combined result of the recommended version and its comparisons (single source of the report's headline numbers, 12-03 rev.).
Negative: N0 report rules; N4 (forward candidate, k=4) and N3 (k=6) adds sized to a target = capacity x min(1, predicted income / (k x cost)), adds only, never trims.
Positive (12-01 rules): budget = own USDT + sale proceeds, both from the previous day's close (no same-day look-ahead);
BTC 75% / 25% ETH-or-WBETH held while 30-day funding > 0 (weekly); borrow to 2x when 30-day funding > 8% + 3pp; idle USDT in RWUSD 4%;
hedge basis P&L and the final unwind of the positive leg included (explore.sim defaults).
Negative leg: model P&L to 2026-10-31; the cost of closing the positions still open at the end is estimated separately (end_unwind).
Per sleeve and period: P&L split, simple annualised return on 40M and on 20M, daily drawdown, worst month, loss months.
Writes results/FINAL_V4.csv and results/FINAL_V4_DAILY.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G, explore as E
from budget import neg_daily, budget_with_proceeds, DAYS
inc = np.load('data/inc_gbdt.npy').astype(float)
coll = pd.Series(1e12, index=DAYS)
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1); mon = f30.where(f30.index.weekday == 0).ffill()
PER = [('样本内', '2024-11-01', '2025-10-31'), ('样本外', '2025-11-01', '2026-10-31'), ('两年', '2024-11-01', '2026-10-31'),
       ('样本内前半', '2024-11-01', '2025-04-30'), ('样本内后半', '2025-05-01', '2025-10-31'), ('样本外前半', '2025-11-01', '2026-04-30'), ('样本外后半', '2026-05-01', '2026-10-31')]
rows, daily = [], {}
for nk, kw in [('N0 报告版负向', {}), ('N4 按目标加仓（k=4，前瞻候选）', dict(add_mode='size_inc:4')), ('N3 按目标加仓（k=6）', dict(add_mode='size_inc:6'))]:
    r = G.run(inc, **kw); neg, close, _ = neg_daily(r['cum'], r['ntl'])
    t_end = G.END - 1
    # cost of closing every negative position at the end (both legs, one slice at the last hour's volume)
    unwind = 0.0
    rr = G.run(inc, **kw, log_from=t_end)
    last = rr['tlog'][-1]
    for c, q in last['targets'].items():
        n = G.COINS.index(c); x = q * last['marks'][c]; unwind += G.leg_cost(x, n, t_end, True) + G.leg_cost(x, n, t_end, False)
    E.B = budget_with_proceeds(close)
    for pk, st in [('正向 75/25 ETH', False), ('正向 75/25 WBETH', 'wbeth')]:
        o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=st, lev=3.0, buffer=0.25,
                  coll=coll, bf=0.04, borrow_lev=2.0, borrow_rate=0.08, lev_when=lambda d: bool(mon.get(d, -1) > 0.11))
        df = pd.DataFrame({'neg': neg}).join(o, how='inner').loc['2024-11-01':]
        df['pos'] = df.trade + df.stake + df.borrow; df['idle'] = df.bf; df['tot'] = df.neg + df.pos + df.idle
        daily[f'{nk} | {pk}'] = df.tot
        for per, a, b in PER:
            x = df.loc[a:b]; y = 365 / len(x); cum = x.tot.cumsum(); M = x.tot.resample('MS').sum()
            rows.append(dict(negative=nk, positive=pk, period=per, days=len(x), neg_wan=round(x.neg.sum() / 1e4, 2), pos_wan=round(x.pos.sum() / 1e4, 2),
                             idle_wan=round(x.idle.sum() / 1e4, 2), total_wan=round(x.tot.sum() / 1e4, 2), ann_40m=round(x.tot.sum() * y / 4e7 * 100, 2),
                             ann_20m=round(x.tot.sum() * y / 2e7 * 100, 2), maxdd_daily_wan=round((cum - cum.cummax().clip(lower=0)).min() / 1e4, 2),
                             worst_month_wan=round(M.min() / 1e4, 2) if len(M) else None, loss_months=int((M < 0).sum()),
                             neg_end_unwind_wan=round(unwind / 1e4, 2) if per == '两年' else None))
R = pd.DataFrame(rows); R.to_csv('results/FINAL_V4.csv', index=False)
pd.DataFrame(daily).round(2).to_csv('results/FINAL_V4_DAILY.csv')
pd.set_option('display.width', 260); print(R[R.period.isin(['样本内', '样本外', '两年'])].to_string(index=False))
