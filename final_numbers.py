"""Final combined numbers, positive leg per Leslie 11-30: no USDT borrowing; BTC 75% / ETH 25% (no WBETH); short perp 3x;
spot is posted as futures margin (unified account): the short perp is margined by its own spot BTC/ETH (Binance PM collateral
rate 100% up to $30M BTC / $10M ETH), so no extra collateral is needed; hold while BTC/ETH 30-day funding > 0 (weekly).
The USDT budget comes from make_budget.py (negative margin posted from idle borrowed coins first)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
BF = 0.03
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum(); negmax = pd.Series(z['ntl'], index=hrs).resample('D').max()
coll = pd.Series(1e12, index=pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'))   # own spot covers the short-perp margin
o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False, lev=3.0, buffer=0.25, coll=coll, bf=BF)
o.to_csv('results/FINAL_POS_DAILY.csv')
df = pd.DataFrame({'neg': neg}).join(o, how='inner'); df['pos_x'] = df.total - df.budget * BF / 365; rows = []
for per, a, b in [('样本内', '2024-11-01', '2025-10-31'), ('样本外', '2025-11-01', '2026-10-31'), ('两年', '2024-11-01', '2026-10-31')]:
    x = df.loc[a:b]; n = len(x); base = 2e7 * BF / 365 * n; tot = base + x.neg.sum() + x.pos_x.sum(); k = 365 / n / 4e7; h = n // 2
    f = lambda y: (2e7 * BF / 365 * len(y) + y.neg.sum() + y.pos_x.sum()) * 365 / len(y) / 4e7
    rows.append(dict(period=per, total=round(tot / 1e4), ann=round(tot * k * 100, 1), base=round(base * k * 100, 1), neg=round(x.neg.sum() * k * 100, 1), pos_x=round(x.pos_x.sum() * k * 100, 2),
                     pos_budget=round(x.total.sum() / x.budget.mean() * 365 / n * 100, 2), h1=round(f(x.iloc[:h]) * 100, 1), h2=round(f(x.iloc[h:]) * 100, 1)))
R = pd.DataFrame(rows); R.to_csv('results/FINAL_NUMBERS.csv', index=False); print(R.to_string(index=False))
