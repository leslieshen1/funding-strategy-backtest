"""Positive leg with borrowed USDT (Leslie 12-01: 'keep buying spot, spot is the margin, even add leverage').
Spot BTC 75 / ETH 25 is its own futures margin (PM); extra spot is bought with USDT borrowed in the unified account at a fixed annual rate.
L = total spot / own USDT budget. Rules: 'always' (L every day) or 'conditional' (checked every Monday 00 UTC: L only if the BTC/ETH
trailing 30-day funding is above borrow rate + hurdle, otherwise 1x). Same costs as final_numbers.py; idle own USDT earns BFUSD 3%.
Combined = negative leg (NEG_gbdt_main) + positive + BFUSD on USDT not used by the positive leg, on the 40M base.
Writes results/POSITIVE_LEVERAGE.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
BF = 0.03
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC')
coll = pd.Series(1e12, index=days)
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum()
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1)          # trailing 30d funding, annualised, known before the day
def weekly(rate, hurdle):
    mon = f30.where(f30.index.weekday == 0).ffill()
    return lambda d: bool(mon.get(d, -1) > rate + hurdle)
rows = []
for L in [1.0, 1.5, 2.0, 3.0]:
    for rate in ([0.05] if L == 1 else [0.05, 0.08, 0.11]):
        for rule in (['-'] if L == 1 else ['always', 'conditional']):
            lw = None if rule in ('-', 'always') else weekly(rate, 0.03)
            o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False,
                      lev=3.0, buffer=0.25, coll=coll, bf=BF, borrow_lev=L, borrow_rate=rate, lev_when=lw)
            df = pd.DataFrame({'neg': neg}).join(o, how='inner'); df['usdt_out'] = (2e7 - df.budget) * BF / 365
            r = dict(L=L, rate=rate, rule=rule)
            for per, a, b in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31')]:
                x = df.loc[a:b]; n = len(x)
                r[per + '_pos_on_own_usdt'] = round(x.total.sum() / x.budget.mean() * 365 / n * 100, 2)
                r[per + '_combined_40m'] = round((x.neg.sum() + x.total.sum() + x.usdt_out.sum()) * 365 / n / 4e7 * 100, 2)
                r[per + '_borrow_cost_wan'] = round(-x.borrow.sum() / 1e4, 1)
                r[per + '_levered_days'] = int((x.ntl > x.budget * 1.05).sum())
            r['worst30_pos'] = round(o.total.rolling(30).sum().min() / o.budget.mean() * 100, 2)
            r['peak_spot_wan'] = round(o.ntl.max() / 1e4)
            rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv('results/POSITIVE_LEVERAGE.csv', index=False)
