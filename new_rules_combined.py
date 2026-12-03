"""Combined portfolio under Leslie's 12-01 rule change: borrowing USDT and using coin-sale proceeds are allowed, as long as the borrowed
coins can always be bought back without taking risk (every sold coin stays hedged by its long perp; proceeds stay in liquid assets).
Variants (negative leg unchanged = NEG_gbdt_main):
  base       current main case: positive budget = 20M own USDT minus the USDT the negative leg needs (make_budget.py)
  proceeds   + negative-leg sale proceeds also buy BTC/ETH spot (budget = 20M + daily negative notional); proceeds stay liquid
             (BTC/ETH spot + short perp can be unwound the same day to buy the coins back)
  lev        + conditional USDT borrowing: 2x when the BTC/ETH 30-day funding > borrow rate + 3pp (checked Mondays), else 1x
  both       proceeds + lev
Collateral check (unified account, spot as margin): positive short margin 41.7% of spot, negative 1x long margin = its notional,
collateral = spot (100%) + idle borrowed coins (50%). Reported as the minimum headroom over the two years.
Writes results/NEW_RULES_COMBINED.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
BF = 0.03
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC')
coll = pd.Series(1e12, index=days)
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum()
from budget import neg_daily, prev
_, _close, _ = neg_daily(z['cum'], z['ntl']); negm = prev(_close)                          # previous-day close only
B_base = E.B.copy()
B_proc = (2e7 + negm).rename('budget')
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1)
mon = f30.where(f30.index.weekday == 0).ffill()
rows = []
for name, B, L, rate in [('base', B_base, 1.0, 0.0), ('proceeds', B_proc, 1.0, 0.0),
                         ('lev 2x @5%', B_base, 2.0, 0.05), ('lev 2x @8%', B_base, 2.0, 0.08),
                         ('both @5%', B_proc, 2.0, 0.05), ('both @8%', B_proc, 2.0, 0.08)]:
    E.B = B
    lw = (lambda d, r=rate: bool(mon.get(d, -1) > r + 0.03)) if L > 1 else None
    o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False,
              lev=3.0, buffer=0.25, coll=coll, bf=BF, borrow_lev=L, borrow_rate=rate, lev_when=lw)
    df = pd.DataFrame({'neg': neg, 'negm': negm}).join(o, how='inner')
    df['usdt_out'] = (2e7 - df.budget).clip(lower=0) * BF / 365            # own USDT not handed to the positive leg (base case only)
    loan = (df.ntl - df.budget).clip(lower=0)                                # borrowed USDT is a liability (and needs 10% maintenance)
    need = df.ntl / 3 * 1.25 + df.negm + 0.1 * loan; have = df.ntl + 0.5 * (2e7 - df.negm).clip(lower=0) + (df.budget - df.ntl).clip(lower=0) + (2e7 - df.budget).clip(lower=0) - loan
    r = dict(case=name)
    for per, a, b in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31'), ('2Y', '2024-11-01', '2026-10-31')]:
        x = df.loc[a:b]; k = 365 / len(x) / 4e7
        r[per] = round((x.neg.sum() + x.total.sum() + x.usdt_out.sum()) * k * 100, 2)
    r['avg_spot_wan'] = round(df.ntl.loc['2024-11-01':].mean() / 1e4); r['peak_spot_wan'] = round(df.ntl.max() / 1e4)
    r['borrow_cost_wan_2y'] = round(-df.borrow.sum() / 1e4, 1); r['min_collateral_headroom_wan'] = round((have - need).loc['2024-11-01':].min() / 1e4)
    rows.append(r); print(r, flush=True)
E.B = B_base
pd.DataFrame(rows).to_csv('results/NEW_RULES_COMBINED.csv', index=False)
