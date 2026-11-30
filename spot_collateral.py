"""What changes if spot can be posted as futures margin (Binance Portfolio Margin, unified account).
S0 previous main case: short-perp margin from idle borrowed coins (50% haircut); negative long-perp margin (1x) is own USDT/BFUSD.
S1 positive margin = its own spot BTC/ETH (PM tier: BTC 100% up to $30M, ETH 100% up to $10M) -> needs no extra collateral.
S2 = S1 + negative long-perp margin posted from idle borrowed coins at collateral rate r; USDT only covers the shortfall,
   so the positive leg gets more USDT. Negative P&L itself is unchanged (it is capacity-limited, not capital-limited).
S3 upper bound: negative needs no USDT at all, positive always has the full 20M.
USDT not in spot earns BFUSD 3% in every case. Writes results/SPOT_COLLATERAL.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
BF = 0.03
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum(); negm = pd.Series(z['ntl'], index=hrs).resample('D').max()
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); negm = negm.reindex(days).fillna(0)
B_OLD = (2e7 - negm).clip(lower=0)                                          # old: negative margin all from USDT
def combined(budget, coll):
    E.B = budget
    o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False, lev=3.0, buffer=0.25, coll=coll, bf=BF)
    df = pd.DataFrame({'neg': neg}).join(o, how='inner'); df['usdt_out'] = (2e7 - df.budget) * BF / 365
    r = {}
    for per, a, b in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31'), ('2Y', '2024-11-01', '2026-10-31')]:
        x = df.loc[a:b]; k = 365 / len(x) / 4e7
        r[per] = round((x.neg.sum() + x.total.sum() + x.usdt_out.sum()) * k * 100, 2)
        r[per + '_pos_budget'] = round(x.budget.mean() / 1e4)
    return r
rows = []
big = pd.Series(1e12, index=days)
rows.append(dict(case='S0 旧口径：借来的币（50%）作正向保证金，负向保证金用 USDT', **combined(B_OLD, 0.5 * (2e7 - negm).clip(lower=0))))
rows.append(dict(case='S1 现货 BTC/ETH 自己作正向保证金，负向保证金用 USDT', **combined(B_OLD, big)))
for r in [0.3, 0.5, 0.7, 1.0]:
    usdt_neg = (negm - r * (2e7 - negm)).clip(lower=0)                     # idle borrowed coins at rate r cover the negative margin first
    rows.append(dict(case=f'S2 S1 + 负向保证金先用闲置借来的币（抵押率 {int(r*100)}%）' + ('（现行主口径）' if r == 0.5 else ''), **combined((2e7 - usdt_neg).clip(lower=0), big)))
rows.append(dict(case='S3 上限：负向完全不占 USDT', **combined(pd.Series(2e7, index=days), big)))
R = pd.DataFrame(rows); R.to_csv('results/SPOT_COLLATERAL.csv', index=False); print(R.to_string(index=False))
