"""Report tables from the final run: income decomposition (negative / positive / BFUSD actually earned), margin occupancy, BTC/ETH ratio incl. WBETH.
Margin model (spot posted as futures margin): negative 1x margin from idle borrowed coins at 50% first, USDT for the rest; positive short perp margined by its own spot."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore as E
o = pd.read_csv('results/FINAL_POS_DAILY.csv', index_col=0, parse_dates=True)
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['cum']), freq='h', tz='UTC')
neg = pd.Series(np.diff(np.r_[0, z['cum']]), index=hrs).resample('D').sum(); negm = pd.Series(z['ntl'], index=hrs).resample('D').max()
df = pd.DataFrame({'neg': neg, 'negm': negm}).join(o, how='inner'); df['bf_neg'] = (2e7 - df.budget) * 0.03 / 365
df['coll'] = 0.5 * (2e7 - df.negm).clip(lower=0); df['neg_from_coins'] = np.minimum(df.negm, df.coll); df['neg_from_usdt'] = df.negm - df.neg_from_coins
df['pos_margin'] = df.ntl / 3 * 1.25; df['bfusd'] = 2e7 - df.ntl
rows, mrows = [], []
for per, a, b in [('样本内', '2024-11-01', '2025-10-31'), ('样本外', '2025-11-01', '2026-10-31'), ('两年', '2024-11-01', '2026-10-31')]:
    x = df.loc[a:b]; n = len(x); k = 365 / n / 4e7; bf = x.bf_neg.sum() + x.bf.sum()
    rows.append(dict(period=per, total=round((x.neg.sum() + x.trade.sum() + bf) / 1e4), ann=round((x.neg.sum() + x.trade.sum() + bf) * k * 100, 1), neg=round(x.neg.sum() / 1e4), neg_ann=round(x.neg.sum() * k * 100, 1),
                     pos=round(x.trade.sum() / 1e4), pos_ann=round(x.trade.sum() * k * 100, 2), bfusd=round(bf / 1e4), bfusd_ann=round(bf * k * 100, 2)))
    if per != '两年':
        mrows.append(dict(period=per, neg_margin_avg=round(x.negm.mean() / 1e4), neg_margin_peak=round(x.negm.max() / 1e4),
                          neg_from_coins_avg=round(x.neg_from_coins.mean() / 1e4), neg_from_coins_peak=round(x.neg_from_coins.max() / 1e4),
                          neg_from_usdt_avg=round(x.neg_from_usdt.mean() / 1e4), neg_from_usdt_peak=round(x.neg_from_usdt.max() / 1e4), neg_from_usdt_days=int((x.neg_from_usdt > 1).sum()),
                          pos_margin_avg=round(x.pos_margin.mean() / 1e4), pos_margin_peak=round(x.pos_margin.max() / 1e4), spot_avg=round(x.ntl.mean() / 1e4), spot_peak=round(x.ntl.max() / 1e4),
                          bfusd_avg=round(x.bfusd.mean() / 1e4), bfusd_min=round(x.bfusd.min() / 1e4)))
pd.DataFrame(rows).to_csv('results/INCOME_DECOMPOSITION.csv', index=False); pd.DataFrame(mrows).to_csv('results/MARGIN_OCCUPANCY.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(mrows).to_string(index=False))
coll = pd.Series(1e12, index=pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'))   # spot BTC/ETH is its own margin
base = dict(uni='btceth', filt=(30, 0.0, 0), freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, lev=3.0, buffer=0.25, coll=coll, exit_thr=0.0)
rr = []
for st in [False, 'wbeth']:
    for w in [1.0, 0.75, 0.5, 0.25, 0.0]:
        s = E.summ(E.sim(weight=w, stake=st, **base)); rr.append(dict(eth='WBETH' if st else '不质押', btc=w, IS=round(s['IS'] * 100, 2), OOS=round(s['OOS'] * 100, 2), worst30=round(s['worst30'] * 100, 2)))
s = E.summ(E.sim(weight=0.75, stake=False, **{**base, 'coll': None})); rr.append(dict(eth='不质押，保证金只用USDT（BFUSD）', btc=0.75, IS=round(s['IS'] * 100, 2), OOS=round(s['OOS'] * 100, 2), worst30=round(s['worst30'] * 100, 2)))
old = 0.5 * (2e7 - negm.reindex(coll.index).fillna(0)).clip(lower=0)
s = E.summ(E.sim(weight=0.75, stake=False, **{**base, 'coll': old})); rr.append(dict(eth='不质押，保证金用借来的币（50%，旧口径）', btc=0.75, IS=round(s['IS'] * 100, 2), OOS=round(s['OOS'] * 100, 2), worst30=round(s['worst30'] * 100, 2)))
s = E.summ(E.sim(weight=0.75, stake=False, **{**base, 'filt': None})); rr.append(dict(eth='不质押，一直持有', btc=0.75, IS=round(s['IS'] * 100, 2), OOS=round(s['OOS'] * 100, 2), worst30=round(s['worst30'] * 100, 2)))
pd.DataFrame(rr).to_csv('results/POSITIVE_RATIO.csv', index=False); print(pd.DataFrame(rr).to_string(index=False))
