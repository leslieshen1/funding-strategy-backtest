"""Convert datapack binance-2y-v1 (panel_1h.parquet + funding.parquet + universe.csv) into the engine's panel layout (data/panel.npz).
Prices are per spot unit (perp prices divided by qty_ratio). OI stored as 'value known at the start of hour h' = oi_value_last of hour h-1.
Volumes on non-tradable hours are set to 0 so the engine never opens or adds there; stale prices are kept for valuation only."""
import os, json, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DP = Path(os.environ.get('DATAPACK', ROOT.parent.parent / 'datapack' / 'binance-2y-v1'))
uni = pd.read_csv(DP / 'universe.csv')
cols = ['pair_id', 'hour_ms', 'spot_close', 'spot_quote_volume', 'perp_close', 'perp_high', 'perp_low', 'perp_quote_volume', 'premium_close', 'oi_value_last', 'tradable']
t = pq.read_table(DP / 'panel_1h.parquet', columns=cols)
pid = t.column('pair_id').to_pandas().astype('category'); hm = t.column('hour_ms').to_numpy()
pairs = list(pid.cat.categories); P = len(pairs); h0 = int(hm.min()); T = int((hm.max() - h0) // 3600000) + 1
pi = pid.cat.codes.to_numpy(); hi = ((hm - h0) // 3600000).astype(int)
u = uni.drop_duplicates('pair_id').set_index('pair_id').reindex(pairs)
qr = u.qty_ratio.fillna(1.0).values
def arr(name, div=None):
    a = np.full((T, P), np.nan, np.float64); a[hi, pi] = t.column(name).to_numpy(zero_copy_only=False).astype(float)
    if div is not None: a = a / div[None, :]
    return a
tr = np.zeros((T, P), bool); tr[hi, pi] = t.column('tradable').to_numpy(zero_copy_only=False)
A = dict(sc=arr('spot_close'), sq=arr('spot_quote_volume'), fc=arr('perp_close', qr), fh=arr('perp_high', qr), fl=arr('perp_low', qr), fq=arr('perp_quote_volume'), prem=arr('premium_close'))
oiv = arr('oi_value_last'); A['oih'] = np.vstack([np.full((1, P), np.nan), oiv[:-1]])
A['sq'] = np.where(tr, A['sq'], 0.0); A['fq'] = np.where(tr, A['fq'], 0.0)
del t
f = pq.read_table(DP / 'funding.parquet', columns=['pair_id', 'funding_ts_ms', 'rate', 'interval_hours', 'mark_px', 'in_perp_listing']).to_pandas()
f = f[f.in_perp_listing & f.pair_id.isin(pairs)]
fh_ = ((f.funding_ts_ms - h0 + 60000 - 1) // 3600000).astype(int); ok = (fh_ >= 0) & (fh_ < T); f, fh_ = f[ok], fh_[ok]
pmap = {p: i for i, p in enumerate(pairs)}; fp = f.pair_id.map(pmap).values
A['ev'] = np.zeros((T, P)); A['ivh'] = np.zeros((T, P)); A['ev'][fh_.values, fp] = f.rate.values; A['ivh'][fh_.values, fp] = f.interval_hours.values
r8 = np.where(A['ivh'] > 0, A['ev'] * 8 / np.where(A['ivh'] > 0, A['ivh'], 1), np.nan); A['r8'] = pd.DataFrame(r8).ffill().values
# Mark quoted for this specific settlement, converted to the same native unit as fc.
# A missing mark must remain missing; never fill it from a later settlement.
A['funding_mark'] = np.full((T, P), np.nan)
mark = f.mark_px.to_numpy(dtype=float) / qr[fp]
A['funding_mark'][fh_.values, fp] = np.where(np.isfinite(mark) & (mark > 0), mark, np.nan)

coins = [p.split('|')[1] for p in pairs]
# duplicate perp symbols (re-listings): keep the first, the engine keys coins by perp symbol
seen = {}; keep = []
for i, c in enumerate(coins):
    if c not in seen: seen[c] = i; keep.append(i)
keep = np.array(keep); A = {k: v[:, keep] for k, v in A.items()}; coins = [coins[i] for i in keep]; u = u.iloc[keep]
hs = pd.read_csv(ROOT / 'data' / 'half_spreads.csv').set_index('fut')[['hs_s', 'hs_f']]
hs = hs.reindex(coins); hs = hs.fillna(hs.median())
borrow = set(open(ROOT / 'data' / 'borrow_list.txt').read().split())
A.update(coins=np.array(coins), borrow=np.array([c in borrow for c in coins]), hs_s=hs.hs_s.values, hs_f=hs.hs_f.values,
         start=str(pd.Timestamp(h0, unit='ms', tz='UTC')), oi_ratio=np.full(len(coins), np.nan), oi_proxy_flag=np.zeros((T, len(coins)), bool))
np.savez_compressed(ROOT / 'data' / 'panel.npz', **A)
U = [dict(fut=c, spot=str(r.spot_symbol), mult=float(r.qty_ratio), fut_eps=[[int(r.perp_start_ms), (int(r.perp_end_ms) if pd.notna(r.perp_end_ms) else None)]],
          spot_eps=[[int(r.spot_start_ms), (int(r.spot_end_ms) if pd.notna(r.spot_end_ms) else None)]]) for c, r in zip(coins, u.itertuples())]
json.dump(U, open(ROOT / 'data' / 'universe.json', 'w'))
print('pairs', len(coins), 'hours', T, 'start', A['start'], 'borrowable', int(A['borrow'].sum()), 'funding events', int((A['ivh'] > 0).sum()))
