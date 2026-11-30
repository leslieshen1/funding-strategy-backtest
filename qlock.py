"""BTC/ETH: at each quarterly expiry, choose for the next quarter between (a) perp carry (spot + short perp, collect funding) and
(b) spot + short the next quarterly held to its expiry (lock today's basis). Extra round-trip cost of (b) vs (a): one extra roll ~ 0.05%.
Decision uses only data known at the roll: annualised basis of the new contract vs trailing 30-day funding."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '.')
import pos_forecast as F
P = F.P; D = F.D
EXP = ['241227', '250328', '250627', '250926', '251226', '260327', '260626', '260925']
rows = []
for c in ['BTCUSDT', 'ETHUSDT']:
    for a, b in zip(EXP[:-1], EXP[1:]):
        t0 = pd.Timestamp('20' + a + ' 08:00', tz='UTC'); t1 = pd.Timestamp('20' + b + ' 08:00', tz='UTC')
        k = pd.concat([pd.read_csv(f, header=None) for f in sorted(glob.glob(f'data/quarterly/{c}_{b}_*.csv'))]); k = k[pd.to_numeric(k[0], errors='coerce').notna()]
        k.index = pd.to_datetime(k[0].astype('int64'), unit='ms', utc=True); Fq = k[4].astype(float)
        f0 = Fq.loc[:t0 - pd.Timedelta(hours=1)].iloc[-1]; s0 = F.spot[c].loc[:t0 - pd.Timedelta(hours=1)].dropna().iloc[-1]
        days = (t1 - t0).total_seconds() / 86400; lock = f0 / s0 - 1 - 0.0005          # basis captured to expiry minus extra roll cost
        perp = float(D[c].loc[t0.normalize():t1.normalize() - pd.Timedelta(days=1)].sum())  # funding collected holding the perp
        f30 = float(F.F30[c].loc[t0.normalize()])
        rows.append(dict(coin=c[:3], quarter=f'{a}->{b}', basis_ann=lock * 365 / days, f30=f30, perp_ann=perp * 365 / days, lock_ann=lock * 365 / days,
                         choose='锁季度' if lock * 365 / days > max(f30, 0) else '永续', got=(lock if lock * 365 / days > max(f30, 0) else perp) * 365 / days))
R = pd.DataFrame(rows); R2 = R.copy()
for col in ['basis_ann', 'f30', 'perp_ann', 'lock_ann', 'got']: R2[col] = (R2[col] * 100).round(2)
print(R2.to_string(index=False)); R2.to_csv('results/QLOCK.csv', index=False)
for c in ['BTC', 'ETH']:
    x = R[R.coin == c]; print(c, '一直永续 %.2f%%  一直锁季度 %.2f%%  按规则选择 %.2f%%  事后最优 %.2f%%' % (x.perp_ann.mean() * 100, x.lock_ann.mean() * 100, x.got.mean() * 100, np.maximum(x.perp_ann, x.lock_ann).mean() * 100))
