"""Forward-looking positive signal: the quarterly futures basis is the market's own forecast of funding over the contract's life.
Forecast for BTC/ETH = annualised basis of the nearest quarterly with >= 20 days to expiry (causal: previous hour's closes), optionally blended
with trailing 30-day funding and premium. Allocation among BTC, ETH and BFUSD by expected excess return (funding + staking - BFUSD - switch cost).
Spot is paid in full with USDT; the short perp's margin comes from borrowed coins / high perp leverage (no USDT borrowing)."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
P = E.P; D = E.D; I = E.I; B = E.B
Z = np.load('data/panel.npz', allow_pickle=True); S0 = pd.Timestamp(str(Z['start'])); hrs = pd.date_range(S0, periods=Z['sc'].shape[0], freq='h')
spot = {c: pd.Series(Z['sc'][:, I[c]], index=hrs) for c in ['BTCUSDT', 'ETHUSDT']}
prem = {c: pd.Series(Z['prem'][:, I[c]], index=hrs) for c in ['BTCUSDT', 'ETHUSDT']}
def qbasis(c):
    rows = []
    for f in sorted(glob.glob(f'data/quarterly/{c}_*.csv')):
        x = f.split('_')[1]; exp = pd.Timestamp('20' + x + ' 08:00', tz='UTC')
        k = pd.read_csv(f, header=None); k = k[pd.to_numeric(k[0], errors='coerce').notna()]
        t = pd.to_datetime(k[0].astype('int64'), unit='ms', utc=True); rows.append(pd.DataFrame({'t': t, 'F': k[4].astype(float).values, 'exp': exp}))
    q = pd.concat(rows); q['S'] = spot[c].reindex(q.t).values; q['days'] = (q.exp - q.t).dt.total_seconds() / 86400
    q = q[(q.days >= 20) & q.S.notna()]; q['ann'] = (q.F / q.S - 1) * 365 / q.days
    q = q.sort_values(['t', 'days']).groupby('t').first()                      # nearest eligible contract
    return q.ann
QB = {c: qbasis(c) for c in ['BTCUSDT', 'ETHUSDT']}
def daily_signal(c):
    a = QB[c].shift(1); d = a.resample('D').last().reindex(P.DAYS)             # value known at 00:00 of each day
    return d
SIG = {c: daily_signal(c) for c in QB}
PREM = {c: (prem[c].rolling(24 * 7).mean().shift(1) * 3 * 365).resample('D').last().reindex(P.DAYS) for c in QB}
F30 = {c: E.fw[30][c] for c in QB}
def skill():
    out = []
    for c in QB:
        y = P.Yf[c]
        for nm, x in [('季度基差年化', SIG[c]), ('过去30天资金费', F30[c]), ('7天平均溢价', PREM[c]), ('基差和30天各半', (SIG[c] + F30[c]) / 2)]:
            for per, a, b in [('样本内', '2024-11-01', '2025-10-01'), ('样本外', '2025-11-01', '2026-10-01')]:
                df = pd.concat([x.loc[a:b], y.loc[a:b]], axis=1).dropna()
                if len(df) < 30: continue
                e = df.iloc[:, 1] - df.iloc[:, 0]
                out.append(dict(coin=c[:3], signal=nm, period=per, corr=df.corr().iloc[0, 1], mae=e.abs().mean(), bias=e.mean()))
    return pd.DataFrame(out)
def sim(score_fn, freq='W-MON', hurdle=0.0, band=0.2, stake=True, start='2024-11-01', end='2026-11-01', bf=0.03, mode='prop'):
    days = P.DAYS[(P.DAYS >= pd.Timestamp(start, tz='UTC')) & (P.DAYS < pd.Timestamp(end, tz='UTC'))]
    reb = set(pd.date_range(start, end, freq=freq, tz='UTC')) | {days[0]}; idx = [I['BTCUSDT'], I['ETHUSDT']]
    w = np.zeros(2); hold = np.zeros(2); out = []
    for d in days:
        b = max(0.0, float(B.loc[d]))
        if d in reb:
            sc = np.array([score_fn(c, d) for c in ['BTCUSDT', 'ETHUSDT']]) + (np.array([0, 0.0224]) if stake else 0) - bf - hurdle
            sc = np.nan_to_num(sc, nan=-1)
            if mode == 'prop': w = np.maximum(sc, 0) / max(np.maximum(sc, 0).sum(), 1e-12) if (sc > 0).any() else np.zeros(2)
            elif mode == 'best': w = (sc == sc.max()) * (sc.max() > 0) * 1.0
            elif mode == 'half': w = (sc > 0) * 0.5
        tgt = w * b
        if (np.abs(tgt - hold) < band * np.maximum(hold, 1)).all() and hold.sum() > 0: tgt = hold * (b / max(hold.sum(), 1)) if abs(hold.sum() - b) > 0.05 * b and w.sum() > 0 else hold
        full = np.zeros(len(E.C)); full[idx] = np.abs(tgt - hold); c = float(P.cost(full, d).sum()) * 0.5; hold = tgt
        r = np.nan_to_num(D.loc[d].values[idx]); fund = float((hold * r).sum()); st = hold[1] * 0.0224 / 365 if stake else 0.0
        out.append((d, fund + st - c + max(0.0, b - hold.sum()) * bf / 365, b, hold.sum()))
    o = pd.DataFrame(out, columns=['day', 'net', 'b', 'ntl']).set_index('day')
    r = {}
    for nm, a, bb in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31')]:
        x = o.loc[a:bb]; r[nm] = x.net.sum() / x.b.mean() * 365 / len(x); r[nm + '_on'] = float((x.ntl > 1e5).mean())
    return r
if __name__ == '__main__':
    pd.set_option('display.width', 200)
    print(skill().round(3).to_string(index=False))
    f30 = lambda c, d: F30[c].loc[d]; qb = lambda c, d: SIG[c].loc[d]; mix = lambda c, d: 0.5 * SIG[c].loc[d] + 0.5 * F30[c].loc[d]
    pm = lambda c, d: PREM[c].loc[d]; always = lambda c, d: 1.0
    cases = [('基准：各半持有（30天>0）', lambda c, d: 1.0 if F30[c].loc[d] > 0 else -1, 'half', 0.0),
             ('季度基差预测，按超额收益分配', qb, 'prop', 0.0), ('季度基差预测，只拿最好的一个', qb, 'best', 0.0), ('季度基差预测，>BFUSD 就各半', qb, 'half', 0.0),
             ('基差+30天混合，按超额分配', mix, 'prop', 0.0), ('基差+30天混合，只拿最好', mix, 'best', 0.0), ('基差+30天混合，>BFUSD 就各半', mix, 'half', 0.0),
             ('30天资金费，按超额分配', f30, 'prop', 0.0), ('7天溢价，按超额分配', pm, 'prop', 0.0), ('季度基差，按超额分配，门槛+1%', qb, 'prop', 0.01)]
    for nm, fn, mode, hd in cases:
        for fq in ['W-MON', 'MS']:
            r = sim(fn, freq=fq, hurdle=hd, mode=mode)
            print(f"{nm:30s} {fq:5s} 样本内 {r['IS']*100:5.2f}% 样本外 {r['OOS']*100:5.2f}% 持仓天数 {r['IS_on']*100:3.0f}%/{r['OOS_on']*100:3.0f}%", flush=True)
