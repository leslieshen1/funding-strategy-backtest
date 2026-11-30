"""Attempts to beat a fixed BTC/ETH split. Positive leg, spot paid in full with USDT, short perp margin from borrowed coins (no USDT borrowing).
(1) 'stable' baskets: coins chosen by funding stability (mean / std of daily funding, share of positive days) measured only on past data,
    then held with low turnover (quarterly / semi-annual reselection); universes top-10 / top-20 by trailing perp volume.
(2) BTC/ETH quarterly-basis lock: at each quarterly roll, per coin choose between perp carry and spot + short quarterly held to expiry."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
P = E.P; D = E.D; C = E.C; N = len(C); I = E.I; B = E.B; BT = [I['BTCUSDT'], I['ETHUSDT']]
vol30 = P.advf.rolling(30, min_periods=20).mean()
def sim(weight_fn, freq='QS', start='2024-11-01', end='2026-11-01', band=0.25, bf=0.03, cs=0.5):
    days = P.DAYS[(P.DAYS >= pd.Timestamp(start, tz='UTC')) & (P.DAYS < pd.Timestamp(end, tz='UTC'))]
    reb = set(pd.date_range(start, end, freq=freq, tz='UTC')) | {days[0]}; Nn = np.zeros(N); w = np.zeros(N); out = []
    for d in days:
        b = max(0.0, float(B.loc[d])); adv = np.minimum(np.nan_to_num(P.advs.loc[d].values), np.nan_to_num(P.advf.loc[d].values))
        cap = np.minimum(0.025 * np.nan_to_num(P.oi.loc[d].values), 0.05 * adv)
        if d in reb: w = weight_fn(d)
        tgt = np.minimum(w * b, cap)
        left = b - tgt.sum()
        if left > 1 and (w > 0).any():                                    # spill to BTC/ETH if capped
            tgt[BT] += left * np.array([0.75, 0.25])
        if Nn.sum() > 0 and not d in reb and abs(Nn.sum() - b) < 0.05 * b: tgt = Nn
        c = float(P.cost(np.abs(tgt - Nn), d).sum()) * cs; Nn = tgt
        r = np.nan_to_num(D.loc[d].values); fund = float((Nn * r).sum())
        out.append((d, fund - c + max(0.0, b - Nn.sum()) * bf / 365, b))
    o = pd.DataFrame(out, columns=['day', 'net', 'b']).set_index('day'); res = {}
    for nm, a, bb in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31')]:
        x = o.loc[a:bb]; res[nm] = x.net.sum() / x.b.mean() * 365 / len(x)
    return res, o
def fixed(btc=0.75):
    def f(d):
        w = np.zeros(N); w[I['BTCUSDT']] = btc; w[I['ETHUSDT']] = 1 - btc; return w
    return f
def stable(top=10, look=180, k=4, metric='sharpe', core=0.0, minpos=0.0):
    def f(d):
        v = vol30.loc[d].values; rk = np.argsort(-np.nan_to_num(v, nan=-1)); uni = np.zeros(N, bool); uni[rk[:top]] = True
        h = D.loc[d - pd.Timedelta(days=look):d - pd.Timedelta(days=1)]
        mu = h.mean().values * 365; sd = h.std().values * np.sqrt(365); pos = (h > 0).mean().values
        sc = mu / np.maximum(sd, 1e-6) if metric == 'sharpe' else (mu if metric == 'mean' else pos)
        ok = uni & np.isfinite(sc) & (mu > 0) & (pos >= minpos) & (h.count().values > look * 0.8)
        pick = [i for i in np.argsort(-np.where(ok, sc, -9)) if ok[i]][:k]
        w = np.zeros(N)
        if pick: w[pick] = (1 - core) / len(pick)
        w[I['BTCUSDT']] += core * 0.75; w[I['ETHUSDT']] += core * 0.25
        if not pick: w[I['BTCUSDT']] = 0.75; w[I['ETHUSDT']] = 0.25
        return w
    return f
if __name__ == '__main__':
    rows = []
    for nm, fn, fq in [('固定 BTC 75/ETH 25', fixed(0.75), 'QS'), ('固定 BTC 100%', fixed(1.0), 'QS'), ('固定 BTC 50/50', fixed(0.5), 'QS')]:
        r, _ = sim(fn, fq); rows.append((nm, r['IS'], r['OOS'])); print(f'{nm:46s} 样本内 {r["IS"]*100:5.2f}% 样本外 {r["OOS"]*100:5.2f}%', flush=True)
    for top in [10, 20]:
        for metric in ['sharpe', 'mean', 'pos']:
            for k in [3, 5]:
                for look in [90, 180, 365]:
                    for fq in ['QS', '6MS']:
                        for core in [0.0, 0.5]:
                            nm = f'前{top} 稳定性={metric} 选{k} 回看{look}天 {fq} 核心{int(core*100)}%'
                            r, _ = sim(stable(top, look, k, metric, core), fq); rows.append((nm, r['IS'], r['OOS']))
    R = pd.DataFrame(rows, columns=['case', 'IS', 'OOS']); R.to_csv('results/BEAT_HOLD.csv', index=False)
    b = R.iloc[0]; print('基准 75/25: %.2f / %.2f' % (b.IS * 100, b.OOS * 100))
    print('稳定篮子共', len(R) - 3, '组；样本内跑赢基准', (R.IS[3:] > b.IS).sum(), '；样本外跑赢', (R.OOS[3:] > b.OOS).sum(), '；两段都跑赢', ((R.IS[3:] > b.IS) & (R.OOS[3:] > b.OOS)).sum())
    print('样本内最好的10组：'); print(R.iloc[3:].sort_values('IS', ascending=False).head(10).assign(IS=lambda x: (x.IS * 100).round(2), OOS=lambda x: (x.OOS * 100).round(2)).to_string(index=False))
    print('样本外分布：中位 %.2f 最高 %.2f 最低 %.2f' % (R.OOS[3:].median() * 100, R.OOS[3:].max() * 100, R.OOS[3:].min() * 100))
    print('IS/OOS 排名相关 %.2f' % R.IS[3:].rank().corr(R.OOS[3:].rank()))
