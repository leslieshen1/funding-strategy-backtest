import json, sys, numpy as np, pandas as pd
def load(files):
    R = []
    for f in files:
        for l in open(f): j = json.loads(l); R.append(j)
    return R
def walk_forward(R, days, look=180, start='2025-11-01', label=''):
    D = np.array([r['daily'] for r in R]); n = D.shape[1]; idx = pd.date_range(days, periods=n, freq='D', tz='UTC')
    m = pd.Series(range(n), index=idx); months = pd.date_range(pd.Timestamp(start, tz='UTC'), idx[-1], freq='MS'); pnl = 0.0; picks = []
    for M in months:
        a = m.index.searchsorted(M - pd.Timedelta(days=look)); b = m.index.searchsorted(M); c = m.index.searchsorted(M + pd.offsets.MonthBegin(1))
        k = int(np.argmax(D[:, a:b].sum(1))); pnl += D[k, b:c].sum(); picks.append(json.dumps(R[k]['cfg'], sort_keys=True))
    return pnl, picks
if __name__ == '__main__':
    R = load(sys.argv[1:]); df = pd.DataFrame([dict(**r['cfg'], IS=r['IS'] / 1e4, OOS=r['OOS'] / 1e4, ep=r['episodes'], win=r['win'], dd=r['maxdd'] / 1e4) for r in R])
    pd.set_option('display.width', 220); df['entry']*=100; df['basis_thr']*=100; print(df.sort_values('OOS', ascending=False).round(3).head(15).to_string(index=False)); df['entry']/=100; df['basis_thr']/=100
    base = df[(df.entry == 0.001) & (df.basis_thr == 0.003) & (df.mult == 2.0) & (df.get('exit_h', 24) == 24)]
    print('基准', base[['IS', 'OOS']].values[:1])
    bi = df.IS.idxmax(); print('样本内最好:', df.loc[bi].to_dict())
    print('IS/OOS 排名相关 %.2f' % df.IS.rank().corr(df.OOS.rank()))
    for look in [90, 180, 365]:
        p, picks = walk_forward(R, '2024-11-01', look); print('滚动前推选参（回看%d天）样本外 %.0f万；不同选择数 %d' % (look, p / 1e4, len(set(picks))))
