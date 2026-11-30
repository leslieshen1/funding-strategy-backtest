"""Positive hold/exit rule variants in the final configuration (BTC 75 / ETH 25, no staking, perp <= 3x, margin from borrowed coins at 50%,
BFUSD 3% on idle). Each coin is judged on its own trailing funding; when one is out, its share stays in BFUSD."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
for w in [21, 45]: E.fw[w] = E.D.rolling(w, min_periods=int(w * .8)).mean().shift(1) * 365
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['ntl']), freq='h', tz='UTC')
coll = pd.Series(1e12, index=pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'))   # spot BTC/ETH is its own margin
base = dict(uni='btceth', weight=0.75, cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False, lev=3.0, buffer=0.25, coll=coll)
rows = []
o = E.sim(filt=None, freq='W-MON', **base); s = E.summ(o); rows.append(dict(rule='一直持有（不过滤）', w=0, entry=None, exit=None, freq='—', IS=s['IS'], OOS=s['OOS'], w30=s['worst30']))
for w, thr, ex, fq in itertools.product([7, 14, 21, 30, 45, 60, 90], [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02], ['same', 'zero', 'neg2'], ['D', 'W-MON', 'MS']):
    exit_thr = thr if ex == 'same' else (0.0 if ex == 'zero' else -0.02)
    if ex != 'same' and exit_thr >= thr: continue
    o = E.sim(filt=(w, thr, 0), freq=fq, exit_thr=exit_thr, **base); s = E.summ(o)
    rows.append(dict(rule=f'{w}天均值>{thr*100:g}% 进，<{exit_thr*100:g}% 出', w=w, entry=thr, exit=exit_thr, freq=fq, IS=s['IS'], OOS=s['OOS'], w30=s['worst30']))
R = pd.DataFrame(rows); R.to_csv('results/DEEP_POSRULE.csv', index=False)
b = R[(R.w == 30) & (R.entry == 0) & (R.exit == 0) & (R.freq == 'W-MON')].iloc[0]
print('配置数', len(R), '| 现行（30天>0，每周）样本内 %.2f%% 样本外 %.2f%%' % (b.IS * 100, b.OOS * 100), '| 一直持有 %.2f%% / %.2f%%' % (R.iloc[0].IS * 100, R.iloc[0].OOS * 100))
both = R[(R.IS > b.IS + 1e-4) & (R.OOS > b.OOS + 1e-4)]
print('样本内跑赢', (R.IS > b.IS + 1e-4).sum(), '样本外跑赢', (R.OOS > b.OOS + 1e-4).sum(), '两段都跑赢', len(both), '| 排名相关 %.2f' % R.IS.rank().corr(R.OOS.rank()))
pd.set_option('display.width', 200)
print('两段都跑赢的（按样本外排序）:'); print(both.sort_values('OOS', ascending=False).head(12).assign(IS=lambda x: (x.IS * 100).round(2), OOS=lambda x: (x.OOS * 100).round(2), w30=lambda x: (x.w30 * 100).round(2))[['rule', 'freq', 'IS', 'OOS', 'w30']].to_string(index=False))
g = R[(R.exit == R.entry) & (R.freq == 'W-MON') & (R.w > 0)].pivot_table(index='w', columns='entry', values='OOS') * 100
print('每周检查、进出同门槛：样本外'); print(g.round(2).to_string())
g = R[(R.exit == R.entry) & (R.freq == 'W-MON') & (R.w > 0)].pivot_table(index='w', columns='entry', values='IS') * 100
print('样本内'); print(g.round(2).to_string())
