"""Combined result after the 12-02 rule study, on the report's main income model (data/inc_gbdt.npy).
Negative variants: N0 report rules; N1 add-on 'not narrowed / OI-drop' guard removed (same capacity OI 5% / VOL 5% / POV 3%);
N2 = N1 with capacity OI 10% / VOL 10% / POV 5% (needs live fill evidence before use).
Positive (12-01 rules): budget = own USDT + negative sale proceeds; hold BTC/ETH 75/25 while 30-day funding > 0 (weekly);
borrow to 2x when the 30-day 75/25 funding > borrow rate (8%) + 3pp (weekly), back to 1x when 7-day funding < borrow rate.
Income split: negative / positive (funding - costs - borrow interest) / idle USDT at 3%. Denominators: 40M (borrowed coins + own USDT)
and 20M (own USDT only; the borrowed coins are interest-free). Writes results/FINAL_V3.csv and data/NEG_gbdt_<variant>.npz."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import neg2y as G
inc = np.load('data/inc_gbdt.npy').astype(float); h = G.OOS0 - G.IS0
VAR = {'N0': {}, 'N1': dict(add_rules=False), 'N2': dict(add_rules=False, oi_frac=0.10, vol_frac=0.10, pov=0.05)}
negs = {}
for k, kw in VAR.items():
    r = G.run(inc, **kw); negs[k] = r
    np.savez_compressed(f'data/NEG_gbdt_{k}.npz', cum=r['cum'], ntl=r['ntl'])
    print(k, 'IS %.0f万 OOS %.0f万 avg %.0f万 maxdd %.0f万 cost %.0f万 episodes %d win %.2f' % (r['cum'][h - 1] / 1e4, (r['cum'][-1] - r['cum'][h - 1]) / 1e4, r['avg_ntl'] / 1e4,
          (r['cum'] - np.maximum.accumulate(r['cum'])).min() / 1e4, r['cost'] / 1e4, r['episodes'], r['win']), flush=True)
    pc = r['fund_coin'] - r['cost_coin'] + r['pair_coin']; top = np.sort(pc)[::-1]
    print('   top-1 coin share %.0f%%, top-10 %.0f%%' % (top[0] / pc.sum() * 100, top[:10].sum() / pc.sum() * 100))
import explore as E
BF = 0.03; days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); coll = pd.Series(1e12, index=days)
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1); mon = f30.where(f30.index.weekday == 0).ffill()
rows = []
for k, r in negs.items():
    hrs = pd.date_range('2024-11-01', periods=len(r['cum']), freq='h', tz='UTC')
    neg = pd.Series(np.diff(np.r_[0, r['cum']]), index=hrs).resample('D').sum()
    from budget import neg_daily, prev
    _, _close, _ = neg_daily(r['cum'], r['ntl']); negm = prev(_close)                    # previous-day close only
    for pos_name, B, L in [('正向不借 U、不用卖币款（11-30 口径）', (2e7 - (negm - 0.5 * (2e7 - negm).clip(lower=0)).clip(lower=0)).clip(lower=0), 1.0),
                           ('正向 12-01 规则（卖币款 + 牛市借 U 2 倍，利率 8%）', (2e7 + negm), 2.0)]:
        E.B = B.rename('budget')
        lw = (lambda d: bool(mon.get(d, -1) > 0.08 + 0.03)) if L > 1 else None
        o = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake=False,
                  lev=3.0, buffer=0.25, coll=coll, bf=BF, borrow_lev=L, borrow_rate=0.08, lev_when=lw)
        df = pd.DataFrame({'neg': neg}).join(o, how='inner'); df['idle'] = df.bf + (2e7 - df.budget).clip(lower=0) * BF / 365
        for per, a, b in [('样本内', '2024-11-01', '2025-10-31'), ('样本外', '2025-11-01', '2026-10-31'), ('两年', '2024-11-01', '2026-10-31')]:
            x = df.loc[a:b]; y = 365 / len(x); pos = (x.trade + x.borrow).sum(); idle = x.idle.sum(); ng = x.neg.sum(); tot = ng + pos + idle
            rows.append(dict(neg_variant=k, positive=pos_name, period=per, neg_wan=round(ng / 1e4), pos_wan=round(pos / 1e4), idle_wan=round(idle / 1e4), total_wan=round(tot / 1e4),
                             ann_40m=round(tot * y / 4e7 * 100, 1), ann_20m=round(tot * y / 2e7 * 100, 1),
                             neg_40m=round(ng * y / 4e7 * 100, 1), pos_40m=round(pos * y / 4e7 * 100, 2), idle_40m=round(idle * y / 4e7 * 100, 2)))
E.B = E.B
R = pd.DataFrame(rows); R.to_csv('results/FINAL_V3.csv', index=False); pd.set_option('display.width', 250); print(R.to_string(index=False))
