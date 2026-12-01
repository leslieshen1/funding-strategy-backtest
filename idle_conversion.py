"""Idle borrowed coins -> extra positive carry (idea 12-01).
For an idle borrowed coin X: sell X spot and long the same qty of X perp (delta-neutral vs the coin liability, same as the negative leg),
then use the sale proceeds to buy BTC/ETH spot (75/25) and short equal-qty perps. Earns: BTC/ETH funding - X funding paid by the long
+ X basis change - costs. Decided on the 1st of each month, per coin, from trailing data only:
convert X if (BTC/ETH funding - X funding) over the last W days, annualised, > hurdle. Size per coin = min(idle inventory, 5% of X perp OI,
10% of X 30-day median daily spot volume) -- built and unwound at once at the daily close with the backtest cost model
(fee + half spread + sqrt impact, spot Y=1.0, perp Y=0.46; BTC/ETH leg 0.025%+0.017% maker, x0.5).
Idle inventory per coin: 20M split equally over the borrow list (about 63k USDT), minus nothing (overlap with the negative leg ignored:
the negative leg holds the same 'sold + long perp' position and is reported separately).
In-sample (2024-11..2025-10) picks W and hurdle; out-of-sample (2025-11..2026-10) run once. Writes results/IDLE_CONVERSION.csv."""
import itertools, json, os, sys, numpy as np, pandas as pd
Z = np.load('data/panel.npz', allow_pickle=True)
C = list(Z['coins']); T, N = Z['sc'].shape; S0 = pd.Timestamp(str(Z['start']))
hrs = pd.date_range(S0, periods=T, freq='h')
day = lambda a, how: getattr(pd.DataFrame(a, index=hrs).resample('D'), how)()
F = day(np.nan_to_num(Z['ev']), 'sum')                                   # settled funding per day (positive = longs pay)
SC = day(Z['sc'], 'last'); FC = day(Z['fc'], 'last'); SQ = day(np.nan_to_num(Z['sq']), 'sum'); FQ = day(np.nan_to_num(Z['fq']), 'sum')
OI = day(Z['oih'], 'last'); SIG = np.log(FC).diff().rolling(30, min_periods=10).std()
hs_s, hs_f = Z['hs_s'], Z['hs_f']
borrow = [n for n in range(N) if Z['borrow'][n]]
ib, ie = C.index('BTCUSDT'), C.index('ETHUSDT')
fB = 0.75 * F[ib] + 0.25 * F[ie]                                         # BTC/ETH 75/25 funding received by the short
inv = 2e7 / len(borrow)
# EXCLUDE_NEG=1: skip coins the negative leg holds on the decision day (avoids double counting the same 'sold + long perp' income)
EXCL = {}
if os.environ.get('EXCLUDE_NEG') == '1' or 'excl' in sys.argv[1:]:
    sys.path.insert(0, '.'); import neg2y as G
    rr = G.run(np.load('data/inc_gbdt.npy').astype(float), log_from=G.IS0)
    for d_ in rr['tlog']: EXCL.setdefault(str((G.S0 + pd.Timedelta(hours=d_['t'])).date()), set()).update(d_['targets'].keys())
def cost(x, n, d):
    if x <= 0: return 0.0
    s = SIG.loc[d, n] if np.isfinite(SIG.loc[d, n]) else 0.05
    advs = SQ[n].loc[:d].tail(30).median(); advf = FQ[n].loc[:d].tail(30).median()
    if not (advs > 0 and advf > 0): return x * 0.05
    alt = x * (2 * 0.0004 + hs_s[n] + hs_f[n] + 1.0 * s * np.sqrt(x / advs) + 0.46 * s * np.sqrt(x / advf))
    return alt + x * 0.5 * (0.00025 + 0.00017 + 0.0003 + 0.00015)            # BTC/ETH legs
def run(W, hurdle, a, b):
    days = F.loc[a:b].index; months = set(pd.date_range(a, b, freq='MS', tz=days.tz)) | {days[0]}
    pos = {}; pnl = pd.Series(0.0, index=days); ntl = pd.Series(0.0, index=days); nconv = []; comp = dict(btceth=0.0, alt_funding=0.0, basis=0.0, cost=0.0)
    for d in days:
        if d in months:
            prev = F.loc[:d - pd.Timedelta(days=1)].tail(W)
            spread = (fB.loc[prev.index].sum() - prev[borrow].sum()) / W * 365
            new = {}
            for n in borrow:
                if C[n] in EXCL.get(str(d.date()), ()): continue
                if spread[n] > hurdle and np.isfinite(SC.loc[d, n]) and np.isfinite(FC.loc[d, n]) and SC.loc[d, n] > 0:
                    cap = min(inv, 0.05 * np.nan_to_num(OI.loc[d, n]), 0.10 * SQ[n].loc[:d].tail(30).median())
                    if cap > 1000: new[n] = cap
            for n in set(pos) | set(new):
                dx = abs(new.get(n, 0) - pos.get(n, 0)); c_ = cost(dx, n, d); pnl[d] -= c_; comp['cost'] -= c_
            pos = new; nconv.append(len(pos))
        if not pos: continue
        for n, x in pos.items():
            pnl[d] += x * (fB.loc[d] - F.loc[d, n]); comp['btceth'] += x * fB.loc[d]; comp['alt_funding'] -= x * F.loc[d, n]   # BTC/ETH funding received - X funding paid by the long
            if d > days[0]:
                p = d - pd.Timedelta(days=1)
                b0 = FC.loc[p, n] / SC.loc[p, n] - 1; b1 = FC.loc[d, n] / SC.loc[d, n] - 1
                if np.isfinite(b0) and np.isfinite(b1): pnl[d] += x * (b1 - b0); comp['basis'] += x * (b1 - b0)   # sold spot + long perp gains when the perp premium rises
        ntl[d] = sum(pos.values())
    for n, x in pos.items(): c_ = cost(x, n, days[-1]); pnl[days[-1]] -= c_; comp['cost'] -= c_
    yrs = len(days) / 365
    return dict(net=pnl.sum(), ann_on_ntl=pnl.sum() / max(ntl.mean(), 1) / yrs, ann_40m=pnl.sum() / 4e7 / yrs, avg_ntl=ntl.mean(), avg_coins=np.mean(nconv) if nconv else 0, **{'c_' + k: v for k, v in comp.items()})
rows = []
IS, OOS = ('2024-11-01', '2025-10-31'), ('2025-11-01', '2026-10-31')
for W, h in itertools.product([30, 90], [0.0, 0.03, 0.05, 0.10, 0.20]):
    r1 = run(W, h, *IS); r2 = run(W, h, *OOS)
    rows.append(dict(W=W, hurdle=h, **{f'IS_{k}': v for k, v in r1.items()}, **{f'OOS_{k}': v for k, v in r2.items()}))
    print(W, h, {k: round(v, 4) if abs(v) < 10 else round(v) for k, v in r1.items()}, '|', {k: round(v, 4) if abs(v) < 10 else round(v) for k, v in r2.items()}, flush=True)
R = pd.DataFrame(rows); R.to_csv('results/IDLE_CONVERSION' + ('_EXCL_NEG' if EXCL else '') + '.csv', index=False)
best = R.loc[R.IS_net.idxmax()]; print('IS best', best[['W', 'hurdle']].to_dict(), 'IS %.0f万 OOS %.0f万' % (best.IS_net / 1e4, best.OOS_net / 1e4))
# context: average funding of borrow-list coins vs BTC/ETH
for nm, (a, b) in [('IS', IS), ('OOS', OOS)]:
    m = F.loc[a:b]; print(nm, 'BTC/ETH funding %.2f%%' % (fB.loc[a:b].mean() * 36500), 'borrow-coin median funding %.2f%%' % (m[borrow].mean().median() * 36500),
                          'share of borrow coins below BTC/ETH %.0f%%' % ((m[borrow].mean() < fB.loc[a:b].mean()).mean() * 100))
