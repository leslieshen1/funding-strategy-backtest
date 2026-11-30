"""Positive leg: entry/exit conditions instead of buy-and-hold, per coin (BTC, ETH, BNB, SOL, XRP, HYPE).
Long Binance spot + short equal-qty Binance perp, 1 unit of USDT per coin; when out of the trade the USDT sits in BFUSD (3%).
Decision every 8h, at the close of the settlement hour (00/08/16 UTC), using only data up to that close; the position starts the next hour.
P&L while in: settled funding + basis change (entry basis - exit basis) - entry/exit costs. Costs per side: 0.5 x (spot fee 0.025% +
perp fee 0.017% + half spreads) + sqrt impact (spot Y=1.0, perp Y=0.46) on 24 hourly slices of the trade size.
Trade size per coin = min(2.5% of perp OI, 5% of spot daily volume, 10M USDT), measured on the in-sample period.
Grid fixed before looking at results: signal x entry threshold a x exit threshold b (b <= a). In-sample picks, out-of-sample is run once.
Writes results/POS_ENTRY_EXIT.csv (every config, every coin) and prints the summary."""
import sys, numpy as np, pandas as pd
Z = np.load('data/panel.npz', allow_pickle=True)
COINS = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT', 'HYPEUSDT']
ci = [list(Z['coins']).index(c) for c in COINS]
sc, fc, ev, prem, sq, oih = (Z[k][:, ci] for k in ['sc', 'fc', 'ev', 'prem', 'sq', 'oih'])
hs_s, hs_f = Z['hs_s'][ci], Z['hs_f'][ci]
T = sc.shape[0]; hrs = pd.date_range(str(Z['start']), periods=T, freq='h', tz='UTC')
IS0, OOS0, END = (hrs.searchsorted(pd.Timestamp(x, tz='UTC')) for x in ['2024-11-01', '2025-11-01', '2026-11-01'])
BF = 0.03; YR = 365 * 24
# --- signals at each hour close (annualised); funding sums use settled events only
evs = pd.DataFrame(np.nan_to_num(ev)); sig = {}
sig['last'] = pd.DataFrame(Z['r8'][:, ci]).values * 3 * 365
for d in [1, 3, 7, 14, 30]: sig[f'm{d}'] = (evs.rolling(24 * d, min_periods=24 * d).sum() / d * 365).values
p8 = pd.DataFrame(prem).rolling(8, min_periods=6).mean().values
sig['prem'] = (p8 + np.clip(0.0001 - p8, -0.0005, 0.0005)) * 3 * 365         # premium-implied next funding (Binance formula, 8h basis)
# --- costs and size
dvol = pd.DataFrame(sq).rolling(24 * 30, min_periods=24 * 7).sum().values / 30           # 30-day avg spot daily volume
ret = pd.DataFrame(sc).pct_change(24, fill_method=None); sig_d = ret.rolling(24 * 30, min_periods=24 * 10).std().values  # daily vol
size = np.array([min(0.025 * np.nanmedian(oih[IS0:OOS0, j]) if np.isfinite(np.nanmedian(oih[IS0:OOS0, j])) else 1e7,
                     0.05 * np.nanmedian(dvol[IS0:OOS0, j]) if np.isfinite(np.nanmedian(dvol[IS0:OOS0, j])) else 1e7, 1e7) for j in range(6)])
size[COINS.index('HYPEUSDT')] = min(0.025 * np.nanmedian(oih[-24 * 30:, 5]), 0.05 * np.nanmedian(dvol[-24 * 30:, 5]), 1e7)
def side_cost(h, j):
    v = sig_d[h, j] if np.isfinite(sig_d[h, j]) else 0.04; adv = dvol[h, j] if np.isfinite(dvol[h, j]) and dvol[h, j] > 0 else 1e6
    imp = (1.0 + 0.46) * v * np.sqrt(size[j] / 24 / adv)
    return 0.5 * (0.00025 + 0.00017 + hs_s[j] + hs_f[j] + imp)
basis = fc / sc - 1
dec = np.array([h for h in range(T) if hrs[h].hour % 8 == 0])
def run(j, s, a, b, start, end):
    """returns annualised return on 1 unit (in + BFUSD when out), fraction of time in, number of entries"""
    S = sig[s][:, j]; inpos = False; pnl = 0.0; t_in = 0; n = 0; b0 = 0.0
    ds = dec[(dec >= start - 1) & (dec < end - 1)]
    for k, h in enumerate(ds):
        h1 = ds[k + 1] if k + 1 < len(ds) else end - 1                        # next decision hour
        ok = np.isfinite(sc[h, j]) and np.isfinite(fc[h, j]) and np.isfinite(S[h])
        if not inpos and ok and S[h] > a:
            inpos = True; n += 1; b0 = basis[h, j]; pnl -= side_cost(h, j)
        elif inpos and (not ok or S[h] < b):
            inpos = False; bx = basis[h, j] if np.isfinite(basis[h, j]) else b0; pnl += b0 - bx - side_cost(h, j)
        if inpos:
            pnl += ev[h + 1:h1 + 1, j].sum(); t_in += h1 - h
        else: pnl += BF * (h1 - h) / YR
    if inpos:
        bx = basis[end - 1, j] if np.isfinite(basis[end - 1, j]) else b0; pnl += b0 - bx - side_cost(end - 1, j)
    L = end - start
    return pnl * YR / L, t_in / L, n
def run_hold(j, start, end, rule=None):
    """always hold (rule None) or the current rule: Monday 00 UTC, hold if trailing 30-day mean funding > 0"""
    if rule is None: return run(j, 'm30', -9, -9, start, end)
    S = sig['m30'][:, j]; inpos = False; pnl = 0.0; t_in = 0; n = 0; b0 = 0.0
    mons = dec[(dec >= start - 1) & (dec < end - 1)]; mons = [h for h in mons if hrs[h].weekday() == 0 and hrs[h].hour == 0] + [end - 1]
    for k, h in enumerate(mons[:-1]):
        h1 = mons[k + 1]; ok = np.isfinite(sc[h, j]) and np.isfinite(S[h])
        want = ok and S[h] > 0
        if want and not inpos: inpos = True; n += 1; b0 = basis[h, j]; pnl -= side_cost(h, j)
        elif inpos and not want: inpos = False; bx = basis[h, j] if np.isfinite(basis[h, j]) else b0; pnl += b0 - bx - side_cost(h, j)
        if inpos: pnl += ev[h + 1:h1 + 1, j].sum(); t_in += h1 - h
        else: pnl += BF * (h1 - h) / YR
    if inpos: bx = basis[end - 1, j] if np.isfinite(basis[end - 1, j]) else b0; pnl += b0 - bx - side_cost(end - 1, j)
    return pnl * YR / (end - start), t_in / (end - start), n
if __name__ == '__main__':
    A = [0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]; Bx = [-0.05, 0.0, 0.03, 0.05, 0.10]
    rows = []
    for j, c in enumerate(COINS):
        base = {}
        for nm, rule in [('一直持有', None), ('现行规则', 'r30')]:
            for per, s0, e0 in [('IS', IS0, OOS0), ('OOS', OOS0, END)]:
                r, ti, n = run_hold(j, s0, e0, rule); base[(nm, per)] = r
            rows.append(dict(coin=c, signal=nm, a=np.nan, b=np.nan, IS=base[(nm, 'IS')], OOS=base[(nm, 'OOS')], in_IS=np.nan, in_OOS=np.nan, n_IS=np.nan, n_OOS=np.nan))
        for s in sig:
            for a in A:
                for b in Bx:
                    if b > a: continue
                    r1, t1, n1 = run(j, s, a, b, IS0, OOS0); r2, t2, n2 = run(j, s, a, b, OOS0, END)
                    rows.append(dict(coin=c, signal=s, a=a, b=b, IS=r1, OOS=r2, in_IS=t1, in_OOS=t2, n_IS=n1, n_OOS=n2))
        print(c, 'size %.0f万' % (size[j] / 1e4), 'done', flush=True)
    R = pd.DataFrame(rows); R.to_csv('results/POS_ENTRY_EXIT.csv', index=False)
