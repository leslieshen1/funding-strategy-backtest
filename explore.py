"""Positive-leg deep grid on the 2-year panel. Metric: return on the USDT allocated to the positive leg (budget B = 20M - negative margin),
including BFUSD on margin/idle, staking on the spot leg, borrow interest when levered. Every configuration is reported (no cherry-picking)."""
import sys, itertools, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
import pos2y as P
B = pd.read_csv('data/pos_budget.csv', index_col=0, parse_dates=True).iloc[:, 0]
D = P.D; C = P.COINS; N = len(C); I = {c: i for i, c in enumerate(C)}
OCC = lambda lev, buffer=0.25: 1 + (1 / lev) * (1 + buffer)
fw = {w: D.rolling(w, min_periods=int(w * .8)).mean().shift(1) * 365 for w in [7, 14, 30, 60, 90]}
pw = (D > 0).rolling(90, min_periods=60).mean().shift(1)
vol30 = P.advf.rolling(30, min_periods=20).mean()
SPX = P.onD(P.daily(P.Z['sc'], 'last')); FPX = P.px                       # daily spot / perp closes (basis P&L of the hedge)
_bas = (FPX - SPX) / SPX
SAT = ['LINKUSDT', 'DOGEUSDT', 'SUIUSDT', 'LTCUSDT', 'BNBUSDT', 'AAVEUSDT']
STAKE = {'ETHUSDT': 0.0224, 'SOLUSDT': 0.0452}
def _wbeth():
    import glob
    k = pd.concat([pd.read_csv(f, header=None) for f in sorted(glob.glob(str(P.H / 'data' / 'wbeth' / 'WBETHETH_*.csv')))]); k = k[pd.to_numeric(k[0], errors='coerce').notna()]
    t = k[0].astype('int64'); t = np.where(t >= 1e14, t // 1000, t); c = pd.Series(k[4].astype(float).values, index=pd.to_datetime(t, unit='ms', utc=True))
    return c.resample('D').last().pct_change().reindex(P.DAYS).fillna(0.0)
try: WBETH_RET = _wbeth()
except Exception: WBETH_RET = None
mask = lambda names: np.isin(np.arange(N), [I[c] for c in names if c in I])
def universe(kind, d):
    if kind == 'btceth': return mask(['BTCUSDT', 'ETHUSDT'])
    if kind == 'btceth+sat': return mask(['BTCUSDT', 'ETHUSDT'] + SAT)
    v = vol30.loc[d].values; k = int(kind[3:]); r = np.argsort(-np.nan_to_num(v, nan=-1)); u = np.zeros(N, bool); u[r[:k]] = True; return u & np.isfinite(v)
def sim(uni='btceth', filt=None, weight='cap', freq='MS', oi_cap=0.025, adv_cap=0.05, build=0.02, buffer=0.25, lev=3.0, borrow_lev=1.0, borrow_rate=0.06, lev_when=None, bf=0.03, stake=True, cost_mult=1.0, start='2024-11-01', end='2026-11-01', exit_thr=None, coll=None, basis_pnl=True, unwind=True):
    """basis_pnl: hedge P&L from the spot-perp basis move on the notional held through the day (long spot, short perp).
    unwind: charge the cost of closing everything on the last day. Both on by default since 12-03 (Codex review)."""
    days = P.DAYS[(P.DAYS >= pd.Timestamp(start, tz='UTC')) & (P.DAYS < pd.Timestamp(end, tz='UTC'))]
    reb = set(pd.date_range(start, end, freq=freq, tz='UTC')) | {days[0]}
    Nn = np.zeros(N); w = np.zeros(N); out = []
    for d in days:
        b = max(0.0, float(B.loc[d])); L = borrow_lev if (lev_when is None or lev_when(d)) else 1.0
        bud = b * L / OCC(lev, buffer)
        if coll is not None:                                                    # borrowed coins (haircut applied) cover the short-perp margin first
            cc = float(coll.get(d, 0.0)); need = (1 / lev) * (1 + buffer)
            bud = b * L if need * b * L <= cc else (b * L + cc) / (1 + need)      # L > 1: borrowed USDT also buys spot (spot is the margin)
        adv = np.minimum(np.nan_to_num(P.advs.loc[d].values), np.nan_to_num(P.advf.loc[d].values)); cap = np.minimum(oi_cap * np.nan_to_num(P.oi.loc[d].values), adv_cap * adv)
        if d in reb:
            u = universe(uni, d) & (adv > 0)
            if filt is not None:
                fwin, thr, pmin = filt; fv = np.nan_to_num(fw[fwin].loc[d].values, nan=-1)
                u &= (fv > thr) | ((Nn > 1e4) & (fv > (exit_thr if exit_thr is not None else thr)))
                if pmin: u &= np.nan_to_num(pw.loc[d].values) > pmin
            if isinstance(weight, float):
                w = np.zeros(N); w[I['BTCUSDT']] = weight; w[I['ETHUSDT']] = 1 - weight; w = w * u
            elif weight == 'invvol':
                vol = np.nan_to_num(P.sig.loc[d].values, nan=1.0); w = u / np.maximum(vol, 1e-3)
            else:
                w = u * (cap if weight == 'cap' else (1.0 if weight == 'eq' else np.maximum(np.nan_to_num(fw[30].loc[d].values), 0)))
            w = w / w.sum() if w.sum() > 0 else w * 0
        tgt = np.minimum(w * bud, cap)
        for _ in range(4):
            room = np.where(w > 0, cap - tgt, 0); left = bud - tgt.sum()
            if left <= 1 or room.sum() <= 0: break
            tgt += np.minimum(room, left * room / room.sum())
        lim = build * adv; new = Nn + np.clip(tgt - Nn, -np.maximum(lim, Nn * (adv <= 0)), lim)
        prev_eth = Nn[I['ETHUSDT']]; Nprev = Nn.copy()
        c = float(P.cost(np.abs(new - Nn), d).sum()) * cost_mult; Nn = new
        r = np.nan_to_num(D.loc[d].values); kk = 0.1 * 0.01 * 1095 / np.where(P.oi.loc[d].values > 0, P.oi.loc[d].values, np.inf)
        fund = float((Nn * r).sum()); own = -float((kk * Nn * Nn).sum() / 365)
        if basis_pnl:                                                         # long spot / short perp: gains when the perp premium falls
            db = np.nan_to_num((_bas.loc[d] - _bas.shift(1).loc[d]).values) if d in _bas.index else np.zeros(N)
            fund += float(-(Nprev * db).sum())
        if stake == 'wbeth':                                                  # ETH leg held as WBETH: realised WBETH/ETH ratio change (staking + depeg), 0.10% per unit traded
            st = Nn[I['ETHUSDT']] * float(WBETH_RET.loc[d]) - abs(new[I['ETHUSDT']] - prev_eth) * 0.001 if WBETH_RET is not None else 0.0
        else:
            st = sum(Nn[I[c]] * y for c, y in STAKE.items() if c in I) / 365 if stake else 0.0
        if coll is not None:
            mu = max(0.0, Nn.sum() * (1 / lev) * (1 + buffer) - float(coll.get(d, 0.0))); margin = mu; idle = max(0.0, b * L - Nn.sum() - mu)
        else:
            margin = Nn.sum() * (OCC(lev, buffer) - 1); idle = max(0.0, b * L - Nn.sum() * OCC(lev, buffer))
        bfi = (margin + idle) * bf / 365; bor = -max(0.0, Nn.sum() - b) * borrow_rate / 365        # interest only on USDT actually borrowed
        out.append((d, fund + own - c, fund, c, st, bfi, bor, Nn.sum(), b))
    if unwind and out and Nn.sum() > 0:                                       # close everything on the last day
        cu = float(P.cost(np.abs(Nn), days[-1]).sum()) * cost_mult; d_, tr_, f_, c_, *rest = out[-1]; out[-1] = (d_, tr_ - cu, f_, c_ + cu, *rest)
    o = pd.DataFrame(out, columns=['day', 'trade', 'fund', 'cost', 'stake', 'bf', 'borrow', 'ntl', 'budget']).set_index('day'); o['total'] = o.trade + o.stake + o.bf + o.borrow
    return o
def summ(o):
    r = {}
    for nm, a, b in [('IS', '2024-11-01', '2025-10-31'), ('OOS', '2025-11-01', '2026-10-31')]:
        x = o.loc[a:b]; n = len(x); bb = x.budget.mean()
        r[nm] = x.total.sum() / bb * 365 / n; r[nm + '_trade'] = x.trade.sum() / bb * 365 / n
    r['worst30'] = float(o.total.rolling(30).sum().min() / o.budget.mean()); r['ntl'] = float(o.ntl.mean())
    return r
if __name__ == '__main__':
    part = sys.argv[1]; rows = []
    btc30 = lambda thr: (lambda d: float(fw[30].loc[d, ['BTCUSDT', 'ETHUSDT']].mean()) > thr)
    if part == 'select':
        unis = ['btceth', 'btceth+sat', 'top10', 'top20', 'top40']
        filts = [None, (30, 0.0, 0), (30, 0.03, 0), (90, 0.03, 0.7), (14, 0.0, 0), (60, 0.0, 0)]
        for u, f, wgt, fq in itertools.product(unis, filts, ['cap', 'eq'], ['MS', 'W-MON']):
            if u == 'btceth' and wgt == 'eq' and f is None and fq == 'W-MON': continue
            s = summ(sim(uni=u, filt=f, weight=wgt, freq=fq, stake=False, bf=0.0)); rows.append(dict(uni=u, filt=str(f), weight=wgt, freq=fq, **s))
            print(rows[-1]['uni'], rows[-1]['filt'], wgt, fq, 'IS %.2f%% OOS %.2f%%' % (s['IS'] * 100, s['OOS'] * 100), flush=True)
    if part == 'enhance':
        base = dict(uni='btceth', weight='cap', freq='MS')
        cases = [('基准：BTC/ETH 一直持有，无增强', dict(stake=False, bf=0.0)), ('+ BFUSD 保证金/闲置计息 3%', dict(stake=False)), ('+ ETH 质押 2.24%', dict()),
                 ('+ 挂单（成本减半）', dict(cost_mult=0.5)), ('全部增强，空单 2x', dict(cost_mult=0.5, lev=2.0)), ('全部增强，空单 5x', dict(cost_mult=0.5, lev=5.0)),
                 ('全部增强 + 借 U 2 倍（6%）一直开', dict(cost_mult=0.5, borrow_lev=2.0)), ('全部增强 + 借 U 2 倍（6%）仅当 30 天费率 > 9%', dict(cost_mult=0.5, borrow_lev=2.0, lev_when=btc30(0.09))),
                 ('全部增强 + 借 U 3 倍（6%）仅当 30 天费率 > 9%', dict(cost_mult=0.5, borrow_lev=3.0, lev_when=btc30(0.09))), ('全部增强 + 借 U 2 倍（4%）仅当 30 天费率 > 7%', dict(cost_mult=0.5, borrow_lev=2.0, borrow_rate=0.04, lev_when=btc30(0.07))),
                 ('全部增强，加卫星大币（LINK/DOGE/SUI/LTC/BNB/AAVE，30 天费率 > 0）', dict(cost_mult=0.5, uni='btceth+sat', filt=(30, 0.0, 0))),
                 ('对照：全部放 BFUSD', None)]
        for nm, kw in cases:
            if kw is None:
                rows.append(dict(case=nm, IS=0.03, OOS=0.03, worst30=0.0, ntl=0.0)); print(nm, '3.00% / 3.00%'); continue
            s = summ(sim(**{**base, **kw})); rows.append(dict(case=nm, **s)); print(f"{nm:52s} IS {s['IS']*100:5.2f}%  OOS {s['OOS']*100:5.2f}%  (交易部分 {s['IS_trade']*100:5.2f}% / {s['OOS_trade']*100:5.2f}%)  最差30天 {s['worst30']*100:5.2f}%", flush=True)
    pd.DataFrame(rows).to_csv(f'results/EXPLORE_{part}.csv', index=False)
