"""Negative-funding leg, hourly, per PROTOCOL.md section 2 (2-year panel).
Position = sell borrowed coin on spot + long equal-qty USDT-M perp. Income models: r7 (4x3 bucket means, 90d) or GBDT (walk-forward).
All decisions at hour t use data up to the close of hour t-1 plus the settlement that happens at the start of hour t."""
import sys, json, time, os
SIGN = -1.0 if os.environ.get("MIRROR") == "1" else 1.0      # MIRROR=1: positive-funding event leg (buy spot with USDT + short perp)
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from npml import GBDT, spearman

Z = np.load(os.environ.get('PANEL', str(H / 'data' / 'panel.npz')), allow_pickle=True)
COINS = list(Z['coins']); T, N = Z['sc'].shape; S0 = pd.Timestamp(str(Z['start']))
U = {p['fut']: p for p in json.load(open(H / 'data' / 'universe.json'))}
def hidx(d): return int((pd.Timestamp(d, tz='UTC') - S0).total_seconds() // 3600)
IS0, OOS0, END = hidx('2024-11-01'), hidx('2025-11-01'), hidx('2026-11-01')
if os.environ.get('LIVE_END') == '1': END = Z['sc'].shape[0]

def shift(a, k, fill=np.nan):
    out = np.full_like(a, fill, dtype=float); out[k:] = a[:-k]; return out
def ffill2(a):                       # last valid value per column (for coins whose feed has stopped)
    idx = np.where(np.isfinite(a), np.arange(a.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, 0)
def trail(x, w):
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), 0)]); out = np.zeros_like(x, dtype=float); out[w:] = c[w:x.shape[0]] - c[:x.shape[0] - w]; return out

sc, fc, sq, fq, prem, oih = (Z[k].astype(float) for k in ['sc', 'fc', 'sq', 'fq', 'prem', 'oih'])
ev, ivh, r8 = SIGN * Z['ev'].astype(float), Z['ivh'].astype(float), SIGN * np.nan_to_num(Z['r8'].astype(float))
borrow = Z['borrow'] if SIGN > 0 else np.ones(Z['sc'].shape[1], bool); hs_s, hs_f = Z['hs_s'], Z['hs_f']
if os.environ.get('BORROW_EXTRA') == '1' and SIGN > 0:
    # sensitivity only: the borrow list is an end-of-window snapshot, so coins delisted during the window are missing from it.
    # Treating them as borrowable lets the survivor-bias study see what excluding them costs.
    _last = np.array([np.where(np.isfinite(fc[:, n]))[0].max() if np.isfinite(fc[:, n]).any() else -1 for n in range(fc.shape[1])])
    borrow = borrow | (_last < END - 72)
cs_ev = np.cumsum(ev, 0); sum24 = cs_ev - shift(cs_ev, 24, 0.0)                      # settlements in hours t-23..t (known at t)
sc1, fc1, sq1, fq1 = shift(sc, 1), shift(fc, 1), shift(sq, 1), shift(fq, 1)           # last completed hour
basis = SIGN * (fc1 - sc1) / np.where(sc1 > 0, sc1, np.nan)
v24s, v24f = shift(trail(sq, 24), 1, 0.0), shift(trail(fq, 24), 1, 0.0)
ret = np.log(fc / shift(fc, 1)); sig_d = pd.DataFrame(ret).rolling(24 * 14, min_periods=48).std().shift(1).values * np.sqrt(24)
oi1 = shift(oih, 1)
last_fc = ffill2(np.where(fc > 0, fc, np.nan))
last_sc = ffill2(np.where(sc > 0, sc, np.nan))
last_fc1, last_sc1 = shift(last_fc, 1), shift(last_sc, 1)
# The catalogue timestamps are effective dates. It contains no announcement receipt times.
# A missing quote cannot prove that trading ended. A later listing starts a new active interval.
def stopped_contract_hours():
    stopped = np.zeros((T, N), dtype=bool)
    hour_start_ms = S0.value // 10**6 + np.arange(T) * 3_600_000
    for n, coin in enumerate(COINS):
        for listed, ended in sorted(U[coin]['fut_eps']):
            stopped[hour_start_ms >= listed, n] = False
            if ended is not None:
                stopped[hour_start_ms >= ended, n] = True
    return stopped

contract_stopped = stopped_contract_hours()
funding_mark = Z['funding_mark'] if 'funding_mark' in Z else None
valid = np.isfinite(sc1) & np.isfinite(fc1) & (sq1 > 0) & (fq1 > 0) & np.isfinite(sig_d)

# ---------- outcome (training target): funding to the long from t+1 until exit fires (sum24>0) or 168h, plus basis change
def outcomes(hor=168):
    W = sum24 > 0; nxt = np.full((T + 1, N), 10**9, np.int64)
    for u in range(T - 1, -1, -1): nxt[u] = np.where(W[u], u, nxt[u + 1])
    tt = np.arange(T)[:, None]; end = np.minimum(nxt[np.minimum(np.arange(T) + 1, T)], tt + hor); fin = end <= T - 1; e = np.minimum(end, T - 1)
    fund = -(np.take_along_axis(cs_ev, e, 0) - cs_ev)
    bnow = SIGN * (fc - sc) / np.where(sc > 0, sc, np.nan)
    # basis change from the simulated fill (close of hour t) to the exit hour. LABEL_ALIGN=legacy reproduces the pre-12-03 label,
    # which started one hour earlier (close of t-1) and so credited the entry hour's basis move that the engine never earns.
    start = basis if os.environ.get('LABEL_ALIGN') == 'legacy' else bnow
    dbas = np.take_along_axis(bnow, e, 0) - start
    return fund + np.nan_to_num(dbas, nan=0.0), end, fin
Y, ENDH, FIN = outcomes()
ENTRY_THR = float(os.environ.get('ENTRY_THR', '0.001')); BASIS_THR = float(os.environ.get('BASIS_THR', '0.003')); EXIT_R8 = os.environ.get('EXIT_R8')
CAND = (r8 < -ENTRY_THR) & (basis <= -BASIS_THR) & (sum24 < 0) & valid & borrow[None, :]

def features():
    cs = cs_ev; s72 = cs - shift(cs, 72, 0.0); s168 = cs - shift(cs, 168, 0.0)
    neg = sum24 < 0; streak = np.zeros((T, N)); run = np.zeros(N)
    for t in range(T): run = np.where(neg[t], run + 1, 0); streak[t] = np.minimum(run, 720)
    coin = oi1 / np.where(fc1 > 0, fc1, np.nan)
    first = np.argmax(np.isfinite(fc), 0); age = np.minimum(np.arange(T)[:, None] - first[None, :], 2000).astype(float)
    p1 = shift(prem, 1)
    D_ = dict(r8=r8, s24=sum24, s72=s72, s168=s168, streak=streak, basis=basis, dbasis24=basis - shift(basis, 24),
                doi24=np.log(coin / shift(coin, 24)), doi72=np.log(coin / shift(coin, 72)), vratio=np.log((v24f + 1) / (shift(trail(fq, 168), 1, 0.0) / 7 + 1)),
                spot_perp_vol=np.log((v24s + 1) / (v24f + 1)), ret24=np.log(fc1 / shift(fc, 25)), ret72=np.log(fc1 / shift(fc, 73)), sigma=sig_d, age=age,
                breadth=np.repeat((r8 < -0.001).sum(1, keepdims=True), N, 1).astype(float), log_oi=np.log(oi1), interval=pd.DataFrame(np.where(ivh > 0, ivh, np.nan)).ffill().values,
                prem1=p1, prem8=pd.DataFrame(prem).rolling(8, min_periods=6).mean().shift(1).values, prem24=pd.DataFrame(prem).rolling(24, min_periods=18).mean().shift(1).values)
    return {k: np.asarray(v, np.float32) for k, v in D_.items()}

def month_starts(a, b):
    return [hidx(d.strftime('%Y-%m-%d')) for d in pd.date_range(pd.Timestamp(S0 + pd.Timedelta(hours=a)).normalize() + pd.offsets.MonthBegin(0), S0 + pd.Timedelta(hours=b), freq='MS')]

def income(model, look=90 * 24, nmin=500):
    MS = [m for m in month_starts(IS0, END) if IS0 <= m < END] + [T]
    inc = np.full((T, N), np.nan); rep = []
    if model == 'gbdt':
        F = features(); names = list(F); X = np.empty((T, N, len(names)), np.float32)
        for i, k in enumerate(names): X[..., i] = F.pop(k)                      # fill and free one feature at a time (memory)
        del F
    EDG = np.array([0.001, 0.002, 0.005]); BBE = np.array([-0.012, -0.006])
    rb = np.clip(np.digitize(-r8, EDG), 0, 3); bb = np.clip(np.digitize(basis, BBE), 0, 2)
    for i in range(len(MS) - 1):
        M, M2 = MS[i], MS[i + 1]; lo = max(0, M - look)
        sel = CAND[lo:M] & FIN[lo:M] & (ENDH[lo:M] < M) & np.isfinite(Y[lo:M])
        y = Y[lo:M][sel]
        if len(y) < nmin: rep.append(dict(M=M, n=int(len(y)), fit=False)); continue
        if model == 'r7':
            tab = np.full((4, 3), np.nan); r_, b_ = rb[lo:M][sel], bb[lo:M][sel]
            for a in range(4):
                for k in range(3):
                    m = (r_ == a) & (b_ == k)
                    if m.sum() >= 50: tab[a, k] = y[m].mean()
            p = tab[rb[M:M2], bb[M:M2]]
        else:
            Xtr = X[lo:M][sel].astype(float); ql, qh = np.quantile(y, [.01, .99])
            if len(y) > 60000: ix = np.random.default_rng(M).choice(len(y), 60000, replace=False); Xtr, y = Xtr[ix], y[ix]
            g = GBDT(n=150, lr=0.05, depth=3, min_leaf=200).fit(Xtr, np.clip(y, ql, qh))
            p = g.predict(X[M:M2].reshape(-1, X.shape[-1]).astype(float)).reshape(M2 - M, N)
        p = np.where(CAND[M:M2], p, np.nan); inc[M:M2] = p; rep.append(dict(M=M, n=int(len(y)), fit=True))
    s = CAND & FIN & np.isfinite(Y) & np.isfinite(inc); out = dict(model=model, months=rep)
    for nm, a, b in [('IS', IS0, OOS0), ('OOS', OOS0, END)]:
        m = s.copy(); m[:a] = False; m[b:] = False
        out[f'ic_{nm}'] = float(spearman(inc[m], Y[m])) if m.sum() > 100 else None; out[f'rows_{nm}'] = int(m.sum())
    return inc, out

# ---------- engine
FEE = 0.00075                       # per leg per side (RC2: 0.30% round trip over 4 leg-trades)
def leg_cost(x, n, t, spot):        # one leg, notional x traded in hour t
    adv = v24s[t, n] if spot else v24f[t, n]; y = 1.0 if spot else 0.46; hs = hs_s[n] if spot else hs_f[n]
    if not adv > 0: return x * (FEE + hs) * 3
    return x * (FEE + hs + y * np.nan_to_num(sig_d[t, n], nan=0.05) * np.sqrt(x / adv))
def rt_cost_rate(t):                # round-trip cost per unit notional for a typical hourly slice (gate)
    q = 0.03 * np.minimum(sq1[t], fq1[t])
    imp = np.nan_to_num(sig_d[t], nan=0.05) * (1.0 * np.sqrt(q / np.maximum(v24s[t], 1)) + 0.46 * np.sqrt(q / np.maximum(v24f[t], 1)))
    return 2 * (2 * FEE + hs_s + hs_f + imp)

SUMS = {}
def sum_n(nh):
    if nh not in SUMS: SUMS[nh] = cs_ev - shift(cs_ev, nh, 0.0)
    return SUMS[nh]
def run(inc, inv=2e7, usdt=2e7, oi_frac=0.05, vol_frac=0.05, pov=0.03, k=2.0, mult=2.0, cost_mult=1.0, start=IS0, end=END, gate=True, add_rules=True,
        entry=None, basis_thr=None, exit_h=24, oi_drop=0.9, log_from=None,
        exit_r8=None, exit_basis=None, max_hold_h=None, add_mode=None, crash_exit=None, pump_exit=None, crash_trim=None, move_filter=None,
        guard_oi=False):
    """Extra exits (default off, results unchanged): exit_r8 -> lock when the latest settled r8 > -exit_r8;
    exit_basis -> lock when the perp discount has converged to basis > exit_basis; max_hold_h -> lock after that many hours.
    crash_exit=(drop, hours): lock and exit a held coin after a price drop of `drop` (fraction) within `hours` hours of perp close,
      measured from the highest perp close in the last `hours` hours (flash-drop / event-driven risk control).
    crash_trim=(drop, hours, keep): same trigger as crash_exit but only shrinks the target to `keep` of the current notional (partial de-risk).
    move_filter=(move, hours): block new entries and adds when |4h..`hours` move| exceeded `move` (event-driven coins stay out until calm).
    pump_exit=(rise, hours): same for a rise from the lowest close (short-squeeze risk: our long perp is the ADL target when shorts go bankrupt).
    add_mode (replaces the RC2 add guard when set; default None = add_rules behaviour):
      'tol:x'          add while r8 has narrowed by less than a fraction x from the last add (x=0 is RC2's rule)
      'hurdle:m'       adds need predicted income >= m x round-trip cost (entries keep `mult`)
      'size_inc:k[:r]' target = capacity x min(1, predicted income / (k x cost)); ':r' also trims positions above target
      'size_r8:x[:r]'  target = capacity x min(1, -r8 / x)                     ; ':r' also trims positions above target
    guard_oi=True re-applies the pre-registered "stop adding when open interest fell >10% in 8 hours" guard inside the
      size_inc/size_r8 modes (they otherwise replace both RC2 add guards). Default False = behaviour of the archived 12-03 run."""
    tlog = []
    cand = CAND if entry is None else (CAND & (r8 < -entry) & (basis <= -basis_thr))
    sx = sum_n(exit_h)
    q = np.zeros(N); locked = np.zeros(N, bool); last_add_r8 = np.zeros(N); ep_t0 = np.zeros(N, np.int64); peak_px = np.zeros(N)
    pnl = np.zeros(end - start); fund_t = np.zeros(end - start); cost_t = np.zeros(end - start); ntl_t = np.zeros(end - start)
    pc = np.zeros(N); fcn = np.zeros(N); ccn = np.zeros(N); traded = 0.0; episodes = 0; ep_open = np.zeros(N, bool); ep_pnl = np.zeros(N); ep_list = []
    forced = 0                                                          # coin-hours liquidated because the feed had stopped
    # every rule reports how often it fired and how often it actually moved the position; a rule that never moves anything is not tested
    hits = dict(delist_lock=0, crash_exit=0, pump_exit=0, trim_fired=0, trim_cut=0, trim_net_cut=0, trim_half=0, oi_guard_block=0, move_block=0,
                stale_feed_close=0, feed_gap_hold=0, funding_gap_proxy=0)
    for i, t in enumerate(range(start, end)):
        px_f = fc1[t]
        held = q > 0
        mark = np.nan_to_num(last_fc1[t])  # valuation available at the start of the hour
        if held.any():                                                  # funding at the start of hour t on the position held into it
            e = ev[t]; m = held & (e != 0)
            funding_price = mark
            gap_event = m & ~(np.isfinite(px_f) & (px_f > 0))
            if gap_event.any():
                observed = funding_mark[t] if funding_mark is not None else np.full(N, np.nan)
                use_observed = gap_event & np.isfinite(observed) & (observed > 0)
                funding_price = np.where(use_observed, observed, mark)
                hits['funding_gap_proxy'] += int((gap_event & ~use_observed).sum())
            ntl = q * funding_price
            own = k * 0.01 * ntl / np.where(oi1[t] > 0, oi1[t], np.inf) * np.where(ivh[t] > 0, ivh[t], 8) / 8
            f = np.where(m, (-e - own) * ntl, 0.0); fund_t[i] = f.sum(); ep_pnl += f; fcn += f
        # exits / locks
        lock_now = held & ((sx[t] > 0) | contract_stopped[t] | ((r8[t] > -float(EXIT_R8)) if EXIT_R8 is not None else False))
        hits['delist_lock'] += int((held & ~locked & contract_stopped[t]).sum())
        if exit_r8 is not None: lock_now |= held & (r8[t] > -exit_r8)
        if exit_basis is not None: lock_now |= held & (basis[t] > exit_basis)
        if max_hold_h is not None: lock_now |= held & (t - ep_t0 >= max_hold_h)
        if crash_exit is not None:
            drop, hrs = crash_exit
            if hrs: crash_exit_px = np.max(np.where(np.arange(t, max(t - hrs, 0) - 1, -1)[:, None] >= 0, fc1[np.maximum(np.arange(t, max(t - hrs, 0) - 1, -1), 0)], np.nan), axis=0)
            else: crash_exit_px = fc1[t]
            _h = held & ~locked & np.isfinite(crash_exit_px) & (fc1[t] < crash_exit_px * (1 - drop)); hits['crash_exit'] += int(_h.sum()); lock_now |= _h
        if pump_exit is not None:
            rise, hrs = pump_exit; lo = np.nanmin(fc1[max(t - hrs, 0):t + 1], axis=0)
            _h = held & ~locked & np.isfinite(lo) & (fc1[t] > lo * (1 + rise)); hits['pump_exit'] += int(_h.sum()); lock_now |= _h
        locked |= lock_now
        if crash_trim is not None:
            dr_, hrs_, keep_ = crash_trim; px_ = np.nanmax(fc1[max(t - hrs_, 0):t + 1], axis=0)
            trim_now = held & ~lock_now & np.isfinite(px_) & (fc1[t] < px_ * (1 - dr_))
            hits['trim_fired'] += int(trim_now.sum())
        capt = np.minimum(oi_frac * np.nan_to_num(oi1[t]), vol_frac * np.minimum(v24s[t], v24f[t]))
        step = pov * np.nan_to_num(np.minimum(sq1[t], fq1[t]))
        # unwind locked or over-capacity
        cur = q * mark
        am = add_mode.split(':') if add_mode else None
        if am and am[0] in ('size_inc', 'size_r8'):
            sc_ = (np.clip(inc[t] / (float(am[1]) * rt_cost_rate(t) * cost_mult), 0, 1) if am[0] == 'size_inc' else np.clip(-r8[t] / float(am[1]), 0, 1))
            capt_t = np.where(np.isfinite(sc_), capt * np.nan_to_num(sc_), capt)                  # no signal -> keep, never force a trim
            trim = len(am) > 2 and am[2] == 'r'
        else:
            capt_t, trim = capt, False
        red = np.where(locked, np.minimum(cur, step), np.where(cur > (capt_t if trim else capt) * 1.0001, np.minimum(cur - (capt_t if trim else capt), step), 0.0))
        if crash_trim is not None:
            red = np.where(trim_now, np.maximum(red, np.minimum(cur - keep_ * cur, step)), red)
        red = np.where(valid[t], red, 0.0)
        missing_close = ~(np.isfinite(fc[t]) & (fc[t] > 0) & np.isfinite(sc[t]) & (sc[t] > 0))
        gap = held & missing_close & ~contract_stopped[t]
        hits['feed_gap_hold'] += int(gap.sum())
        # At a confirmed stop the research ledger estimates the paired unwind.
        # This is not an exchange fill or proof that the spot loan was returned.
        settlement = held & contract_stopped[t]
        red = np.where(settlement, cur, np.where(missing_close, 0.0, red))
        forced += int(settlement.sum())
        hits['stale_feed_close'] += int(settlement.sum())
        # entries / adds
        add = np.zeros(N)
        if gate:
            ok = cand[t] & ~locked & ~contract_stopped[t] & np.isfinite(inc[t]) & (inc[t] >= mult * rt_cost_rate(t) * cost_mult)
        else:
            ok = cand[t] & ~locked & ~contract_stopped[t]
        if am and am[0] == 'tol':
            ok &= ~held | (r8[t] <= last_add_r8 * (1 - float(am[1])))        # narrowed by less than x since the last add
        elif am and am[0] == 'hurdle':
            ok &= ~held | (np.nan_to_num(inc[t], nan=-1) >= float(am[1]) * rt_cost_rate(t) * cost_mult)
        elif am is None and add_rules:
            ok &= ~held | (r8[t] <= last_add_r8)                         # not narrowed since last add
            doi8 = oi1[t] / np.where(shift_oi8[t] > 0, shift_oi8[t], np.nan)
            ok &= ~held | ~(doi8 < oi_drop)
        if guard_oi and am and am[0] in ('size_inc', 'size_r8'):
            doi8 = oi1[t] / np.where(shift_oi8[t] > 0, shift_oi8[t], np.nan)
            _b = held & (doi8 < oi_drop); hits['oi_guard_block'] += int(_b.sum()); ok &= ~_b
        if move_filter is not None:
            mv_, hrs_ = move_filter
            hi_ = np.nanmax(fc1[max(t - hrs_, 0):t + 1], axis=0); lo_ = np.nanmin(fc1[max(t - hrs_, 0):t + 1], axis=0)
            _b = np.isfinite(hi_) & np.isfinite(lo_) & ((fc1[t] < hi_ * (1 - mv_)) | (fc1[t] > lo_ * (1 + mv_)))
            hits['move_block'] += int((ok & _b).sum()); ok &= ~_b
        room = np.maximum(0.0, capt_t - cur)
        add = np.where(ok, np.minimum(room, step), 0.0)
        add = np.where(missing_close | contract_stopped[t], 0.0, add)  # a simulated trade needs both execution prices
        tot_room = max(0.0, min(inv, usdt) - (cur.sum() - red.sum()))
        if add.sum() > tot_room and add.sum() > 0: add *= tot_room / add.sum()
        dq = (add - red) / np.where(mark > 0, mark, np.nan); dq = np.nan_to_num(dq)
        if crash_trim is not None:
            hits['trim_cut'] += int((trim_now & (red > 0)).sum())        # a trim was attempted
        c = 0.0
        for n in np.nonzero(np.abs(dq) > 0)[0]:
            fill_price = mark[n] if settlement[n] else fc[t, n]
            x = abs(dq[n]) * fill_price
            cc = (leg_cost(x, n, t, True) + leg_cost(x, n, t, False)) * cost_mult
            c += cc; ep_pnl[n] -= cc; ccn[n] += cc; traded += x
        cost_t[i] = c
        newly = (q == 0) & (dq > 0); episodes += int(newly.sum()); ep_open |= newly
        ep_t0 = np.where(newly, t, ep_t0)
        last_add_r8 = np.where(add > 0, r8[t], last_add_r8)
        q_before = q.copy()
        q = np.where(settlement, 0.0, np.maximum(0.0, q + dq))
        if crash_trim is not None and trim_now.any():                   # measure what actually happened to the position this round
            fell = trim_now & (q < q_before - 1e-12)
            hits['trim_net_cut'] += int(fell.sum())
            hits['trim_half'] += int((trim_now & (q_before > 0) & (q <= keep_ * q_before + 1e-12)).sum())
        closed = ep_open & (q <= 1e-12)
        for n in np.nonzero(closed)[0]: ep_list.append(ep_pnl[n]); ep_pnl[n] = 0.0
        ep_open &= ~closed; locked &= q > 0
        # mark-to-market of the pair over hour t (close t-1 -> close t)
        dp = SIGN * (np.nan_to_num(last_fc[t] - last_fc1[t]) - np.nan_to_num(last_sc[t] - last_sc1[t]))   # across a gap the move is booked when the feed returns
        mtm = np.where(settlement, 0.0, q_before * dp); ep_pnl += mtm; pc += mtm          # trades execute at the close of hour t: new qty has no MTM in hour t, sold qty bears it
        pnl[i] = fund_t[i] - c + mtm.sum(); ntl_t[i] = (q * np.nan_to_num(last_fc[t])).sum()
        if log_from is not None and t >= log_from:
            held_now = np.nonzero(q > 0)[0]
            tlog.append(dict(t=int(t), targets={COINS[n]: float(q[n]) for n in held_now}, opened=[COINS[n] for n in np.nonzero(newly)[0]],
                             locked=[COINS[n] for n in np.nonzero(locked & (q > 0))[0]], adds=[COINS[n] for n in np.nonzero(add > 0)[0]], marks={COINS[n]: float(last_fc[t, n]) for n in held_now}))
    cum = np.cumsum(pnl)
    daily = np.add.reduceat(pnl, np.arange(0, len(pnl), 24))
    if log_from is not None: return dict(tlog=tlog, cum=np.cumsum(pnl), ntl=ntl_t, hits=hits, forced_exits=forced)
    return dict(daily=daily, cum=cum, ntl=ntl_t, fund=fund_t.sum(), cost=cost_t.sum(), pair=float(cum[-1] - fund_t.sum() + cost_t.sum()), net=float(cum[-1]), traded=traded,
                episodes=episodes, win=float(np.mean(np.array(ep_list) > 0)) if ep_list else None, end_ntl=float(ntl_t[-1]), avg_ntl=float(ntl_t.mean()), max_ntl=float(ntl_t.max()), pair_coin=pc, fund_coin=fcn, cost_coin=ccn,
                hourly=cum, hits=hits, forced_exits=forced)
shift_oi8 = shift(oih, 9)
