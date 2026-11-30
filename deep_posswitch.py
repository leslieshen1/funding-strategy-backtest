"""Positive leg per Leslie's 11-30 rule: start BTC/ETH 50/50, no floor; switch a tranche into another coin only when its expected
advantage over continuing to hold covers close-old + open-new + future-exit costs (x hurdle). Random search over the rule's parameters,
spot-as-collateral account, BFUSD on any idle USDT. Daily P&L saved for walk-forward selection."""
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, '.')
import explore as E
P = E.P; D = E.D; C = E.C; N = len(C); I = E.I; BT = [I['BTCUSDT'], I['ETHUSDT']]
def run(w=30, H=30, hurdle=2.0, wmax=0.1, freq='W-MON', top=50, exit_mult=1.0, start='2024-11-01', end='2026-11-01', bf=0.03, cs=0.5, core='half', cw=30):
    cost = lambda n, d: P.cost(n, d) * cs
    days = P.DAYS[(P.DAYS >= pd.Timestamp(start, tz='UTC')) & (P.DAYS < pd.Timestamp(end, tz='UTC'))]
    reb = set(pd.date_range(start, end, freq=freq, tz='UTC')) | {days[0]}
    Nn = np.zeros(N); out = []; Fw = E.fw[w]
    for d in days:
        b = max(0.0, float(E.B.loc[d])); adv = np.minimum(np.nan_to_num(P.advs.loc[d].values), np.nan_to_num(P.advf.loc[d].values))
        cap = np.minimum(0.025 * np.nan_to_num(P.oi.loc[d].values), 0.05 * adv); tgt = Nn.copy()
        if d in reb or Nn.sum() == 0:
            if Nn.sum() == 0: tgt = np.zeros(N); tgt[BT] = b / 2
            if core == 'dyn':                                                  # BTC/ETH split by trailing funding instead of fixed halves
                fb = np.maximum(np.nan_to_num(E.fw[cw].loc[d].values[BT]), 0) + 1e-6; core_amt = tgt[BT].sum(); tgt[BT] = core_amt * fb / fb.sum()
            F = np.nan_to_num(Fw.loc[d].values, nan=-1); Fb = float(np.mean(F[BT]))
            uni = E.universe(f'top{top}', d) & (adv > 0); uni[BT] = False
            # exits: alt no longer ahead of BTC/ETH by enough -> back to BTC/ETH
            for i in np.nonzero((tgt > 0) & ~np.isin(np.arange(N), BT))[0]:
                x = tgt[i]; c = (cost(np.where(np.arange(N) == i, x, 0), d).sum() + cost(np.where(np.isin(np.arange(N), BT), x / 2, 0), d).sum())
                if (F[i] - Fb) * H / 365 * x < -exit_mult * c * 0 or F[i] <= Fb:
                    tgt[i] = 0; tgt[BT] += x / 2
            # entries: best advantages first
            for i in np.argsort(-np.where(uni, F, -9)):
                if not uni[i] or F[i] <= Fb: break
                x = min(cap[i], wmax * b) - tgt[i]
                if x <= 1e4 or tgt[BT].sum() < x: continue
                c = (cost(np.where(np.isin(np.arange(N), BT), x / 2, 0), d).sum()          # close part of BTC/ETH
                     + 2 * cost(np.where(np.arange(N) == i, x, 0), d).sum()                 # open new + its future exit
                     + cost(np.where(np.isin(np.arange(N), BT), x / 2, 0), d).sum())        # later re-buy BTC/ETH
                if (F[i] - Fb) * H / 365 * x > hurdle * c:
                    tgt[i] += x; tgt[BT] -= x / 2
            tgt = np.maximum(tgt, 0); s = tgt.sum()
            if s > b and s > 0: tgt *= b / s
        if abs(Nn.sum() - b) > 0.05 * b and Nn.sum() > 0: tgt = tgt * (b / max(tgt.sum(), 1))   # follow budget changes (negative leg priority)
        c = float(cost(np.abs(tgt - Nn), d).sum()); Nn = tgt
        r = np.nan_to_num(D.loc[d].values); kk = 0.1 * 0.01 * 1095 / np.where(P.oi.loc[d].values > 0, P.oi.loc[d].values, np.inf)
        fund = float((Nn * r).sum()); own = -float((kk * Nn * Nn).sum() / 365); st = Nn[I['ETHUSDT']] * 0.0224 / 365
        out.append(fund + own - c + st + max(0.0, b - Nn.sum()) * bf / 365)
    return np.array(out), float((Nn[~np.isin(np.arange(N), BT)]).sum() / max(Nn.sum(), 1))
if __name__ == '__main__':
    rng = np.random.default_rng(7); space = dict(w=[7, 14, 30, 60, 90], H=[14, 30, 60, 90], hurdle=[1.0, 1.5, 2.0, 3.0], wmax=[0.05, 0.1, 0.2], freq=['D', 'W-MON', 'MS'], top=[20, 50])
    cfgs = [dict(hurdle=1e9, w=30, H=30, wmax=0.1, freq='W-MON', top=50)] + [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(int(sys.argv[1]))]
    budget_days = pd.date_range('2024-11-01', periods=730, freq='D', tz='UTC'); h = 365
    with open('results/DEEP_POSSWITCH.jsonl', 'a') as fo:
        for cfg in cfgs:
            dly, alt = run(**{k: (int(v) if isinstance(v, (np.integer,)) else (float(v) if isinstance(v, np.floating) else v)) for k, v in cfg.items()})
            bud = E.B.reindex(budget_days[:len(dly)]).values
            IS = dly[:h].sum() / bud[:h].mean(); OOS = dly[h:].sum() / bud[h:].mean() * 365 / (len(dly) - h)
            cfg = {k: (int(v) if isinstance(v, np.integer) else (float(v) if isinstance(v, np.floating) else v)) for k, v in cfg.items()}
            fo.write(json.dumps(dict(cfg=cfg, IS=IS, OOS=OOS, alt_share_end=alt, daily=np.round(dly, 1).tolist())) + '\n'); fo.flush()
            print(cfg, '样本内 %.2f%% 样本外 %.2f%% 期末小币占比 %.0f%%' % (IS * 100, OOS * 100, alt * 100), flush=True)
