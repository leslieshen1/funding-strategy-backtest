"""Negative leg, second parameter study (12-02): entry, exit and capacity rules beyond deep_neg.py.
Same broad-candidate GBDT income as deep_neg.py (r8 < -0.05%/8h, basis <= 0), each config applies its own thresholds.
Baseline = entry 0.10%, basis 0.30%, gate 2x cost, 24h exit, OI 5% / 24h volume 5% / hourly POV 3%.
Parts:
  entry  entry threshold x basis threshold x cost multiple (incl. 1x) and no model gate
  exit   faster exits (latest r8 above -x), basis-convergence exits, max holding time, shorter/longer sum windows
  scale  OI share x hourly participation x 24h-volume share (where does capacity stop paying after impact costs?)
  adds   add-on rules off / looser OI-drop guard
  combo  add-on rules off combined with capacity and exit variants
Writes results/NEGGRID2_<part>.jsonl (resumable; daily P&L kept for walk-forward selection)."""
import os, sys, json, time, itertools, numpy as np
os.environ['ENTRY_THR'] = '0.0005'; os.environ['BASIS_THR'] = '0.0'
sys.path.insert(0, '.')
import neg2y as G
part = sys.argv[1]
inc = np.load('data/inc_broad_gbdt.npy').astype(float)
B = dict(entry=0.001, basis_thr=0.003, mult=2.0, exit_h=24)
def grid():
    if part == 'entry':
        for e, b, m in itertools.product([0.0005, 0.00075, 0.001, 0.0015, 0.002], [0.0, 0.003], [1.0, 2.0]): yield dict(B, entry=e, basis_thr=b, mult=m)
        for e in [0.0005, 0.001]: yield dict(B, entry=e, gate=False)
    if part == 'exit':
        for x in [0.0, 0.0002, 0.0005, 0.001]: yield dict(B, exit_r8=x)
        for x in [-0.002, 0.0, 0.002, 0.005]: yield dict(B, exit_basis=x)
        for x in [48, 168, 336, 720]: yield dict(B, max_hold_h=x)
        for x in [4, 12]: yield dict(B, exit_h=x)
    if part == 'scale':
        for o, p, v in itertools.product([0.05, 0.075, 0.10, 0.15, 0.20], [0.03, 0.05, 0.08], [0.05, 0.10]): yield dict(B, oi_frac=o, pov=p, vol_frac=v)
    if part == 'combo':                                   # add-on guard off x capacity
        for o, p, v in [(0.05, 0.03, 0.05), (0.05, 0.03, 0.10), (0.075, 0.05, 0.10), (0.10, 0.05, 0.10), (0.10, 0.03, 0.05)]:
            yield dict(B, add_rules=False, oi_frac=o, pov=p, vol_frac=v)
        yield dict(B, add_rules=False, exit_basis=0.005); yield dict(B, add_rules=False, mult=1.5)
    if part == 'adds':
        yield dict(B, add_rules=False); yield dict(B, oi_drop=0.8); yield dict(B, oi_drop=0.0)
out = f'results/NEGGRID2_{part}.jsonl'; done = set()
if os.path.exists(out):
    for l in open(out): done.add(json.dumps(json.loads(l)['cfg'], sort_keys=True))
t0 = time.time(); h = G.OOS0 - G.IS0
with open(out, 'a') as fo:
    for cfg in grid():
        key = json.dumps(cfg, sort_keys=True)
        if key in done: continue
        if time.time() - t0 > float(os.environ.get('BUDGET', 520)): break
        r = G.run(inc, **cfg)
        fo.write(json.dumps(dict(cfg=cfg, IS=float(r['cum'][h - 1]), OOS=float(r['cum'][-1] - r['cum'][h - 1]), episodes=r['episodes'], win=r['win'],
                                 avg_ntl=r['avg_ntl'], max_ntl=r['max_ntl'], cost=r['cost'], maxdd=float((r['cum'] - np.maximum.accumulate(r['cum'])).min()),
                                 daily=np.round(r['daily'], 1).tolist())) + '\n'); fo.flush()
print(part, 'rows', sum(1 for _ in open(out)), round(time.time() - t0), 's')
