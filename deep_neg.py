"""Negative-leg parameter surface. Income predictions computed once on a broad candidate set (r8 < -0.05%/8h, basis <= 0);
each configuration then applies its own thresholds. Writes daily P&L for every configuration (for walk-forward selection)."""
import os, sys, json, time, itertools, numpy as np
os.environ['ENTRY_THR'] = '0.0005'; os.environ['BASIS_THR'] = '0.0'
sys.path.insert(0, '.')
import neg2y as G
part = sys.argv[1]; model = sys.argv[2] if len(sys.argv) > 2 else 'gbdt'
f = f'data/inc_broad_{model}.npy'
if os.path.exists(f): inc = np.load(f).astype(float)
else: inc, rep = G.income(model); np.save(f, inc.astype(np.float32)); print({k: v for k, v in rep.items() if k != 'months'}, flush=True)
grids = {
 'core': dict(entry=[0.00075, 0.001, 0.0015], basis_thr=[0.0, 0.0015, 0.003], mult=[1.5, 2.0, 3.0], exit_h=[24]),
 'exit': dict(entry=[0.001], basis_thr=[0.003], mult=[2.0], exit_h=[8, 48, 72, 120]),
 'cap': dict(entry=[0.001], basis_thr=[0.003], mult=[2.0], exit_h=[24], oi_frac=[0.025, 0.1], pov=[0.015, 0.03, 0.05]),
}[part]
keys = list(grids); out = f'results/DEEPNEG_{part}_{model}.jsonl'; done = set()
if os.path.exists(out):
    for l in open(out): done.add(json.dumps(json.loads(l)['cfg'], sort_keys=True))
t0 = time.time(); h = G.OOS0 - G.IS0
with open(out, 'a') as fo:
    for vals in itertools.product(*[grids[k] for k in keys]):
        cfg = dict(zip(keys, vals)); key = json.dumps(cfg, sort_keys=True)
        if key in done: continue
        if time.time() - t0 > float(os.environ.get('BUDGET', 540)): break
        r = G.run(inc, **cfg)
        fo.write(json.dumps(dict(cfg=cfg, IS=float(r['cum'][h - 1]), OOS=float(r['cum'][-1] - r['cum'][h - 1]), episodes=r['episodes'], win=r['win'], avg_ntl=r['avg_ntl'],
                                 maxdd=float((r['cum'] - np.maximum.accumulate(r['cum'])).min()), daily=np.round(r['daily'], 1).tolist())) + '\n'); fo.flush()
print(part, model, 'rows', sum(1 for _ in open(out)), round(time.time() - t0), 's')
