import sys, json, time, shutil, numpy as np
sys.path.insert(0, '.')
import neg2y as G
model = sys.argv[1]; t0 = time.time()
inc, rep = G.income(model); np.save(f'data/inc_{model}.npy', inc.astype(np.float32))
print({k: v for k, v in rep.items() if k != 'months'}, round(time.time() - t0), 's', flush=True)
for nm, kw in [('main', {}), ('oi2.5', {'oi_frac': 0.025})]:
    r = G.run(inc, **kw); h = G.OOS0 - G.IS0
    out = dict(model=model, case=nm, net=r['net'], IS=float(r['cum'][h - 1]), OOS=float(r['cum'][-1] - r['cum'][h - 1]), fund=r['fund'], cost=r['cost'], pair=r['pair'], episodes=r['episodes'], win=r['win'],
               avg_ntl=r['avg_ntl'], max_ntl=r['max_ntl'], end_ntl=r['end_ntl'], traded=r['traded'], maxdd=float((r['cum'] - np.maximum.accumulate(r['cum'])).min()), ic=rep)
    json.dump(out, open(f'data/NEG_{model}_{nm}.json', 'w')); np.savez_compressed(f'data/NEG_{model}_{nm}.npz', cum=r['cum'], ntl=r['ntl'])
    shutil.copyfile(f'data/NEG_{model}_{nm}.json', f'results/NEG_{model}_{nm}.json')
    print(nm, {k: (round(v / 1e4, 1) if isinstance(v, float) and abs(v) > 1e4 else v) for k, v in out.items() if k != 'ic'}, round(time.time() - t0), 's', flush=True)
