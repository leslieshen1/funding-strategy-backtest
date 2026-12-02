"""Walk-forward selection over the neg_grid2 configs (same capacity vs all) -> stdout (reproduce.py stores it as results/NEGGRID2_summary.txt)."""
import json, glob, pandas as pd
from collections import Counter
from wf import walk_forward
R = []
for f in sorted(glob.glob('results/NEGGRID2_*.jsonl')):
    for l in open(f): R.append(json.loads(l))
base_cap = lambda c: c.get('oi_frac', 0.05) == 0.05 and c.get('pov', 0.03) == 0.03 and c.get('vol_frac', 0.05) == 0.05
for nm, S in [('same capacity (OI5/POV3/VOL5)', [r for r in R if base_cap(r['cfg'])]), ('all incl. capacity', R)]:
    d = pd.DataFrame([dict(IS=r['IS'], OOS=r['OOS']) for r in S])
    print(nm, 'configs', len(S), 'IS/OOS rank corr %.2f' % d.IS.rank().corr(d.OOS.rank()))
    for look in [90, 180, 365]:
        p, picks = walk_forward(S, '2024-11-01', look)
        print('  walk-forward look %dd: OOS %.0f万, distinct picks %d, most picked %s' % (look, p / 1e4, len(set(picks)), Counter(picks).most_common(1)[0][0]))
