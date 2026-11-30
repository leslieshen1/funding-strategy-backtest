"""Consistency checks on the reproduced results (run after the pipeline): accounting identities, budget limits, hedge, data pack hash."""
import json, hashlib, os, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def test_negative_identity():
    for f in (ROOT / 'results').glob('NEG_*_main.json'):
        j = json.load(open(f)); zf = Path(str(f).replace('results', 'data').replace('.json', '.npz'))
        if zf.exists():
            z = np.load(zf); assert abs(z['cum'][-1] - j['net']) < 1.0, f                 # cumulative P&L = reported net
        assert abs(j['fund'] - j['cost'] + j['pair'] - j['net']) < 1.0, f                 # funding - costs + pair price P&L = net
def test_income_decomposition():
    d = pd.read_csv(ROOT / 'results' / 'INCOME_DECOMPOSITION.csv')
    assert (abs(d.neg + d.pos + d.bfusd - d.total) <= 2).all()                            # three income sources add up to the total (rounding)
def test_positive_within_budget():
    o = pd.read_csv(ROOT / 'results' / 'FINAL_POS_DAILY.csv', index_col=0)
    assert (o.ntl <= o.budget * 1.0001 + 1).all()                                        # spot bought never exceeds the USDT left by the negative leg
def test_datapack_hash():
    dp = Path(os.environ.get('DATAPACK', ROOT.parent.parent / 'datapack' / 'binance-2y-v1'))
    if not (dp / 'MANIFEST.json').exists(): return
    m = json.load(open(dp / 'MANIFEST.json'))
    for name in ['funding.parquet']:
        h = hashlib.sha256(open(dp / name, 'rb').read()).hexdigest(); assert h == m['files'][name]['sha256'], name
if __name__ == '__main__':
    for t in [test_negative_identity, test_income_decomposition, test_positive_within_budget, test_datapack_hash]: t(); print('ok', t.__name__)
