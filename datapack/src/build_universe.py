"""币池：币安 USDT 现货 × USDT 本位永续，同一标的，且两者在窗口内都有上市期（含已下架）。"""
import json,csv,sys
RAW=sys.argv[1]; OUT=sys.argv[2]
A,B=1727740800000,1793491200000  # 2024-10-01（含一个月预热）→ 2026-11-01
P=[r for r in json.load(open(RAW+'/instruments_perp.json')) if r['market_group']=='perpetual' and r['quote_asset']=='USDT']
S=json.load(open(RAW+'/instruments_spot.json'))
def ep(r):
    e=[x for x in r['episodes'] if x['start_ms']<B and (x['end_ms'] is None or x['end_ms']>A)]
    return e
def base(r): return next(l for l in r['legs'] if l['role']=='base')
pu,su={},{}
for r in P:
    if ep(r): pu.setdefault(base(r)['underlying_id'],[]).append(r)
for r in S:
    if ep(r): su.setdefault(r['underlying_id'],[]).append(r)
rows=[]
for u in sorted(set(pu)&set(su)):
    for p in pu[u]:
        for s in su[u]:
            pe,se=ep(p)[0],ep(s)[0]
            rows.append(dict(underlying=u,base=p['base_code'],perp_id=p['instrument_id'],perp_symbol=p['exchange_symbol'],perp_units=base(p)['units'],
              perp_status=p['status'],perp_start_ms=pe['start_ms'],perp_end_ms=pe['end_ms'] or '',spot_id=s['instrument_id'],spot_symbol=s['exchange_symbol'],
              spot_units=base(s)['units'],qty_ratio=str(float(base(p)['units'])/float(base(s)['units'])),spot_status=s['status'],spot_start_ms=se['start_ms'],spot_end_ms=se['end_ms'] or '',base_leg_state=base(p)['state']))
with open(OUT,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'pairs')
