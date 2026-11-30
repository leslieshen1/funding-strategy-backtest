"""把原始文件拼成统一小时面板。不补任何缺失值。
输出：
  panel_1h.parquet   每对 × 每小时一行（2024-10-01 → 2026-11-01，不含终点）
  funding.parquet    每次资金费结算一行
  universe.csv       币池（含已下架）
可交易标记 tradable = 两腿都在上市期内 且 两腿 K 线都存在、complete、成交量 > 0。"""
import sys,os,json,numpy as np,pandas as pd
D=sys.argv[1]; OUT=sys.argv[2]
A,B=1727740800000,1793491200000; H=3600000
hours=np.arange(A,B,H)
U=pd.read_csv(f'{D}/universe.csv',dtype=str)
U['pair_id']=U.base+'|'+U.perp_symbol
def rd(p,cols=None):
    return pd.read_parquet(p,columns=cols) if os.path.exists(p) else None
def kl(kind,iid,prefix,cols):
    d=rd(f'{D}/dh/{kind}/{iid.replace(":","_")}.parquet')
    if d is None or not len(d): return pd.DataFrame({'hour_ms':hours})
    d=d.rename(columns={'open_time_ms':'hour_ms'}).drop_duplicates('hour_ms',keep='last')
    d=d[[ 'hour_ms']+cols].rename(columns={c:f'{prefix}_{c}' for c in cols})
    return d
parts=[];F=[]
for _,r in U.iterrows():
    g=pd.DataFrame({'hour_ms':hours})
    g=g.merge(kl('spot',r.spot_id,'spot',['open','high','low','close','quote_volume','trade_count','complete']),on='hour_ms',how='left')
    g=g.merge(kl('perp',r.perp_id,'perp',['open','high','low','close','quote_volume','trade_count','complete']),on='hour_ms',how='left')
    g=g.merge(kl('premium',r.perp_id,'premium',['close']),on='hour_ms',how='left')
    m=rd(f'{D}/bv/mark/{r.perp_symbol}.parquet')
    if m is not None and len(m): g=g.merge(m.rename(columns={'open_time_ms':'hour_ms','high':'mark_high','low':'mark_low','close':'mark_close'})[['hour_ms','mark_high','mark_low','mark_close']],on='hour_ms',how='left')
    else: g[['mark_high','mark_low','mark_close']]=np.nan
    o=rd(f'{D}/bv/oi/{r.perp_symbol}.parquet')
    if o is not None and len(o): g=g.merge(o[['hour_ms','oi_last','oi_value_last','n_samples']].rename(columns={'n_samples':'oi_n_samples'}),on='hour_ms',how='left')
    else: g[['oi_last','oi_value_last','oi_n_samples']]=np.nan
    ss,se=int(r.spot_start_ms),(int(r.spot_end_ms) if isinstance(r.spot_end_ms,str) and r.spot_end_ms else B)
    ps,pe=int(r.perp_start_ms),(int(r.perp_end_ms) if isinstance(r.perp_end_ms,str) and r.perp_end_ms else B)
    # 上市期：该小时整段都在上市期内
    g['spot_listed']=(g.hour_ms>=ss)&(g.hour_ms+H<=se)
    g['perp_listed']=(g.hour_ms>=ps)&(g.hour_ms+H<=pe)
    ok=lambda p: g[f'{p}_close'].notna()&(g[f'{p}_complete']==True)&(g[f'{p}_quote_volume']>0)
    g['tradable']=g.spot_listed&g.perp_listed&ok('spot')&ok('perp')
    # 价格是沿用的（零成交小时，交易所把开高低收填成上一笔收盘价）：只能用来给已有持仓估值，不能用于信号、入场或成交
    for p in ('spot','perp'): g[f'{p}_stale']=g[f'{p}_close'].notna()&~(g[f'{p}_quote_volume']>0)
    g.insert(0,'pair_id',r.pair_id)
    parts.append(g)
    f=rd(f'{D}/dh/funding/{r.perp_id.replace(":","_")}.parquet')
    if f is not None and len(f): f=f.copy(); f.insert(0,'pair_id',r.pair_id); f.insert(1,'perp_symbol',r.perp_symbol); F.append(f)
P=pd.concat(parts,ignore_index=True)
for c in ['spot_complete','perp_complete']: P[c]=P[c].astype('boolean')
for c in ['spot_trade_count','perp_trade_count']: P[c]=pd.to_numeric(P[c],errors='coerce').astype('Int64')
os.makedirs(OUT,exist_ok=True)
P.to_parquet(f'{OUT}/panel_1h.parquet',index=False,compression='zstd')
FF=pd.concat(F,ignore_index=True)
LU=U.set_index('pair_id'); ps=FF.pair_id.map(LU.perp_start_ms.astype(float)); pe=FF.pair_id.map(pd.to_numeric(LU.perp_end_ms,errors='coerce')).fillna(B)
FF['in_perp_listing']=(FF.funding_ts_ms>ps)&(FF.funding_ts_ms<=pe)  # 结算时刻在永续上市期内；下架后的结算不可持有，回测须排除
FF.to_parquet(f'{OUT}/funding.parquet',index=False,compression='zstd')
U.to_csv(f'{OUT}/universe.csv',index=False)
print('panel',P.shape,'funding',FF.shape)
