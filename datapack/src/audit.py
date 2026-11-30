"""数据覆盖审计：只读 panel/funding，输出 AUDIT.json 和每对的覆盖表 coverage_by_pair.csv。"""
import sys,json,numpy as np,pandas as pd
O=sys.argv[1]; H=3600000
IS0,IS1,OS1=1730419200000,1761955200000,1793491200000   # 2024-11-01, 2025-11-01, 2026-11-01
cols=['pair_id','hour_ms','spot_close','perp_close','spot_complete','perp_complete','spot_quote_volume','perp_quote_volume','mark_close','premium_close','oi_last','oi_n_samples','spot_listed','perp_listed','tradable']
P=pd.read_parquet(f'{O}/panel_1h.parquet',columns=cols); F=pd.read_parquet(f'{O}/funding.parquet'); U=pd.read_csv(f'{O}/universe.csv',dtype=str)
P=P[P.spot_listed&P.perp_listed]
X=pd.DataFrame({'pair_id':P.pair_id.astype('category'),
  'seg':pd.Categorical(np.where(P.hour_ms<IS0,'warmup',np.where(P.hour_ms<IS1,'in_sample','out_of_sample'))),
  'spot_missing':P.spot_close.isna(),'perp_missing':P.perp_close.isna(),
  'spot_incomplete':P.spot_close.notna()&(P.spot_complete.fillna(False)!=True),'perp_incomplete':P.perp_close.notna()&(P.perp_complete.fillna(False)!=True),
  'spot_zero_vol':P.spot_close.notna()&~(P.spot_quote_volume>0),'perp_zero_vol':P.perp_close.notna()&~(P.perp_quote_volume>0),
  'mark_missing':P.mark_close.isna(),'premium_missing':P.premium_close.isna(),'oi_missing':P.oi_last.isna(),
  'oi_hours_lt12_samples':P.oi_n_samples.notna()&(P.oi_n_samples<12),'tradable':P.tradable.astype(bool),'hour_ms':P.hour_ms})
del P
res={}
res['pairs']=int(U.shape[0])
res['pair_status']={'spot':U.spot_status.value_counts().to_dict(),'perp':U.perp_status.value_counts().to_dict()}
res['delisted_in_window']={'spot':int((U.spot_end_ms.notna()&(U.spot_end_ms.astype(float)<OS1)).sum()),'perp':int((U.perp_end_ms.notna()&(U.perp_end_ms.astype(float)<OS1)).sum())}
flags=['spot_missing','perp_missing','spot_incomplete','perp_incomplete','spot_zero_vol','perp_zero_vol','mark_missing','premium_missing','oi_missing','oi_hours_lt12_samples','tradable']
sg=X.groupby('seg',observed=True)[flags].mean()
seg={s:{'pairs_listed':int(X[X.seg==s].pair_id.nunique()),'pair_hours':int((X.seg==s).sum()),**{k:round(float(v),5) for k,v in sg.loc[s].items()}} for s in sg.index}
res['by_segment_listed_hours']=seg
# 资金费
F=F.sort_values(['pair_id','funding_ts_ms'])
res['funding_rows']=int(len(F))
res['funding_interval_hours_dist']=F.interval_hours.value_counts().sort_index().to_dict()
ch=F.groupby('pair_id').interval_hours.apply(lambda s:int((s.diff().fillna(0)!=0).sum()))
res['pairs_with_interval_change']=int((ch>0).sum())
F['gap_h']=F.groupby('pair_id').funding_ts_ms.diff()/H
F['late']=F.gap_h>F.interval_hours.astype(float)*1.01
res['funding_gaps_longer_than_interval']=int(F.late.sum())
res['funding_rate_type']=F.rate_type.value_counts().to_dict(); res['funding_post_delisting']=int(F.post_delisting.fillna(False).sum())
res['funding_interval_source']=F.interval_source.value_counts().to_dict()
# 修订
cov=X.groupby('pair_id',observed=True).agg(listed_hours=('hour_ms','size'),first_listed=('hour_ms','min'),last_listed=('hour_ms','max'),
    tradable_share=('tradable','mean'),spot_missing=('spot_missing','mean'),perp_missing=('perp_missing','mean'),
    spot_zero_vol=('spot_zero_vol','mean'),mark_missing=('mark_missing','mean'),oi_missing=('oi_missing','mean')).reset_index()
cov['pair_id']=cov.pair_id.astype(str)
cov=cov.merge(U[['pair_id','spot_status','perp_status','spot_end_ms','perp_end_ms']],on='pair_id',how='left')
cov.to_csv(f'{O}/coverage_by_pair.csv',index=False)
res['pairs_tradable_share_lt_50pct']=int((cov.tradable_share<0.5).sum())
res['pairs_mark_missing_gt_5pct']=int((cov.mark_missing>0.05).sum()); res['pairs_oi_missing_gt_5pct']=int((cov.oi_missing>0.05).sum())
res['worst_pairs_tradable']=cov.nsmallest(10,'tradable_share')[['pair_id','listed_hours','tradable_share','spot_missing','perp_missing','spot_zero_vol']].to_dict('records')
json.dump(res,open(f'{O}/AUDIT.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(res,ensure_ascii=False,indent=1,default=str)[:6000])
