"""从 Aurabit datahub 拉 1h K 线（现货 trade、永续 trade、永续 premium）和资金费结算。可续跑：已完成的文件跳过。
key 从 ~/.datahub/api_key 读取，不写入任何输出。"""
import json,urllib.request,urllib.parse,time,sys,os,csv,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
import pandas as pd
key_home = os.environ.get('LESLIE_HOME') or os.path.expanduser('~')
with open(os.path.join(key_home, '.datahub', 'api_key')) as key_file:
    KEY = key_file.read().strip()
BASE='https://datahub.aurabitcapital.space'
START,END='2024-10-01T00:00:00Z','2026-11-01T00:00:00Z'
OUT=sys.argv[1]; UNI=sys.argv[2]; BUDGET=float(sys.argv[3]) if len(sys.argv)>3 else 540; NT=int(sys.argv[4]) if len(sys.argv)>4 else 12
t0=time.time()
def get(path,**q):
    url=BASE+path+'?'+urllib.parse.urlencode({k:v for k,v in q.items() if v is not None})
    for a in range(8):
        try:
            r=urllib.request.urlopen(urllib.request.Request(url,headers={'Authorization':'Bearer '+KEY}),timeout=120); return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in(429,500,502,503,504): time.sleep(3*(a+1)); continue
            raise RuntimeError(f'{e.code} {path} {q.get("instrument")} {e.read()[:200]}')
        except Exception: time.sleep(3*(a+1))
    raise RuntimeError('fail '+url)
def allpages(path,**q):
    rows,unav,cur=[],[],None
    while True:
        r=get(path,cursor=cur,limit=10000,**q); rows+=r['data']; unav+=r.get('unavailable') or []
        cur=r.get('next_cursor')
        if not cur: return rows,unav
KC=['open_time_ms','open','high','low','close','volume','quote_volume','trade_count','taker_buy_quote_volume','complete','incomplete_reason','ohlc_source','revision']
FC=['period_start_ms','period_end_ms','funding_ts_ms','rate','interval_hours','interval_source','rate_type','mark_px','post_delisting','revision']
def job(kind,iid):
    fn=f'{OUT}/{kind}/{iid.replace(":","_")}.parquet'
    if os.path.exists(fn): return 'skip'
    if time.time()-t0>BUDGET: return 'deferred'
    if kind=='funding': rows,unav=allpages('/v1/funding',instrument=iid,start=START,end=END); cols=FC
    else:
        typ='premium' if kind=='premium' else 'trade'
        rows,unav=allpages('/v1/klines',instrument=iid,type=typ,interval='1h',start=START,end=END); cols=KC
    df=pd.DataFrame(rows,columns=cols)
    for c in df.columns:
        if c in('open','high','low','close','volume','quote_volume','taker_buy_quote_volume','rate','mark_px'): df[c]=pd.to_numeric(df[c],errors='coerce')
    os.makedirs(os.path.dirname(fn),exist_ok=True)
    json.dump(unav,open(fn.replace('.parquet','.unavailable.json'),'w'))
    df.to_parquet(fn+'.tmp',index=False); os.replace(fn+'.tmp',fn)
    return len(df)
U=list(csv.DictReader(open(UNI)))
jobs=[]
for r in U:
    jobs+= [('spot',r['spot_id']),('perp',r['perp_id']),('premium',r['perp_id']),('funding',r['perp_id'])]
jobs=list(dict.fromkeys(jobs))
done=defer=0;errs=[]
with ThreadPoolExecutor(NT) as ex:
    fs={ex.submit(job,*j):j for j in jobs}
    for f in as_completed(fs):
        try:
            r=f.result()
            if r=='deferred': defer+=1
            else: done+=1
        except Exception as e: errs.append(str(e)[:200])
print(f'total {len(jobs)} done/skip {done} deferred {defer} errors {len(errs)} elapsed {time.time()-t0:.0f}s')
for e in errs[:10]: print('ERR',e)
