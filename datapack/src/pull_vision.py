"""从 Binance 官方公开数据存档 data.binance.vision 拉：
- mark：永续标记价格 1h K 线（月度文件）
- oi：持仓量（metrics 日文件，5 分钟），汇总成每小时最后一个样本
只取每个合约上市期内的月份/日期。可续跑：每个合约一个输出文件。404 记为该月/日没有文件。"""
import sys,os,io,csv,zipfile,time,json,datetime as dt,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
OUT,UNI,KIND=sys.argv[1],sys.argv[2],sys.argv[3]; BUDGET=float(sys.argv[4]); NT=int(sys.argv[5])
A=dt.date(2024,10,1); B=dt.date(2026,11,1); t0=time.time()
def fetch(url):
    url=urllib.parse.quote(url,safe=':/')
    for a in range(6):
        try: return urllib.request.urlopen(url,timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(2*(a+1))
        except Exception: time.sleep(2*(a+1))
    return 'ERR'
def rng(r):
    s=max(A,dt.datetime.utcfromtimestamp(int(r['perp_start_ms'])/1000).date())
    e=min(B,(dt.datetime.utcfromtimestamp(int(r['perp_end_ms'])/1000).date()+dt.timedelta(days=1)) if r['perp_end_ms'] else B)
    return s,e
def read_zip(b):
    z=zipfile.ZipFile(io.BytesIO(b)); return z.read(z.namelist()[0]).decode()
def do_mark(sym,s,e):
    months=sorted({(d.year,d.month) for d in (s+dt.timedelta(n) for n in range((e-s).days))})
    urls=[f'https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip' for y,m in months]
    with ThreadPoolExecutor(6) as ex: bs=list(ex.map(fetch,urls))
    rows=[];miss=[];errs=[]
    for (y,m),b in zip(months,bs):
        if b is None: miss.append(f'{y}-{m:02d}'); continue
        if b=='ERR': errs.append(f'{y}-{m:02d}'); continue
        for l in csv.reader(read_zip(b).splitlines()):
            if not l or not l[0].isdigit(): continue
            rows.append((int(l[0]),float(l[1]),float(l[2]),float(l[3]),float(l[4])))
    df=pd.DataFrame(rows,columns=['open_time_ms','open','high','low','close'])
    if len(df): df['open_time_ms']=df.open_time_ms.where(df.open_time_ms<1e14,df.open_time_ms//1000)  # 微秒→毫秒
    return df.drop_duplicates('open_time_ms').sort_values('open_time_ms'),miss,errs
def do_oi(sym,s,e):
    days=[s+dt.timedelta(n) for n in range((e-s).days)]
    urls=[f'https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip' for d in days]
    with ThreadPoolExecutor(8) as ex: bs=list(ex.map(fetch,urls))
    rows=[];miss=[];errs=[]
    for d,b in zip(days,bs):
        if b is None: miss.append(str(d)); continue
        if b=='ERR': errs.append(str(d)); continue
        rd=csv.DictReader(read_zip(b).splitlines())
        for x in rd:
            try: rows.append((x['create_time'],float(x['sum_open_interest'] or 'nan'),float(x['sum_open_interest_value'] or 'nan')))
            except Exception: pass
    df=pd.DataFrame(rows,columns=['t','oi','oi_value'])
    if not len(df): return pd.DataFrame(columns=['hour_ms','oi_last','oi_value_last','n_samples','last_sample_ms']),miss,errs
    df['ms']=pd.to_datetime(df.t,utc=True).astype('int64')//10**6
    df=df.drop_duplicates('ms').sort_values('ms')
    # 样本时刻 = 5 分钟周期的结束。归到“截至该小时结束时已知”的小时：hour_ms 是小时开始，取 ms ≤ hour_ms+1h 的最后一个
    df['hour_ms']=((df.ms-1)//3600000)*3600000
    g=df.groupby('hour_ms').agg(oi_last=('oi','last'),oi_value_last=('oi_value','last'),n_samples=('ms','size'),last_sample_ms=('ms','last')).reset_index()
    return g,miss,errs
U=list(csv.DictReader(open(UNI))); syms={}
for r in U: syms.setdefault(r['perp_symbol'],r)
os.makedirs(f'{OUT}/{KIND}',exist_ok=True)
def job(sym):
    fn=f'{OUT}/{KIND}/{sym}.parquet'
    if os.path.exists(fn): return 'skip'
    if time.time()-t0>BUDGET: return 'deferred'
    s,e=rng(syms[sym]); df,miss,errs=(do_mark if KIND=='mark' else do_oi)(sym,s,e)
    if errs: return 'error:'+sym+':'+','.join(errs[:3])
    json.dump({'requested_from':str(s),'requested_to_excl':str(e),'missing_files':miss},open(fn.replace('.parquet','.missing.json'),'w'))
    df.to_parquet(fn+'.tmp',index=False); os.replace(fn+'.tmp',fn); return len(df)
with ThreadPoolExecutor(NT) as ex: res=list(ex.map(job,list(syms)))
print([r for r in res if isinstance(r,str) and r.startswith('error')][:10]);print(KIND,'symbols',len(syms),'done',sum(isinstance(r,int) for r in res),'skip',res.count('skip'),'deferred',res.count('deferred'),f'{time.time()-t0:.0f}s')
