import urllib.request, io, zipfile, os, concurrent.futures as cf, pandas as pd
months = [d.strftime('%Y-%m') for d in pd.date_range('2024-08-01', '2026-10-01', freq='MS')]
jobs = [(s, m) for s in ['WBETHETH', 'WBETHUSDT'] for m in months]
def get(j):
    s, m = j; f = f'data/wbeth/{s}_{m}.csv'
    if os.path.exists(f): return 'skip'
    u = f'https://data.binance.vision/data/spot/monthly/klines/{s}/1h/{s}-1h-{m}.zip'
    try:
        with urllib.request.urlopen(u, timeout=60) as r: b = r.read()
    except Exception: return 'miss'
    z = zipfile.ZipFile(io.BytesIO(b)); open(f, 'w').write(z.read(z.namelist()[0]).decode()); return 'ok'
with cf.ThreadPoolExecutor(12) as ex: res = list(ex.map(get, jobs))
print({k: res.count(k) for k in set(res)})
