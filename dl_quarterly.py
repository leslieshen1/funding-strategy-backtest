import urllib.request, io, zipfile, os, concurrent.futures as cf, pandas as pd
EXP = ['240927', '241227', '250328', '250627', '250926', '251226', '260327', '260626', '260925', '261225']
def months(exp):
    e = pd.Timestamp('20' + exp); s = e - pd.DateOffset(months=7)
    return [d.strftime('%Y-%m') for d in pd.date_range(s, e, freq='MS')]
jobs = [(c, x, m) for c in ['BTCUSDT', 'ETHUSDT'] for x in EXP for m in months(x) if m >= '2024-06' and m <= '2026-10']
def get(j):
    c, x, m = j; f = f'data/quarterly/{c}_{x}_{m}.csv'
    if os.path.exists(f): return 'skip'
    u = f'https://data.binance.vision/data/futures/um/monthly/klines/{c}_{x}/1h/{c}_{x}-1h-{m}.zip'
    try:
        with urllib.request.urlopen(u, timeout=60) as r: b = r.read()
    except Exception as e: return 'miss'
    z = zipfile.ZipFile(io.BytesIO(b)); d = z.read(z.namelist()[0]).decode(); open(f, 'w').write(d); return 'ok'
with cf.ThreadPoolExecutor(16) as ex: res = list(ex.map(get, jobs))
print(len(jobs), {k: res.count(k) for k in set(res)})
