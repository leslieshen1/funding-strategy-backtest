"""Positive-leg USDT budget per day (Leslie 11-30: spot is posted as futures margin in the unified / portfolio-margin account).
The negative leg's long-perp margin (1x = its daily peak notional) is posted from idle borrowed coins first, valued at a 50% collateral
rate (idle coins = 20M of borrowed coins minus what the negative leg has sold); own USDT (BFUSD) covers only the shortfall.
Positive budget = 20M USDT minus that shortfall. The positive short perp is margined by its own spot BTC/ETH (see final_numbers.py)."""
import numpy as np, pandas as pd
NEG_COLL_RATE = 0.5
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['ntl']), freq='h', tz='UTC')
negm = pd.Series(z['ntl'], index=hrs).resample('D').max()
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC'); negm = negm.reindex(days).fillna(0)
usdt_neg = (negm - NEG_COLL_RATE * (2e7 - negm).clip(lower=0)).clip(lower=0)
(2e7 - usdt_neg).clip(lower=0).rename('budget').to_csv('data/pos_budget.csv')
print('ok')
