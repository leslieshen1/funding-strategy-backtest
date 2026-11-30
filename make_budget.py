"""Positive-leg USDT budget per day = 20M USDT minus the negative leg's (1x) margin, i.e. its daily peak notional."""
import numpy as np, pandas as pd
z = np.load('data/NEG_gbdt_main.npz'); hrs = pd.date_range('2024-11-01', periods=len(z['ntl']), freq='h', tz='UTC')
negm = pd.Series(z['ntl'], index=hrs).resample('D').max()
days = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC')
(2e7 - negm.reindex(days).fillna(0)).clip(lower=0).rename('budget').to_csv('data/pos_budget.csv')
print('ok')
