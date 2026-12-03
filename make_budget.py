"""Positive-leg USDT budget per day (Leslie 11-30: spot is posted as futures margin in the unified / portfolio-margin account).
The negative leg's long-perp margin (1x = its daily peak notional) is posted from idle borrowed coins first, valued at a 50% collateral
rate (idle coins = 20M of borrowed coins minus what the negative leg has sold); own USDT (BFUSD) covers only the shortfall.
Positive budget = 20M USDT minus that shortfall. The positive short perp is margined by its own spot BTC/ETH (see final_numbers.py)."""
import numpy as np, pandas as pd
NEG_COLL_RATE = 0.5
from budget import neg_daily, budget_own_only
z = np.load('data/NEG_gbdt_main.npz'); _, close, _ = neg_daily(z['cum'], z['ntl'])
budget_own_only(close, NEG_COLL_RATE).to_csv('data/pos_budget.csv')          # previous-day close only (no same-day look-ahead)
print('ok')
