"""Positive-leg USDT budget from the negative ledger, using only what is known at the start of each UTC day (fix 12-03).
The negative leg's notional at the previous day's close stands for (a) the sale proceeds already received and (b) the long-perp margin
it needs (1x, covered first by idle borrowed coins at 50%). Intraday growth of the negative leg is funded by borrowed-coin collateral and
the USDT buffer, not by pre-booking the day's peak."""
import numpy as np, pandas as pd
DAYS = pd.date_range('2024-10-01', '2026-10-31', freq='D', tz='UTC')
def neg_daily(cum, ntl):
    hrs = pd.date_range('2024-11-01', periods=len(cum), freq='h', tz='UTC')
    pnl = pd.Series(np.diff(np.r_[0, cum]), index=hrs).resample('D').sum()
    s = pd.Series(ntl, index=hrs)
    close = s.resample('D').last().reindex(DAYS).fillna(0); peak = s.resample('D').max().reindex(DAYS).fillna(0)
    return pnl, close, peak
def prev(x): return x.shift(1).fillna(0)
def budget_own_only(close, rate=0.5):
    """11-30 rules: own USDT minus the USDT the negative margin needs after idle borrowed coins (rate) are used; no proceeds."""
    c = prev(close); need = (c - rate * (2e7 - c).clip(lower=0)).clip(lower=0)
    return (2e7 - need).clip(lower=0).rename('budget')
def budget_with_proceeds(close):
    """12-01 rules: own USDT plus sale proceeds (previous close); the negative margin is assumed covered by borrowed coins."""
    return (2e7 + prev(close)).rename('budget')
