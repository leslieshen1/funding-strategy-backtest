"""Daily combined drawdown and worst rolling 30 days, on the report's 40M USDT base."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    days = pd.date_range('2024-11-01', '2026-10-31', freq='D', tz='UTC')
    pos = pd.read_csv(root / 'results/FINAL_POS_DAILY.csv', index_col='day', parse_dates=True)
    with np.load(root / 'data/NEG_gbdt_main.npz') as ledger:
        cumulative = ledger['cum']
    if len(cumulative) != 24 * len(days) or not days.equals(pos.index):
        raise ValueError('The hourly and daily ledgers must cover the full 730 UTC days')
    neg = np.diff(cumulative, prepend=0).reshape(-1, 24).sum(axis=1)
    pnl = neg + pos.total + (20_000_000 - pos.budget) * 0.03 / 365
    if not np.isfinite(pnl).all():
        raise ValueError('Non-finite daily P&L')
    curve = pnl.cumsum()
    drawdown = curve - curve.cummax().clip(lower=0)
    worst_month = pnl.rolling(30).sum()
    for name, series in [('max_drawdown', drawdown), ('worst_30d', worst_month)]:
        day = series.idxmin()
        amount = series.loc[day]
        print(f'{name}  {day.date()}  {amount:,.2f} USDT  {amount / 40_000_000:.4%} of initial AUM')


if __name__ == '__main__':
    main()
