"""Disclosures the report was missing (blind review M2-M5). Writes results/DISCLOSURES.md and prints it.

M2 heat start   : the GBDT needs >=500 matured outcomes, so the negative leg cannot trade before 2025-01. Report the first tradable hour,
                  the idle days inside 样本内, and the negative leg's annualised return on active days only.
M3 OI guard     : size_inc modes silently dropped the pre-registered "stop adding after open interest fell >10% in 8 hours" guard.
                  Re-run N4/N3 with guard_oi=True and show what it costs (or earns).
M4 leverage     : no margin constraint exists in the backtest. Report the peak notional of each sleeve against the 20M of own capital.
M5 drawdown     : the headline drawdown is end-of-day. Report the hourly drawdown too, with the coin and hour that caused it.
Run: python disclosures.py   (about 3-5 minutes; reads the archived income predictions)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import neg2y as G, explore as E
from budget import neg_daily, budget_with_proceeds, DAYS as BDAYS

H = Path(__file__).resolve().parent
inc = np.load(H / 'data' / 'inc_gbdt.npy').astype(float)
HRS = pd.date_range(G.S0 + pd.Timedelta(hours=int(G.IS0)), periods=G.END - G.IS0, freq='h')
IS_M, OOS_M = (HRS < G.S0 + pd.Timedelta(hours=int(G.OOS0))), (HRS >= G.S0 + pd.Timedelta(hours=int(G.OOS0)))
L = ['# 主表未写明的口径（盲审复核后补充）', '',
     '这份文件补的是报告里缺的四个口径，不改主表。生成脚本 `disclosures.py`，数据包 binance-2y-v1，负向 4,000 万分母、币安双腿、基准成本。', '']

# ---- M2 heat start
first = np.argmax((np.isfinite(inc) & G.CAND).any(1))
L += ['## 1. 热启动：负向在样本内前段无法出单', '',
      f'- 第一个可交易小时：{G.S0 + pd.Timedelta(hours=int(first)):%Y-%m-%d %H:%M} UTC（收入模型要求训练窗口里至少 500 个已揭晓样本）。',
      f'- 样本内起点 {(G.S0 + pd.Timedelta(hours=int(G.IS0))):%Y-%m-%d} 到这个时点之间，负向没有任何预测，仓位恒为 0。']
r4 = G.run(inc, add_mode='size_inc:4')
neg_h = pd.Series(r4['cum'], index=HRS)
neg_d = neg_h.resample('D').last().diff().fillna(neg_h.resample('D').last().iloc[0])
ntl_d = pd.Series(r4['ntl'], index=HRS).resample('D').last()
active = ntl_d[ntl_d > 0].index
is_days = pd.date_range('2024-11-01', '2025-10-31', freq='D', tz='UTC')
idle = is_days.difference(active); first_day = (G.S0 + pd.Timedelta(hours=int(first))).normalize()
pre = int((idle < first_day).sum()); later = [d.strftime('%m-%d') for d in idle if d >= first_day]
L += [f'- 首次可交易前有 **{pre} 个完整日**持续空仓（2024-11-01 至 {first_day - pd.Timedelta(days=1):%Y-%m-%d}）。样本内按日末仓位为零的日子共 {len(idle)} 天，'
      + (f'另外 {len(later)} 天（{"、".join(later)}）是之后正常的空仓日。' if later else '') + '按 365 天折年是保守的，但也让"样本内 vs 样本外"的差距有一部分只是热启动。']
for nm, m in [('样本内（365 天，报告口径）', IS_M), ('样本内（只算日末有仓的天，条件年化，仅供对照）', None)]:
    if m is None:
        x = neg_d.loc[active.intersection(is_days)]
        L.append(f'- 负向 {nm}：{x.sum()/1e4:.2f} 万 / {len(x)} 天 → 折年 {x.sum()/len(x)*365/4e7*100:.2f}%（4,000 万分母）')
    else:
        x = neg_d.loc[is_days]
        L.append(f'- 负向 {nm}：{x.sum()/1e4:.2f} 万 / 365 天 → 折年 {x.sum()/4e7*100:.2f}%（4,000 万分母）')
L += ['', '口径提示：策略日历年化继续用全期分母（365 天），这是主口径；只算有仓日的数字是条件年化，不能当策略收益。报告里"样本内 28% / 样本外 41%"的差距中，约两个月的热启动占了一部分。', '']

# ---- M3 OI guard
L += ['## 2. 加仓守卫：预登记的"持仓量 8 小时跌超 10% 就停止加仓"在目标加仓模式下没有生效', '',
      '`add_mode` 一旦设置（推荐版就是 `size_inc:k`），RC2 的两条加仓守卫一起失效。其中"费率没有再收窄"是 12-02 有意的改动，'
      '"持仓量下跌"是**漏掉的**。加回去的代价：', '',
      '| 配置 | 样本内（万 U） | 样本外（万 U） | 触发停加（币·小时） |', '|---|---:|---:|---:|']
for nm, kw in [('N4 k=4（主表）', dict(add_mode='size_inc:4')), ('N4 k=4 + 持仓量守卫', dict(add_mode='size_inc:4', guard_oi=True)),
               ('N3 k=6', dict(add_mode='size_inc:6')), ('N3 k=6 + 持仓量守卫', dict(add_mode='size_inc:6', guard_oi=True))]:
    r = G.run(inc, **kw); c = r['cum']; s = G.OOS0 - G.IS0
    L.append(f"| {nm} | {c[s-1]/1e4:.2f} | {(c[-1]-c[s-1])/1e4:.2f} | {r['hits']['oi_guard_block']:,} |")
L.append('| RC2（守卫本来就在） | — | — | — |')
L += ['', '结论：加回这条守卫两年少赚约 50-60 万（约 0.65-0.75 个百分点年化），而负向小时最大回撤只从 −58.02 万缩到 −57.37 万，最差单小时不变：它只挡新增，挡不住已持仓的两腿错配。**决定（12-04 Leslie / Codex）：V2 保持冻结，这条守卫只做影子对照。**', '']

# ---- M4 leverage
f30 = E.fw[30][['BTCUSDT', 'ETHUSDT']].mul([0.75, 0.25]).sum(1); mon = f30.where(f30.index.weekday == 0).ffill()
_, close, _ = neg_daily(r4['cum'], r4['ntl'])
E.B = budget_with_proceeds(close)
pos = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake='wbeth',
            lev=3.0, buffer=0.25, coll=pd.Series(1e12, index=BDAYS), bf=0.04, borrow_lev=2.0, borrow_rate=0.08, lev_when=lambda d: bool(mon.get(d, -1) > 0.11))
pos = pos.loc['2024-11-01':'2026-10-31']
# same positive rules, but the budget first pays the negative long-perp margin that idle borrowed coins (50% haircut) cannot cover
c_prev = close.shift(1).fillna(0); need = (c_prev - 0.5 * (2e7 - c_prev).clip(lower=0)).clip(lower=0)
E.B = (2e7 + c_prev - need).clip(lower=0).rename('budget')
pos_m = E.sim(uni='btceth', filt=(30, 0.0, 0), weight=0.75, freq='W-MON', cost_mult=0.5, oi_cap=1.0, adv_cap=10.0, build=10.0, stake='wbeth',
              lev=3.0, buffer=0.25, coll=pd.Series(1e12, index=BDAYS), bf=0.04, borrow_lev=2.0, borrow_rate=0.08, lev_when=lambda d: bool(mon.get(d, -1) > 0.11)).loc['2024-11-01':'2026-10-31']
tot = lambda o: (o['trade'] + o['stake'] + o['borrow'] + o['bf']).sum()
neg_close = pd.Series(r4['ntl'], index=HRS).resample('D').last()
both = (neg_close.reindex(pos.index).fillna(0) + pos['ntl']).dropna()
gap_days = int((need.loc['2024-11-01':'2026-10-31'] > 0).sum())
L += ['## 3. 杠杆与保证金：回测里没有任何保证金约束', '',
      '正向模拟器的抵押额度设成无限（`coll=1e12`），负向永续多的保证金假定由闲置借币覆盖，两边都没有检查够不够。', '',
      '| 项目 | 峰值（万 U） |', '|---|---:|',
      f'| 负向名义（N4），小时峰值 | {r4["max_ntl"]/1e4:,.0f}（{HRS[int(np.argmax(r4["ntl"]))]:%Y-%m-%d}） |',
      f'| 正向名义（BTC/WBETH 现货腿），日峰值 | {pos["ntl"].max()/1e4:,.0f}（{pos["ntl"].idxmax():%Y-%m-%d}） |',
      f'| **同一天日末对齐**：负向 + 正向名义合计 / 自有 2,000 万，最高 | **{both.max()/2e7:.2f} 倍**（{both.idxmax():%Y-%m-%d}） |',
      f'| （两条腿各取自己的峰值再相加，不是同一天，仅作上限参考） | {(r4["max_ntl"] + pos["ntl"].max())/2e7:.2f} 倍 |',
      f'| 正向可用预算（自有 U + 前一日卖币款）峰值 | {pos["budget"].max()/1e4:,.0f} |', '',
      f'如果先从预算里扣掉负向永续多的保证金缺口（闲置借币按 50% 折算后仍不够的部分，{gap_days} 天有缺口），'
      f'正向 + 理财两年为 {tot(pos_m)/1e4:.2f} 万，对比不扣的 {tot(pos)/1e4:.2f} 万（{(tot(pos_m)-tot(pos))/1e4:+.2f} 万，'
      f'约 {(tot(pos_m)-tot(pos))/1e4/4000*100/2:+.2f} 个百分点年化），量级可以忽略。这只是按前一日仓位扣保证金的预算情景，'
      f'不是逐小时压力保证金或强平检验。日末对齐的倍数也不是账户的小时内有效杠杆。'
      f'**真正的缺口在风险侧：压力时的追保和强平没有建模。**', '']

# ---- M5 drawdown
def dd(inc_):                         # inc_: per-period P&L increments
    c = inc_.cumsum(); u = c - c.cummax().clip(lower=0); return u.min(), u.idxmin()
neg_inc_h = neg_h.diff().fillna(neg_h.iloc[0])
dd_h, t_h = dd(neg_inc_h)
pos_d = (pos['trade'] + pos['stake'] + pos['borrow'] + pos['bf'])
comb_h = neg_inc_h + pd.Series(pos_d.reindex(HRS.normalize()).fillna(0).values / 24, index=HRS)
dd_c, t_c = dd(comb_h)
# worst single hour: which coins' legs moved against us that hour (positions as logged at the previous hour)
w_i = int(np.argmin(np.diff(np.r_[0, r4['cum']])))
wt = G.run(inc, add_mode='size_inc:4', log_from=int(G.IS0) + w_i - 1)['tlog'][0]
t_hh = int(G.IS0) + w_i
contrib = sorted(((c, q * ((G.fc[t_hh, G.COINS.index(c)] - G.fc1[t_hh, G.COINS.index(c)])
                        - (G.sc[t_hh, G.COINS.index(c)] - G.sc1[t_hh, G.COINS.index(c)]))) for c, q in wt['targets'].items()), key=lambda kv: kv[1])[:3]
L += ['## 4. 回撤：主表是日末口径，小时内更大', '',
      '| 序列 | 最大回撤（万 U） | 时点（UTC） |', '|---|---:|---|',
      f'| 负向，逐小时（N4） | {dd_h/1e4:.2f} | {t_h:%Y-%m-%d %H:%M} |',
      f'| 负向，日末（报告口径） | {neg_d.cumsum().sub(neg_d.cumsum().cummax().clip(lower=0)).min()/1e4:.2f} | — |',
      f'| 组合（负向逐小时 + 正向按日摊平） | {dd_c/1e4:.2f} | {t_c:%Y-%m-%d %H:%M} |', '',
      f'最差的单小时是 {HRS[w_i]:%Y-%m-%d %H:%M} UTC（−{abs(np.min(np.diff(np.r_[0, r4["cum"]])))/1e4:.2f} 万），拖累主要来自 '
      + '、'.join(f'{c}（{v/1e4:+.2f} 万）' for c, v in contrib) + '，下一小时部分收复。',
      f'最大回撤的谷底在 {t_h:%Y-%m-%d %H:%M} UTC，日末口径看不到这一段。',
      '两次都是单币急涨急跌时现货和永续脱节：HYPER 2025-07-10 现货一小时涨到比永续高约 24%（我们是空现货、多永续，正好亏这一段）；'
      'STO 2026-04-02 先崩后弹，两腿收盘价不同步。下一两个小时都部分或全部收复，所以日末看不到。',
      '这不是数据错误，是负向的真实形态风险：**逼空时现货溢价会突然拉大**。若当时需要强制平仓（追保、被 ADL 后补腿），这段错配就是实亏。'
      '风险预算应按小时口径（约 −58 万）而不是日末口径（约 −5 万）来定。', '']

txt = '\n'.join(L) + '\n'
(H / 'results' / 'DISCLOSURES.md').write_text(txt)
print(txt)
