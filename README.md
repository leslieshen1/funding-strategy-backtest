# 正负资金费组合策略：两年回测复现包

这个仓库用来复现《资金费套利策略评审报告》（`docs/`）里的所有回测数字。数字都是历史回测，不是实盘业绩。仓库里只有研究代码，不下单，也不连交易所账户。

## 1. 策略一句话

- **负向（alpha）**：资金费明显为负时，卖出借来的币，同时做多等量的币安永续，收资金费。借币 2000 万 U，无息，按原币数量归还。
- **正向（carry）**：负向用剩下的自有 USDT，买 BTC/ETH 现货（75/25），同时做空等量永续。BTC/ETH 过去 30 天平均资金费为正就持有，否则退回 BFUSD。
- **BFUSD**：合约账户里的 USDT 以 BFUSD 形式存放，开不开仓都按 3% 计息。只有正向用来买现货的那部分不计息。

## 2. 数字口径卡

| 项目 | 口径 |
|---|---|
| 分母 | 4000 万 U（2000 万借币 + 2000 万自有 USDT）。正向另给「按分到的 USDT」的收益率 |
| 回测期 | 2024-11-01 → 2026-10-31。样本内 2024-11 → 2025-10，样本外 2025-11 → 2026-10 |
| 数据 | 数据包 `binance-2y-v1`：币安现货 × 币安 U 本位永续，439 对（含已下架），每小时一行。持仓量取自币安官方存档 |
| 现货场所 | 币安现货的成交额和价差（卖借来的币由执行端负责，不单独建模） |
| 成本档 | 负向两腿各 0.075%，正向现货 0.025% / 合约 0.017%，加上实测半价差和冲击。冲击 = 系数 × 日波动率 × √(成交额占比)，永续系数 0.46，现货系数 1.0。正向成本按挂单减半 |
| 限额 | 负向：单币不超过永续持仓量的 5%、24 小时成交额的 5%，每小时参与率不超过 3%，1 倍杠杆。正向：合约最多 3 倍，留 25% 缓冲 |
| 正向保证金 | 用闲置的借来的币，按 50% 折算。不借 USDT |
| BFUSD 利率 | 固定 3%（实际利率会随资金费变化，2026-03 约 1%） |

## 3. 主要结果

| | 样本内 | 样本外 | 两年 |
|---|---:|---:|---:|
| 组合年化（4000 万） | 23.1% | 29.2% | 26.2% |
| 负向净收益 | 804 万 | 1100 万 | 1904 万 |
| 正向（按分到的 USDT） | 6.40% | 3.52% | 4.99% |

**和早期版本的差别：** 早期版本的样本内持仓量是推算的，不是真实数据。换成真实持仓量后，负向样本内从 1215 万降到 804 万，样本外基本不变（1091 万 → 1100 万）。

## 4. 怎么复现

### 4.1 准备

- Python 3.10 及以上：`pip install numpy pandas pyarrow`
- 内存 3 GB 够用。
- 数据包不在仓库里（约 1.9 GB，含原始文件）。有两种方式拿到：
  1. 向我们要 `binance-2y-v1` 压缩包，解压后设 `DATAPACK=/path/to/binance-2y-v1`。
  2. 用 `datapack/src/` 的脚本自己重建。重建需要 Aurabit datahub 的 key，放在 `~/.datahub/api_key`；持仓量和标记价格来自公开的 data.binance.vision。

  重建顺序：`build_universe.py` → `pull_datahub.py` / `pull_vision.py` → `assemble.py` → `audit.py`。
- 用 `datapack/MANIFEST.json` 里的 sha256 校验数据包。`test_results.py` 会检查 `funding.parquet` 的哈希。

| 文件 | sha256 前 16 位 |
|---|---|
| panel_1h.parquet | 3d9015997056f47d |
| funding.parquet | ae79825d61e99e03 |
| universe.csv | 7981a5266b3982af |

### 4.2 运行顺序

在仓库根目录依次运行：

```bash
export DATAPACK=/path/to/binance-2y-v1
python build_from_datapack.py   # 数据包 → data/panel.npz（439 对 × 18264 小时）
python run_neg.py r7            # 负向，对照组：12 组历史平均做收入预测
python run_neg.py gbdt          # 负向，主模型：GBDT 按月滚动训练
python make_budget.py           # 每天给正向的 USDT = 2000 万 − 负向当天占用
python scen_neg.py              # 负向情景
python final_numbers.py         # 组合主结果
python tables.py                # 收入分解、保证金占用、BTC/ETH 比例
python deep_posrule.py          # 正向持有规则 253 种变体
python beat_hold.py             # 稳定篮子 vs 固定 BTC/ETH
python zero_cost_baskets.py     # 零成本下的篮子对比
python qlock.py                 # 季度合约锁定基差
python extreme_pos.py           # 极端正费率事件
python explore.py select        # 正向选币范围 × 择时 × 权重 × 频率，119 组
python deep_neg.py core gbdt    # 负向参数面：门槛 × 基差 × 成本倍数（27 组）
python deep_neg.py exit gbdt    # 负向退出窗口
python deep_neg.py cap gbdt     # 负向容量
python wf.py results/DEEPNEG_core_gbdt.jsonl results/DEEPNEG_exit_gbdt.jsonl results/DEEPNEG_cap_gbdt.jsonl   # 滚动前推选参
python test_results.py          # 一致性检查
```

`dl_quarterly.py` 和 `dl_wbeth.py` 用来下载季度合约和 WBETH 数据，下载结果已经在 `data/quarterly`、`data/wbeth`，不用重跑。

### 4.3 报告数字对应哪个文件

| 报告里的数字 | 文件 | 字段 |
|---|---|---|
| 组合年化 23.1% / 29.2% / 26.2% | `results/FINAL_NUMBERS.csv` | `ann` |
| 收入分解（负向 / 正向 / BFUSD） | `results/INCOME_DECOMPOSITION.csv` | |
| 负向 804 万 / 1100 万，1469 轮，最大回撤 −47.8 万 | `results/NEG_gbdt_main.json` | `IS`、`OOS`、`episodes`、`maxdd` |
| 负向 r7 对照 806 万 / 1092 万 | `results/NEG_r7_main.json` | |
| 负向情景（k、成本、容量、借币量、模型过滤、倍数） | `results/NEG_scen.json` | |
| 保证金占用 | `results/MARGIN_OCCUPANCY.csv` | 单位：万 U |
| BTC/ETH 比例、WBETH、BFUSD 作保证金、一直持有 | `results/POSITIVE_RATIO.csv` | |
| 正向逐日账本 | `results/FINAL_POS_DAILY.csv` | |
| 持有规则变体 | `results/DEEP_POSRULE.csv` | |
| 稳定篮子 | `results/BEAT_HOLD.csv` | |
| 零成本篮子 | `results/ZERO_COST_BASKETS.csv` | |
| 季度锁定 BTC 5.12% vs 4.24%，ETH 4.27% vs 3.67% | `results/QLOCK.csv` | |
| 极端正费率事件 | `results/EXTREME_POS.csv` | |
| 正向 119 组选币 / 择时 | `results/EXPLORE_select.csv` | |
| 负向参数面、退出窗口、容量、滚动前推选参 | `results/DEEPNEG_*_gbdt.jsonl`、`results/DEEPNEG_summary.txt` | 参数面用放宽候选范围训练的模型，基准为 828 万 / 1099 万 |
| 组合按日最大回撤 −4.9 万、最差 30 天为正 | 由 `results/FINAL_POS_DAILY.csv` 和 `data/NEG_gbdt_main.npz` 计算 | |

## 5. 防止未来数据的做法

- 负向的收入模型按月滚动训练，只用过去 90 天里结果已经完全揭晓的样本。
- 持仓量按「小时开始时已知的值」使用，也就是上一小时的最后一个值。
- 资金费只在结算之后才进入信号。
- 正向的持有判断用到前一天为止的 30 天均值。
- 不可交易的小时（零成交、未上市、已下架）成交额记 0，不能开仓或加仓。沿用的价格只用来估值。
- 样本外只跑一次。规则和超参数都在样本内定好，样本外期间模型照常滚动训练，但参数不变。

## 6. 已知局限

- BFUSD 利率按固定 3% 计算。
- 冲击模型是统计估计，没有真实成交回报来校准。
- 负向假设借来的币随时可用，出借方不召回。
- 正向假设借来的币当保证金能按 50% 折算，实际折算率以交易所为准。
- 多次检验：正向测过几百种规则，样本外最好的那个大概率是运气。所以正向只采用最简单的规则，没有采用样本外最好的那个。

## 7. 目录

| 路径 | 内容 |
|---|---|
| `neg2y.py` | 负向逐小时引擎、特征、收入模型 |
| `npml.py` | numpy 实现的 GBDT |
| `explore.py` | 正向模拟器（比例、杠杆、保证金、WBETH） |
| `pos2y.py`、`pos_forecast.py` | 正向数据与预测实验 |
| `deep_*.py`、`wf.py` | 参数面和滚动前推选参（`deep_posswitch.py`、`deep_lowcost.py`、`pos_forecast.py` 的结果是上一版数据上的，未在数据包上重跑） |
| `data/` | 小数据：借币清单、半价差、季度合约、WBETH、正向预算 |
| `datapack/` | 数据包的说明、MANIFEST、币池和重建脚本（不含数据本身） |
| `docs/` | 预登记流程 `PROTOCOL.md`、评审报告、正向策略说明 |
| `results/` | 所有结果文件 |
