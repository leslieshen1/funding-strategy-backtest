# 正负资金费组合策略：两年回测复现包

本仓库提供资金费套利策略在数据包 `binance-2y-v1` 上的全部回测代码和结果。**现行报告是 `docs/资金费套利策略_复盘与优化报告_20261203.pdf`**；`docs/资金费套利策略_评审报告.pdf`（11-30）保留作历史版本。数字都是历史回测，不是实盘业绩。仓库里只有研究代码，不下单，也不连交易所账户。

## 1. 策略（2026-12-03 推荐版）

- **负向（主力）**：小币资金费深度为负时，卖出借来的币（在币安卖），同时做多等量的币安永续，收空头付的资金费。借币 2000 万 U，无息，按原币数量归还。
  - 开仓：最新已结算资金费低于 −0.10%/8h，永续比现货低 0.30% 以上，过去 24 小时合计为负，收入模型预测收入不低于往返成本的 2 倍。收入模型每月用过去 90 天已揭晓的样本重训。
  - **加仓：按目标加仓。** 目标 = 容量上限 × min(1, 预测收入 ÷ 6 倍往返成本)；低于目标才加，到目标就停，只加不减。取代 RC2 的「资金费收窄一次就再也不加」。
  - 平仓：过去 24 小时已结算资金费合计转正。
  - 容量：单币不超过永续持仓量 5%、24 小时成交额 5%（取现货和永续中较小的一边），每小时成交不超过 3%，总额不超过 2000 万。
- **正向（底仓）**：买 BTC 现货 75%、WBETH 25%，做空等量永续（ETH 腿按 WBETH 数量 × WBETH/ETH 比价对冲）。每周一判断，30 天平均资金费为正就持有，否则钱放 RWUSD。资金 = 自有 USDT + 负向卖币款；30 天资金费比借款利率高 3 个百分点以上时借 USDT 放大到 2 倍。
- **账户**：币安统一账户高级版，现货计入合约保证金。约束：借来的币必须随时能无风险买回（每个卖出的币都有等量永续多单；卖币款和借来的 USDT 只放在当天能变现的资产里）。

## 2. 数字口径卡

| 项目 | 口径 |
|---|---|
| 分母 | 4000 万 U（2000 万借币 + 2000 万自有 USDT）；另给 2000 万（只算自有 USDT，借来的币不计成本） |
| 回测期 | 2024-11-01 → 2026-10-31。样本内 2024-11 → 2025-10，样本外 2025-11 → 2026-10 |
| 数据 | 数据包 `binance-2y-v1`：币安现货 × 币安 U 本位永续，439 对（含已下架），每小时一行。持仓量取自币安官方存档 |
| 场所 | 卖币和买现货都按币安现货的成交额和价差 |
| 成本档 | 负向每腿 0.075%，正向现货 0.025% / 合约 0.017%，加实测半价差和冲击（系数 × 日波动率 × √(成交额占比)，永续 0.46、现货 1.0）；自身影响负向 k=2、正向 k=0.1；正向成本按挂单为主减半 |
| 借款利率 | 正向借 USDT 按固定 8% |
| 理财 | RWUSD 4% |

## 3. 主要结果（推荐版，`results/FINAL_V4.csv`）

| | 负向 | 正向 | 理财 | 合计 | 年化（4000 万） | 年化（2000 万） |
|---|---:|---:|---:|---:|---:|---:|
| 样本内 | 968 万 | 168 万 | 0 | 1136 万 | 28.4% | 56.8% |
| 样本外 | 1603 万 | 72 万 | 23 万 | 1697 万 | 42.4% | 84.9% |
| 两年 | 2571 万 | 239 万 | 23 万 | 2833 万 | 35.4% | 70.8% |

分段（4000 万分母）：样本内前后半年 23.9% / 31.8%，样本外前后半年 58.6% / 26.2%。24 个月没有亏损月（`results/FINAL_V5_MONTHLY.csv`）。

**版本演进（两年年化，4000 万分母）：**

| 版本 | 年化 | 改了什么 |
|---|---:|---|
| 早期（持仓量推算） | 31.2% | 2024-08 至 2025-06 的持仓量用成交额推算，偏大，已作废 |
| 11-30 评审报告版 | 26.2% | 换成真实持仓量 |
| 11-30 现货作保证金 | 26.3% | 正向用自己的现货作保证金，负向先用借来的币 |
| 12-01 新规则 | 26.7% | 卖币款买正向，牛市有条件借 U |
| **12-03 推荐版** | **35.4%** | 负向按目标加仓；ETH 腿换 WBETH；闲置资金 RWUSD |

**加仓方式的挑选偏差**（`results/ADD_SIZING_WF.txt`）：只按样本内选 k 会选 k=4，样本外 1570 万；每月按过去表现滚动选 k，样本外 1592 万；报告用的 k=6 为 1603 万。RC2 原规则 1100 万。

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

在仓库根目录执行以下命令。把占位路径换成实际数据包目录和一个尚不存在的输出目录。

```bash
# 查看每个归档结果对应的命令（无需数据包）
python reproduce.py --list

# 先校验数据包的 6 个文件，再在新的目录从头运行。结果写入该目录下的 results/
export DATAPACK=/path/to/binance-2y-v1
python reproduce.py --work-dir ../funding-replay-001
```

脚本会从数据包重建小时面板、收入预测和逐日预算，然后生成 20 份结果及滚动前推摘要，并执行 4 项一致性检查。复跑结束后可在输出目录运行 `python risk_summary.py`，用负向小时账本和正向日账本再算一次组合最大日回撤与最差连续 30 天收益。原始仓库里的结果用于对照。

`dl_quarterly.py` 和 `dl_wbeth.py` 用来下载季度合约和 WBETH 数据，下载结果已经在 `data/quarterly`、`data/wbeth`，不用重跑。

### 4.3 报告数字对应哪个文件

| 报告里的数字 | 文件 | 字段 |
|---|---|---|
| 组合年化 23.4% / 29.3% / 26.3% | `results/FINAL_NUMBERS.csv` | `ann` |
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
| 推荐版组合（负向按目标加仓 + 正向 75/25 WBETH） | `results/FINAL_V4.csv` | `ann_40m`、`ann_20m` |
| 按月收益、分段、容量和模型复核 | `results/FINAL_V5_MONTHLY.csv`、`results/FINAL_V5_CHECKS.csv` | |
| 20 种加仓规则（含压力测试） | `results/ADD_RULES.csv` | |
| 加仓参数 k 的挑选偏差 | `results/ADD_SIZING_WF.txt` | |
| 负向开仓 / 平仓 / 容量 / 加仓保护网格 | `results/NEGGRID2_*.jsonl`、`results/NEGGRID2_summary.txt` | |
| 正向持有与借 U 规则 | `results/POSGRID2_panel.csv`、`results/POSGRID2_history.csv` | |
| 正向最优版（比例、WBETH、借 U、RWUSD） | `results/POS_BEST_panel.csv`、`results/POS_BEST_history.csv` | |
| 极端正费率事件 | `results/EXTREME_POS.csv` | |
| 正向进出场条件（BTC/ETH/BNB/SOL/XRP/HYPE，单独运行 `python pos_entry_exit.py`） | `results/POS_ENTRY_EXIT.csv` | |
| 现货作合约保证金（统一账户）的组合影响（单独运行 `python spot_collateral.py`） | `results/SPOT_COLLATERAL.csv` | |
| 正向借 USDT 加杠杆：一直加 / 只在资金费高于借款利率 + 3 个百分点时加（单独运行 `python positive_leverage.py`） | `results/POSITIVE_LEVERAGE.csv` | |
| 闲置借币换成 USDT 做正向（卖币 + 多该币永续，卖币款买 BTC/ETH 做正向）；`excl` 版本剔除负向当天已持有的币，避免重复计算 | `results/IDLE_CONVERSION.csv`、`results/IDLE_CONVERSION_EXCL_NEG.csv` | |
| 12-01 新规则：卖币款买 BTC/ETH 做正向、牛市有条件借 U，以及抵押余量（单独运行 `python new_rules_combined.py`） | `results/NEW_RULES_COMBINED.csv` | |
| 正向进出场条件（BTC/ETH/BNB/SOL/XRP/HYPE） | `results/POS_ENTRY_EXIT.csv` | |
| 正向 119 组选币 / 择时 | `results/EXPLORE_select.csv` | |
| 负向参数面、退出窗口、容量、滚动前推选参 | `results/DEEPNEG_*_gbdt.jsonl`、`results/DEEPNEG_summary.txt` | 参数面用放宽候选范围训练的模型，基准为 828 万 / 1099 万 |
| 组合按日最大回撤 −4.8 万、最差 30 天为正 | `python risk_summary.py` 读取 `results/FINAL_POS_DAILY.csv` 和 `data/NEG_gbdt_main.npz` | USDT 和占期初 4000 万 U 的比例 |

## 5. 防止未来数据的做法

- 负向的收入模型按月滚动训练，只用过去 90 天里结果已经完全揭晓的样本。
- 持仓量按「小时开始时已知的值」使用，也就是上一小时的最后一个值。
- 资金费只在结算之后才进入信号。
- 正向的持有判断用到前一天为止的 30 天均值。
- 不可交易的小时（零成交、未上市、已下架）成交额记 0，不能开仓或加仓。沿用的价格只用来估值。
- 样本外只跑一次。规则和超参数都在样本内定好，样本外期间模型照常滚动训练，但参数不变。

## 6. 已知局限

- 报告星号标出的五项正向实验沿用旧数据：换仓规则、调高开仓门槛、仿负向冲高入场、线上测试版正向模型、季度基差预测。复跑清单仅覆盖本版数据包归档的结果。

- BFUSD 利率按固定 3% 计算。
- 冲击模型是统计估计，没有真实成交回报来校准。
- 负向假设借来的币随时可用，出借方不召回。
- 假设账户是统一账户、现货能计入合约保证金；借来的币按 50% 折算，逐币实际抵押率以交易所为准（按 30%–100% 测过，组合年化只差 0.1 个百分点，见 `results/SPOT_COLLATERAL.csv`）。
- 多次检验：正向测过几百种规则，样本外最好的那个大概率是运气。所以正向只采用最简单的规则，没有采用样本外最好的那个。
- 加仓方式（按目标加仓）是比较 20 种规则后选的，比较时看过样本外。用只看样本内和滚动前推两种方法复核，偏差约 1–2%。
- 每个币实际能借多少没有建模：回测只限制借币总额 2000 万，假设清单里每个币都能借到容量上限。
- 容量按过去成交额计算，不看下单时的实时盘口深度；容量参数 5% / 5% / 3% 沿用 RC2，没有用我们自己的大单检验。
- 正向借 USDT 按固定 8% 计算；实际利率在牛市会跟着资金费上涨。
- `pos_grid2.py history` 和 `pos_best.py` 需要币安官方存档的 BTC/ETH 资金费月度文件（data.binance.vision，2020-09 起），用 `FUNDING_ZIPS` 指定目录。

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
