# 正负资金费组合策略：两年回测复现包

本仓库提供《资金费套利策略评审报告》在 `binance-2y-v1` 上运行的代码与结果。报告中带星号的五项正向实验沿用旧数据，见第 6 节。数字都是历史回测，不是实盘业绩。仓库里只有研究代码，不下单，也不连交易所账户。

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
| 保证金 | 统一账户，现货计入合约保证金。正向空单用它自己的现货 BTC/ETH 作保证金（抵押率 100%）；负向多单（1 倍）先用闲置的借来的币（按 50% 折算），不够再用 USDT。不借 USDT |
| BFUSD 利率 | 固定 3%（实际利率会随资金费变化，2026-03 约 1%） |

## 3. 主要结果

| | 样本内 | 样本外 | 两年 |
|---|---:|---:|---:|
| 组合年化（4000 万） | 23.4% | 29.3% | 26.3% |
| 负向净收益 | 804 万 | 1100 万 | 1904 万 |
| 正向（按分到的 USDT） | 6.50% | 3.62% | 5.07% |

**和早期版本的差别：** 早期版本的样本内持仓量是推算的，不是真实数据。换成真实持仓量后，负向样本内从 1215 万降到 804 万，样本外基本不变（1091 万 → 1100 万）。

**2026-11-30 改为现货作保证金：** 之前正向空单用借来的币作保证金、负向保证金全用 USDT。现在正向用它自己的现货，负向先用借来的币。组合年化从 23.1% / 29.2% / 26.2% 变为 23.4% / 29.3% / 26.3%，主要变化是风险更小。各方案对比见 `results/SPOT_COLLATERAL.csv`。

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
