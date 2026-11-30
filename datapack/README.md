# binance-2y-v1：资金费策略回测数据包

币安 USDT 现货 × 币安 USDT 本位永续（同一标的），每小时一行，2024-10-01 → 2026-11-01（不含终点）。
按《资金费套利策略 · 回测数据规范 v1》（Obsidian `01 项目/资金费套利策略_回测数据规范.md`）准备。

| 段 | 时间（UTC） |
|---|---|
| 预热 | 2024-10-01 → 2024-10-31（只算特征，不交易） |
| 样本内 | 2024-11-01 → 2025-10-31 |
| 样本外 | 2025-11-01 → 2026-10-31 |

**没有补过任何缺失值**：没有前向填充、没有插值。缺就是空。唯一的例外是交易所自己的做法：零成交小时，币安把开高低收填成上一笔收盘价，本包原样保留，并用 `spot_stale` / `perp_stale` 标出来（这种价格只能用于持仓估值，不能用于信号或成交）。

## 文件

| 文件 | 内容 |
|---|---|
| `panel_1h.parquet` | 主面板，439 对 × 18,264 小时 = 8,017,896 行 |
| `funding.parquet` | 每次资金费结算一行，1,344,685 行 |
| `universe.csv` | 币池 439 对（含已下架），上市 / 下架时间、合约单位 |
| `coverage_by_pair.csv` | 每对的覆盖情况 |
| `AUDIT.json` | 覆盖审计汇总 |
| `CROSSCHECK_RC2.json` | 与 RC2 数据集（2025-07-01 → 2026-11-08）逐小时对照 |
| `MANIFEST.json` | 来源、窗口、行数、文件 sha256 |
| `raw/` | 原始拉取文件（每个合约一个 parquet，附 `.unavailable.json` / `.missing.json`） |
| `src/` | 全部脚本：`build_universe.py` → `pull_datahub.py` / `pull_vision.py` → `assemble.py` → `audit.py` |

## 来源

- **Aurabit datahub**（2026-11-30 拉取）：合约目录（含已下架，带上市期）、现货 1h K 线、永续 1h K 线、永续溢价指数 1h K 线、资金费结算。
- **data.binance.vision**（币安官方公开存档，2026-11-30 拉取）：永续标记价格 1h K 线（月度文件）、持仓量（metrics 日文件，5 分钟）。datahub 没有这段时间的持仓量历史。

## panel_1h.parquet 字段

| 字段 | 含义 |
|---|---|
| `pair_id` | `基础币|永续代码`，如 `LSK|LSKUSDT` |
| `hour_ms` | 小时开始时刻（UTC 毫秒）。这一行描述 `[hour_ms, hour_ms+1h)` 这一小时 |
| `spot_open/high/low/close` | 现货价格 |
| `spot_quote_volume`、`spot_trade_count` | 现货成交额（USDT）、成交笔数 |
| `spot_complete` | datahub 标记这根 K 线完整 |
| `perp_*` | 永续，同上 |
| `premium_close` | 永续溢价指数（小时收盘） |
| `mark_high/low/close` | 永续标记价格（算保证金和强平风险用） |
| `oi_last`、`oi_value_last` | 这一小时内最后一个 5 分钟持仓量样本：合约数量、USDT 价值。样本时刻 ≤ 小时结束，**小时结束时已知** |
| `oi_n_samples` | 这一小时内的 5 分钟样本数（正常 12） |
| `spot_listed`、`perp_listed` | 这一小时整段都在该腿上市期内 |
| `tradable` | 两腿都在上市期内，且两腿 K 线都存在、完整、成交额 > 0。**不可交易的小时不开仓、不加仓** |
| `spot_stale`、`perp_stale` | 该腿这一小时零成交，价格是交易所沿用的上一笔收盘价。只能用于持仓估值；不能用于信号、入场、成交。上市期内共 158 个现货小时、19 个永续小时，均不在 `tradable` 内 |

## funding.parquet 字段

`pair_id`、`perp_symbol`、`period_start_ms`、`period_end_ms`、`funding_ts_ms`（结算时刻）、`rate`、`interval_hours`、`interval_source`、`rate_type`、`mark_px`、`post_delisting`、`revision`、`in_perp_listing`。

- 资金费按每条结算记录计，**不要**统一按 8 小时折算。结算间隔分布：4 小时 975,349 条、8 小时 312,332 条、1 小时 53,796 条、2 小时 3,208 条；289 对在期间改过间隔。
- `interval_hours` 是 datahub 按相邻结算间距推出来的（`derived_spacing`）。有 31 处相邻间距比标注的间隔长，都是间隔切换时刻，不是漏数据。
- **`in_perp_listing = False` 的 11,653 条必须排除**：结算时刻在永续下架之后（`post_delisting`），无法持有。

## 用的时候要注意

1. **合约单位**：`universe.csv` 的 `qty_ratio = perp_units / spot_units`。1 张永续 = `qty_ratio` 个现货单位。6 个 1000 倍合约（1000PEPE、1000SHIB、1000BONK、1000FLOKI、1000LUNC、1000XEC）为 1000；1000CAT、1000CHEEMS 等现货本身也是 1000 单位，比例为 1。已核对：所有 437 对有交易的币，永续 / 现货价格比的中位数与 `qty_ratio` 相差都在 0.25% 以内。
2. **币池按当时状态进出**：用 `spot_listed & perp_listed`。样本内有 402 对上过市，样本外 408 对。窗口内现货下架 76 个、永续下架 78 个。
3. **防前视**：入场只用上一次已结算的费率和截至上一小时的数据；持仓量用小时结束时已知的 `oi_last`，判断下一小时。
4. **AERGO** 有三行（永续两次重新上市），其中两行与现货上市期没有重叠，不会可交易。

## 覆盖（上市期内的小时）

| | 样本内 | 样本外 |
|---|---|---|
| 现货 / 永续 K 线缺失 | 0 / 0 | 0 / 0 |
| 现货零成交 | 0.000% | 0.005% |
| 标记价格缺失 | 0.02% | 0.48% |
| 持仓量缺失 | 0.02% | 0.00% |
| 可交易小时占比 | 99.999% | 99.995% |

标记价格缺失集中在：`币安人生USDT`（90%）、`牛来USDT`（41%）（中文代码，币安存档里没有对应文件）、`AERGOUSDTSETTLED`。持仓量缺失只在 AERGO 的几个重新上市版本。

## 与 RC2 数据集对照（CROSSCHECK_RC2.json）

重叠的 338 个永续、2025-07-01 → 2026-10-31：
- 现货收盘价、永续成交额：**100% 完全一致**。
- 永续收盘价、标记价格：98.1% 完全一致；差的 1.9% 是 RC2 把 6 个 1000 倍合约按 1/1000 记价。
- 持仓量：RC2 存的是 USDT 价值（`oi` 为每日值、`oih` 为每小时值），本包 `oi_value_last` 与之中位数相差约 0.3%（取样时刻不同），同源。
- RC2 有、本包没有的小时：RC2 的窗口多到 11-08（每币 168 小时）。`XMRUSDT` 不在本包（币安没有 XMR/USDT 现货）。

## 重建

```bash
python src/build_universe.py raw raw/universe_build.csv
python src/pull_datahub.py <out>/dh raw/universe_build.csv 540 32     # 需要 ~/.datahub/api_key；可续跑
python src/pull_vision.py  <out>/bv raw/universe_build.csv mark 540 8
python src/pull_vision.py  <out>/bv raw/universe_build.csv oi   540 40
python src/assemble.py <dir> <out>
python src/audit.py <out>
```
API key 只从 `~/.datahub/api_key` 读取，不写进任何文件。
