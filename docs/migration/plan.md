# 迁移技术方案

> 状态：Draft
>
> 日期：2026-09-04
>
> 配套：[详细技术方案](technical-spec.md)（包结构、签名、测试与排期）、
> [迁移清单](inventory.md)（逐函数目标）、
> [ADR-0006 分档准入](../decisions/0006-admission-tiers.md)、
> [版本与数值语义](../versioning.md)

## 1. 为什么需要这份方案

[迁移清单](inventory.md)的第一轮扫描只捞到了**已经长成函数形状**的代码。第二轮深扫发现，
既有仓库里价值最高的部分恰恰**没有被抽象过**：它们埋在大函数内部、被业务阈值包裹、或者
住在一个被整体判为"不迁移"的目录里。

第二轮的量化结果：`analysis_v2` 中函数体 ≥100 行的有 **294 个**。其中相当一部分不是业务
编排，而是"通用计算 + 业务参数"糅在一起没拆开。

因此本方案的重点不是"搬哪些函数"，而是**用什么手法把计算从没有抽象的代码里取出来，
并证明取对了**。

## 2. 第二轮深扫：新增的资产面

以下六项在第一版清单里被漏记或误判，合计约 **1.6 万行**可提取计算，是第一版估算的三倍。

### 2.1 表达式算子库 — `factors/expression/`（3700 行）

第一版完全漏掉。这是全仓库最稀缺的一块，因为它是**成体系的算子集合**，不是零散函数。

| 文件 | 行数 | 内容 |
|---|---:|---|
| `functions.py` | 901 | 通达信族算子：`SMA` `EMA` `DMA` `HHV` `LLV` `REF` `DIFF` `SLOPE` `COUNT` `EVERY` `EXIST` `BARSLAST` `BARSLASTCOUNT` `CROSS` `IF` `BETWEEN` + `ts_mean/sum/std/max/min/rank` |
| `phase2_ops.py` | 304 | WorldQuant 族算子：`ts_regression` `ts_ir` `ts_skewness` `ts_kurtosis` `vector_neut` `group_neutralize` `indneutralize` `humpdecay` `pasteurize` `bucket` `days_from_last_change` `last_diff_value` `group_rank_cs` `group_zscore_cs` |
| `cross_sectional_ops.py` | 98 | **第 4 份**截面算子实现（`cs_rank` `cs_zscore` `cs_sum` `cs_mean` `cs_std` `cs_quantile`） |
| `_expression_suite.py` | 916 | 算子测试与套件 |
| `lexer/parser/compiler/evaluator` | 1117 | 表达式引擎本体 |

**判断：算子迁移，引擎不迁移。** 算子（`ts_*`、`group_*`、`vector_neut`、`humpdecay` 等）
是确定型纯函数；lexer/parser/compiler/evaluator 是 DSL 运行时，属于[架构总览](../architecture.md)
第 5 节明确排除的"框架"。

这一项把截面算子的重复份数从 3 修正为 **4**。

### 2.2 向量化面板核 — `factors/batch_compute/panel_compute.py`（约 2400 行）

按族组织的面板级向量化实现：`compute_ma_ema_factors` `compute_oscillator_factors`
`compute_atr_factors` `compute_bollinger_factors` `compute_trend_factors`
`compute_volume_price_factors` `compute_stat_factors` `compute_candlestick_factors`
`compute_price_position_factors` `compute_money_flow_factors` `compute_aroon_rsrs_factors`
`compute_risk_metrics` `compute_momentum_quality_factors`。

**判断：不整体迁移，但它是 B5 的第二个 oracle。** 这些函数与 `indicators/indicators.py`
计算同样的指标，只是形态不同（面板 vs 单序列）。两份独立实现互为差分参照，价值高于
把它们再抄一遍。其中的私有核（`_true_range` `_mad` `_cci_window` `_aroon`
`_rolling_beta_zscore_slope`）可按手法 B 剥出。

### 2.3 PIT 与偏差检查 — `ml/platform/data/pit_panel.py`（约 1500 行）

**第一版的判断错误。** 上一版把整个 `ml/`（约 2.7 万行）划为不迁移，理由是"模型训练与
实验编排"。但 `ml/platform/data/pit_panel.py` 里住着全仓库最难做对的一类计算：

| 函数 | 行 | 性质 |
|---|---:|---|
| `build_pit_panel` | 495 | PIT 面板构建 |
| `compute_tradable_mask` | 623 | 可交易掩码 |
| `apply_disclosure_lag` | 868 | 披露滞后 |
| `_check_disclosure_lag_status` | 812 | 滞后校验 |
| `check_survivorship_bias` | 1043（275 行体） | **存活偏差检查** |
| `_count_trading_days_since_listing` | 1430 | 上市天数 |

存活偏差与披露滞后是[共同框架](https://github.com/yuping322/investment-platform)
5.2 节列为"必须处理的偏差"的头两项，也是回测最容易静默出错的地方。

**判断：`ml/` 的目录级排除改为函数级判断。** `pit_panel.py` 中的时间语义计算按手法 B
剥壳后进入 `quant_core.timeseries`；字段语义（哪个字段算披露时间）属于语义型，留在业务侧。

### 2.4 数据质量规则 — `data_quality/`（8187 行）

`scoring_rules.py`(759) `scoring_core.py`(374) `validation.py`(302) `spot_check.py`(365)
`trust.py`(245)。

**判断：多数不迁移**（阈值、来源注册、信任分属于业务），但其中的**检查原语**可提取：
覆盖率、缺失模式、重复值、跨源差异、异常值检测。这些对应
[Time Series 域](../domains/01-timeseries.md)的 `validate_ohlc` 一节，是现在文档里只写了
名字、没有内容的部分。

### 2.5 闸门内的统计量 — `evaluation/statistics/` + `evaluation/gates/`

结构已实测确认，是手法 B 的教科书案例：

```text
evaluation/statistics/significance/dsr.py
    compute_dsr(...)          纯统计 → 确定型，进 core
    dsr_pass(...)             业务阈值 → 留在业务侧
evaluation/gates/dsr_gate.py
    DSR_THRESHOLD = _protocol_dsr_threshold()    从协议读阈值
    class DSRGate.evaluate(ctx)                  编排 → 留在业务侧
```

同样结构的还有 `robustness/pbo.py::compute_pbo` / `compute_pbo_monte_carlo`、
`significance/fdr.py`、`significance/thresholds.py`（后者是纯业务，不迁）。

### 2.6 策略重叠度 — `short-alpha-admission/review/overlap.py`

`pnl_overlap` `drawdown_overlap` `holding_overlap` `_pair_corr` `_drawdown`。

**判断：确定型，进 `quant_core.evaluation`。** 多策略相似度是跨账户资本协调的直接输入
（对应平台的 `PortfolioRelease` 聚合），且 `analysis_v2/evaluation/robustness/redundancy.py`
的 `detect_redundant_pairs` 与它计算同类问题——两份独立实现，互为 oracle。

### 2.7 第三轮扫描：信号原语、风险统计与学术算法（新增约 5100 行）

第三轮覆盖前两轮未触及的区域，又发现五类。

**（a）信号检测原语 — `signals/`（25 个文件对 `core`/`data` 零依赖）**

约 40 个检测器类，形态统一为 `class XxxSignal: def detect(df) -> Series`。类与注册是壳，
`detect()` 体内是确定型计算：

| 文件 | 检测器 |
|---|---|
| `cross.py` | `EMACrossSignal` `VMACDCrossSignal` `MACrossSignal` `MACDSignal` `RSISignal` |
| `divergence.py` | `RSIDivergenceSignal` `MACDDivergenceSignal` + `_find_local_extrema` `detect_divergence` |
| `rsrs.py` | `compute_rsrs_slope_single` `compute_rsrs_slopes`（已是模块级纯函数）+ 两个信号类 |
| `extreme.py` | `BIASExtremeSignal` `KDJSignal` `WRSignal` `CCISignal` |
| `candlestick.py` | `DojiSignal` `HammerSignal` `HangingManSignal` `ShootingStarSignal` `InvertedHammerSignal` `EngulfingSignal` |
| `patterns.py` | `GoldenCrossSignal` `DeathCrossSignal` `GapUpSignal` `GapDownSignal` `ThreeRisingCandlesSignal` `ThreeFallingCandlesSignal` |
| `multi_timeframe.py` | `MTFCrossSignal` `MTFRSISignal` `MTFMACDSignal` `MTFBollingerSignal` |

**判断：手法 B 的规模化场景。** 剥出 `detect()` 内核为纯函数进
[`signals` 域](../domains/04-signals.md)，检测器类、注册表、`SignalResult` 对象留在业务侧。
`rsrs.py` 的两个模块级函数走手法 A。

排除：`dragon_tiger_timing` `first_board_low_open` `second_board` `news_signals`
`sentiment_*` `llm_signals` `realtime_news_signals`——业务信号，不是原语。

**（b）风险与绩效统计 — `backtesting/risk_*` + 三个文件（约 2400 行）**

前两轮只捞到 `risk_decomp` 的一部分，漏掉大半：

| 文件 | 遗漏的确定型函数 |
|---|---|
| `risk_benchmark.py` | `calculate_alpha_beta` `calculate_information_ratio` `calculate_capture_ratios` `calculate_treynor_ratio` `calculate_rolling_beta` `calculate_relative_drawdown` |
| `risk_drawdown.py` | `compute_recovery_time` `calculate_ulcer_index` `calculate_ulcer_index_series` `compute_absolute_drawdown` |
| `risk_position.py` | `kelly_criterion` `inverse_vol_weights` `rolling_risk_parity_weights` |
| `risk_volatility.py` | `calculate_tail_ratio` `calculate_downside_deviation` `compute_volatility_summary` |
| `risk_decomp.py` | `monte_carlo_var` `factor_risk_decomposition` |
| `statistical_tests.py` | `bootstrap_sharpe_ci` `bootstrap_annual_return_ci` `t_test_against_benchmark` `sensitivity_analysis` |

**（c）两个学术标准算法，前两轮均未提及**

- `backtesting/walk_forward.py::purged_walk_forward_backtest`（约 230 行）——
  **purged / embargo 交叉验证**。时序模型防泄漏的标准做法，做错了整个样本外结论作废。
  这是本次三轮扫描中单个价值最高的发现。
- `backtesting/market_impact.py::almgren_chriss_impact_bps`——
  **Almgren-Chriss 冲击成本模型**，有公开论文可作差分参照，比自拟的 bps 表更可辩护。
  同文件的 `estimate_capacity` `compute_turnover_cost` 一并。

**（d）学术因子的计算内核**

| 来源 | 内核 | 性质 |
|---|---|---|
| `factors/chip_distribution.py`（536 行） | `_triang_pdf` `_calc_cumpdf` `_winner_ratio` `_cost_quantile` | **筹码分布**的三角分布模型，确定型 |
| `factors/capital_gain_overhang.py`（580 行） | `_calc_reference_price` `_cgo_core` | **CGO**（Grinblatt-Han），确定型 |
| `factors/barra.py`（1705 行） | `_calc_yoy_growth_quarter_aware` | 财务同比的**季度感知**计算，难做对的一类 |

这三项是"因子实现属于业务，不迁移"这条规则的例外：它们的**内核**是有公开定义的算法，
只有池与参数属于业务。按手法 B 剥壳。

**（e）评价统计子树 — `evaluation/statistics/`**

| 子目录 | 行 | 可提取 |
|---|---:|---|
| `ic/` | 1614 | `compute_conditional_ic` `compute_rank_ic` `dedup_by_correlation` |
| `regime/` | 569 | `compute_dynamic_thresholds` `classify_market_state` `compute_state_conditional_alpha` |
| `composite/` | 1028 | `compute_correlation` `cluster_factors` `build_composite` |
| `calibration/` | 277 | `calibrate_ic` `calibrate_ir` |

`scoring/`(1875) `factor_quality/`(1067) `audit/`(2013) 是业务映射与审计，不迁移。

另：`timing_engine/bar_builder.py` 的 `_round_to_bar` `_minute_of_day` 是 tick→bar 聚合的
纯部分，归 `timeseries.resample_bars`；其余（`AccumulatingDataSource`、tushare 缓存、
调度）是运行时，不迁移。

`jk2bt/engine/order.py` 的 `will_sell_on_limit_up` `will_buy_on_limit_down` 是可成交性的
第三份实现（已计入）；`order_target_percent` `rebalance_portfolio` 是执行政策，语义型。

### 2.8 三轮汇总

| 项 | 第一版 | 第二版 | 第三版 |
|---|---|---|---|
| 可提取计算面 | 约 5000 行 | 约 1.6 万行 | **约 2.1 万行** |
| 批次数 | 6 | 12 | **15** |
| core 生产行估算 | 2700 | 5050 | **约 7000** |
| 截面算子重复份数 | 3 | 4 | 4 |
| 单项最高价值发现 | winsorize 八份分叉 | 表达式算子库 | **purged walk-forward** |

"能抽取的东西太少"的判断是对的。三轮下来，可提取量翻了四倍，而每一轮增量都来自
**没有被抽象过**的代码——第一轮只看函数名，第二轮才看大函数内部，第三轮才看类的方法体。

### 2.9 第二轮修订汇总

| 项 | 第一版 | 第二版 |
|---|---|---|
| 可提取计算规模 | 约 5000 行 | **约 1.6 万行** |
| 截面算子重复份数 | 3 | **4** |
| `ml/` 处置 | 整体不迁移 | **改为函数级判断**，`pit_panel.py` 部分迁移 |
| 表达式算子库 | 未记录 | **新增，最高优先级之一** |
| 数据质量原语 | 未记录 | 新增 |
| 策略重叠度 | 未记录 | 新增 |

## 3. 三种提取手法

这是本方案的核心。不同形态的代码需要不同的取法与验证方式。

### 手法 A · 提升（Lift）

**适用信号：** 已是纯函数；只 import numpy/pandas/scipy；无全局状态、无 I/O、无配置读取。

**步骤：**

1. 复制函数体到 core 目标模块；
2. 按 [API 设计](../api-design.md)重写签名：keyword-only 参数、显式 `periods_per_year`
   之类的约定值、去掉隐含默认；
3. 补 docstring 的形状、单位、NaN 行为；
4. 写 golden 锚点 + 与原实现的差分测试。

**验证：** 差分测试在随机输入上逐点相等（或差异被记录为口径统一的决定）。

**典型对象：** `indicators/indicators.py` 的 60 个函数、`core/metrics.py`、
`expression/functions.py` 的算子。

### 手法 B · 剥壳（Peel）

**适用信号：** 纯计算被业务阈值、配置读取、协议查表或结果对象包裹。识别特征是同一文件里
既有 `compute_xxx` 又有 `xxx_pass`，或者函数开头有 `threshold = _read_protocol(...)`。

**步骤：**

1. 在原文件里定位纯计算的边界——通常是"读配置"之后、"比阈值"之前的那一段；
2. 把这一段抽成新函数，所有原本从配置读取的量改为参数；
3. **原文件保留一层薄壳调用新函数**，先在原仓库内证明行为不变；
4. 薄壳跑通后，把新函数搬进 core，原仓库改为 import core；
5. 阈值、协议查表、结果对象留在业务侧，不跟着走。

**验证：** 第 3 步之后原仓库全部测试仍通过（这是本手法的关键安全网）；第 4 步之后差分。

**典型对象：** `compute_dsr` / `compute_pbo` / `compute_fdr`、`pit_panel.py` 的时间计算、
`panel_compute.py` 的私有核、`data_quality` 的检查原语。

### 手法 C · 拆解（Carve）

**适用信号：** 计算埋在 100 行以上的函数里，与数据加载、日志、分支编排混在一起。
`analysis_v2` 有 294 个这样的函数。

**这是最危险的一类，必须先锁住行为再动刀。**

**步骤：**

1. **写表征测试（characterization test）**：不理解它、先记录它。用固定输入跑原函数，
   把输出整个 dump 成 golden 文件。此时不判断对错，只锁住现状；
2. 在原函数内部把目标计算提成局部函数，其余不动；表征测试必须仍然逐位通过；
3. 把局部函数提到模块级，参数显式化；表征测试再过一次；
4. 此时它变成了手法 B 的形态，按 B 继续；
5. 若第 1 步发现原函数依赖外部数据无法固定输入 → **放弃拆解**，改为在 core 里按公式
   重新实现，用原函数作事后差分参照。

**验证：** 每一步之后表征测试逐位通过。任何一步不通过就回退该步，不允许"顺手修一下"。

**关键纪律：** 拆解过程中**不修 bug**。发现的缺陷记进清单，等迁移完成、行为被锁住之后，
作为一次显式的数值语义变更处理（[版本与数值语义](../versioning.md)第 2 节）。
边拆边修会让表征测试失去意义，也让差分结论不可信。

**典型对象：** `check_survivorship_bias`(275 行)、`compute_talib_factors`(369 行)、
`single_factor_backtest`(366 行) 中的指标段。

### 手法选择

| 代码形态 | 手法 | 单函数预计工时 |
|---|---|---|
| 纯函数，签名干净 | A | 0.5–1 h |
| 纯计算 + 业务阈值 | B | 1–2 h |
| 埋在大函数里 | C | 3–6 h |
| 依赖外部数据无法固定输入 | C 第 5 步（重写 + 事后差分） | 2–4 h |

## 4. 逐函数迁移协议（Strangler）

每一个函数走同一条七步流水线，不允许跳步：

```text
1. 立表征        原仓库固定输入 → dump 输出 → golden 文件
2. 剥离          按手法 A/B/C 取出纯计算，原仓库保留薄壳
3. 原地验证      原仓库测试全绿（证明剥离没改行为）
4. 落 core       搬进 core，重写签名，显式化参数
5. 差分          core 实现 vs 原实现，随机输入 + 边界输入
6. 锚定          写 golden 锚点进 core 的 tests/golden/
7. 回接          原仓库改为 import core，删除本地实现
```

**第 7 步在 `analysis_v2` 上是可选的**——它的角色已定为算法来源与差分 oracle，不是生产
路径（系统全景 D1）。保留其本地实现反而使它继续充当独立参照。**在业务账户仓库上第 7 步
是必须的**，否则重复实现会继续分叉（跨仓库约定的准入规则第 7 条）。

**第 5 步遇到差异时的处理**，按差异来源分三种：

| 差异来源 | 处理 |
|---|---|
| core 实现有 bug | 修 core，重跑 |
| 原实现有 bug | **不改原实现**，在 core 的 CHANGELOG 记为口径修正，写明受影响的历史结论 |
| 两者都合理（口径分歧） | 停下来，把选择写进 ADR 或 core 的参数，**不静默选一个** |

第三种在 `winsorize`（八份、两种方法）上必然发生。

## 5. 基础设施先行

以下三件在任何函数迁移之前完成，否则每批都要重造一次。

### 5.1 差分测试脚手架

```text
tests/differential/
├── conftest.py        随机面板生成器（固定 seed，覆盖 NaN/常数/单列/空）
├── _oracles.py        对旧实现的调用封装（可选依赖，缺失时 skip）
└── test_*.py          逐族差分
```

关键约束：**core 的运行时依赖不得包含任何 oracle**。`analysis_v2`、TA-Lib、statsmodels、
empyrical、sklearn 全部作为 `[test]` extra；CI 分两个 job，一个只装 core 依赖跑单元测试
（证明零依赖可用），一个装全部跑差分。

### 5.2 Golden 锚点机制

```text
tests/golden/
├── _harness.py        load/compare/update，容差显式声明
└── <module>/<fn>.json 输入摘要 + 期望输出
```

`update` 只能由环境变量显式开启，且必须与 CHANGELOG 的 major 条目同一提交
（[版本与数值语义](../versioning.md)第 5 节）。

### 5.3 表征测试仓（在 `analysis_v2` 侧）

手法 C 的第 1 步需要在**原仓库**跑。因此在 `analysis_v2` 建
`tests/characterization/`，只用于锁住待迁移函数的现状。这些测试迁移完成后删除，
不进入 `analysis_v2` 的长期测试集。

## 6. 修订后的批次

| 批次 | 内容 | 手法 | 生产行 | 测试行 |
|---|---|---|---:|---:|
| **B0** | 基础设施（§5 三项） | — | 200 | 400 |
| **B5** | 技术指标（60 函数） | A | 900 | 1200 |
| **B7** | 时序算子（`ts_*`、通达信族） | A | 600 | 900 |
| **B1** | 截面算子（**4 份**重复，含口径统一） | A + B | 350 | 700 |
| **B8** | WorldQuant 族算子（`vector_neut` `group_*` `humpdecay` `pasteurize` `bucket` 等） | A | 450 | 700 |
| **B2** | 收益与绩效统计 | A | 300 | 550 |
| **B3** | 因子评价（IC 族） | A + B | 400 | 650 |
| **B4** | 稳健性与统计检验（DSR/PBO/FDR/bootstrap） | **B** | 400 | 700 |
| **B9** | PIT 与偏差检查（披露滞后、存活偏差、可交易掩码） | **C** | 500 | 900 |
| **B10** | 数据校验原语（覆盖率、缺失模式、跨源差异） | B | 250 | 450 |
| **B11** | 策略重叠度与冗余度 | A | 200 | 350 |
| **B6** | 风险与组合 | A + B | 500 | 700 |

合计约 **5050 生产行 + 8200 测试行**，是第一版估算（2700 + 4200）的近两倍。

**建议顺序：B0 → B5 → B7 → B1 → B8 → B2 → B3 → B4 → B11 → B6 → B9 → B10。**

排序依据：

- B0 必须最先，否则每批重造脚手架；
- B5/B7 手法最简单、oracle 最硬（TA-Lib + `panel_compute` 两份），用来把流水线跑顺；
- B1 紧随其后——它是重复最严重、修的是真问题的一批，但需要先定 winsorize/zscore 口径；
- B9 排在后面，因为它是唯一大规模使用手法 C 的批次，风险最高，应在流水线成熟后再做；
- B10 最后，因为它与 `timeseries` 域的设计耦合，需要前面几批把数据形态约定跑实。

## 7. 每批的收敛判据

除[迁移清单](inventory.md)第 6 节的六条通用验收外，各批另有专属判据：

| 批次 | 专属判据 |
|---|---|
| B5 / B7 | 与 TA-Lib **和** `panel_compute` 两个独立 oracle 同时对齐；`252` 九处硬编码全部转为必填参数 |
| B1 | 四份实现的差异被逐条记录；`winsorize` 的两种方法都实现且无默认值；零方差 z-score 行为显式化 |
| B8 | 每个算子有 WorldQuant 公开定义或原实现的手算样本；`group_*` 族的分组缺失行为显式化 |
| B3 | `min_observations` 无默认值；`fast_ic` 向量化实现与 `ic_core` 循环实现逐点相等 |
| B4 | 两份同名 `block_bootstrap_ic_test` 逐行比对结论入档；`rng` 显式传入，同 seed 可复现 |
| B9 | 表征测试全程逐位通过；发现的缺陷只记录不修复；字段语义参数化，core 不认识任何具体字段名 |
| B6 | 约束满足性断言（bounds/budget/group 容差内）；求解器作为可选 extra，缺失时清晰报错而非静默降级 |

## 8. 风险与回退

| 风险 | 触发信号 | 应对 |
|---|---|---|
| 手法 C 拆出的行为与原函数不符 | 表征测试不通过 | 回退该步；连续两次不通过则改用 C 第 5 步（重写 + 事后差分） |
| 口径统一导致下游结论变化 | 差分测试大面积失败 | 这是预期结果，不是故障。按版本策略记为 major，写明受影响的历史结论 |
| core 依赖膨胀 | `pyproject.toml` 的运行时依赖增加 | CI 的"零依赖 job"会失败。oracle 一律 test extra |
| 批次做不完积压 | 单批超过两周 | 批次内按族切分，先交付一族并锁 golden，不整批悬空 |
| 边迁移边修 bug | 差分结论解释不清 | 拆解期禁止修 bug（§3 手法 C 纪律）；缺陷进清单，迁移后单独处理 |
| 抽象过度 | 出现 Engine/Manager/Registry 命名 | ADR-0001 与 AGENTS.md 的硬边界；code review 直接拒绝 |

## 9. 与账户骨架的接续

B5 + B7 + B1 + B2 完成后，`investment-platform/templates/account-skeleton` 改造为 core 的
第一个真实调用方，同时补上当前"过于玩具"的部分：

| 当前 | 改造后 | 依赖批次 |
|---|---|---|
| 单序列动量 | PIT 面板 + 截面排序 | B1、B5 |
| 无行业处理 | 行业中性化 | B1、B8 |
| 固定费率 | ADV 分层成本（表由 config 传） | B2 |
| 自算净值回撤 | `quant_core.evaluation` 绩效统计 | B2 |
| 无样本外切分 | walk-forward 分段 | B4 |
| 无归因 | 分组收益与归因输出 | B3 |
| 合成数据 | **保持合成数据** | — |

最后一行是刻意的：骨架接了真实数据源就会腐烂，且无法进 CI。复杂度提升靠**多资产多期
合成面板**表达，不靠接真实行情。
