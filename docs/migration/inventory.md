# 迁移清单：从既有仓库到 quant-core

> 状态：Draft
>
> 日期：2026-09-04
>
> 依据：[ADR-0006 按正确性来源分档的准入](../decisions/0006-admission-tiers.md)、
> [版本与数值语义](../versioning.md)
>
> 本清单基于逐文件、逐函数的实际扫描，不是方向性建议。每一行都可以直接开工。
>
> **修订提示（2026-09-04）**：第二轮深扫发现本清单遗漏约 1.1 万行可提取计算
> （表达式算子库、PIT 与偏差检查、数据校验原语、策略重叠度），并纠正两处判断
> （`ml/` 不应整体排除；截面算子重复份数为 4 而非 3）。修订与提取手法见
> [迁移技术方案](plan.md)，批次以技术方案第 6 节为准。

## 1. 扫描口径

扫描范围：`analysis_v2/analysis_v2/`（约 35 万行）、
`short-alpha-admission/src/short_alpha_admission/`（约 1.3 万行）、
`stock-website-crawler/jk2bt-main/jk2bt/`。

对每个候选函数记录四件事：

1. **档位**——确定型还是语义型（ADR-0006 的判据）；
2. **重复份数**——同一计算在既有仓库里被实现了几次；
3. **差分 oracle**——迁移后拿什么验证正确性；
4. **参数化雷**——有哪些"约定俗成但各库默认不同"的取值被写死了。

第 4 项是本次扫描最重要的产出。它决定迁移是"搬运"还是"统一"。

## 2. 总览：重复度是主要发现

| 计算 | 既有实现份数 | 位置 |
|---|---:|---|
| `winsorize` | **8** | `factors/quant_lab/transform.py`、`factors/preprocess.py`(×2)、`factors/transforms.py`、`indicators/kernels/cross_sectional.py`、`indicators/quant_lab_factors.py`、`ml/platform/ml/preprocessing/factor_preprocessor.py`、`core/preprocess.py` |
| `max_drawdown` | **5** | `core/metrics.py`、`indicators/indicators.py`、`evaluation/robustness/metrics_daily.py`、`backtesting/risk_drawdown.py`、`factors/batch_compute/panel_compute.py` |
| 截面 IC | **4** | `core/ic_core.py`(×2)、`core/_ic_kernels.py`、`ml/platform/components/backtest/rolling_backtest.py`（另有 `core/fast_ic.py` 的向量化实现） |
| 截面 z-score | **3** | `factors/cross_section_ops.py`、`indicators/kernels/cross_sectional.py`、`core/preprocess.py` |
| 年化/Sharpe/Sortino | **3** | `core/metrics.py`、`evaluation/robustness/metrics_daily.py`、`indicators/indicators.py` |
| `block_bootstrap_ic_test` | **2** | `core/ic_core.py:285`、`evaluation/robustness/bootstrap.py:19`（同名，两个文件） |
| 交易成本与滑点 | **2** | `analysis_v2/backtesting/cost_model.py`、`short-alpha-admission/execution/simulator.py` |
| 可成交性判定 | **3** | `analysis_v2/indicators/price_limit.py`、`short-alpha-admission/execution/accounting.py::_exit_tradable`、`jk2bt/api/limit_api.py` |

**结论：迁移的价值不在于减少行数，在于消灭口径分叉。** 八份 winsorize 不是八份重复代码，
是八种可能不同的结果。

## 3. 第一档（确定型）：可立即建设

按批次排序。批次内的函数共享测试夹具，一次做完再进下一批。

### B1 · 截面算子（`quant_core.factors`）

最优先，因为它重复度最高、口径分叉最严重，且是 B2/B3 的输入。

| 目标函数 | 主要来源 | 重复份数 | 差分 oracle |
|---|---|---:|---|
| `cross_rank(values, *, method, pct)` | `factors/cross_section_ops.py::cross_rank`、`kernels/cross_sectional.py::cs_rank` | 3 | pandas `rank` + 手算 |
| `cross_zscore(values, *, ddof, zero_variance)` | 同上 `cross_zscore` / `cs_zscore` / `standardize_panel` | 3 | 手算 |
| `winsorize(values, *, method, limits)` | 上表八处 | **8** | scipy `mstats.winsorize`（分位数法）+ 手算（MAD 法） |
| `neutralize(values, exposures)` | `cross_section_ops.py::ind_neutralize`、`kernels::cs_neutralize`、`cs_regress_residual` | 3 | statsmodels OLS 残差 |
| `demean(values, by)` | `kernels::cs_demean` | 1 | 手算 |

**必须在迁移时统一的口径分歧（已实测）：**

- **`winsorize` 有两种互不兼容的方法。** 分位数法（`q=0.01` 截断两端）与 MAD 法
  （`median ± n × MAD × 1.4826`，`n=3.0`）。两者对厚尾分布给出显著不同的结果。
  core 必须用 `method="quantile" | "mad"` 显式区分，**不设默认值**——默认哪个都会让
  一半调用方静默改变行为。
- **零方差时 z-score 的返回值三家不同。** `factors/cross_section_ops.py::cross_zscore`
  返回 `NaN`（`std.replace(0, np.nan)`），`core/preprocess.py::standardize_panel` 返回
  `0.0`，`kernels` 的行为需在迁移时实测确认。这个差异在常数因子（如全市场同值的哑变量）
  上会直接改变组合权重。core 用 `zero_variance="nan" | "zero" | "raise"` 显式化。
- **`ddof` 不一致。** `factors/cross_section_ops.py::rolling_std` 显式写了 `ddof=0`
  （numpy 惯例），而 `cross_zscore` 走 pandas `.std()` 默认 `ddof=1`。同一模块内两种约定。
- **rank 的截断不一致。** `safe_rank` 把百分位裁剪到 `[0.01, 0.99]`，`cross_rank` 不裁剪。
  裁剪与否影响后续 z 变换的尾部。
- **`standardize_panel` 原地修改输入**（`panel[col] = ...` 后 `return panel`），
  违反[API 设计](../api-design.md)第 2 节。迁移时改为返回新对象，并加"不修改输入"测试。

### B2 · 收益与绩效统计（`quant_core.evaluation`）

| 目标函数 | 主要来源 | 重复份数 | 差分 oracle |
|---|---|---:|---|
| `simple_returns` / `log_returns` | 分散在各处 | 多 | 手算 |
| `cumulative_nav` | `evaluation/robustness/metrics_daily.py` | 2 | 手算 |
| `annualized_return(returns, *, periods_per_year)` | `core/metrics.py`、`metrics_daily.py` | 2 | empyrical |
| `annualized_volatility` | 同上 | 2 | empyrical |
| `sharpe_ratio` | `core/metrics.py`、`metrics_daily.py` | 2 | empyrical |
| `sortino_ratio` | `metrics_daily.py`、`indicators/indicators.py::sortino_ratio` | 2 | empyrical |
| `drawdown_series` / `max_drawdown` | 上表五处 | **5** | empyrical |
| `calmar_ratio` | `core/metrics.py`、`metrics_daily.py` | 2 | empyrical |
| `win_rate` / `max_consecutive_loss` | `metrics_daily.py` | 1 | 手算 |
| `turnover` | `backtesting/metrics.py::calculate_turnover` | 1 | 手算 |

**参数化雷：`252` 在 `analysis_v2/indicators/indicators.py` 里被硬编码 9 次**
（行 426、754、796、837、849、945、1014、1036、1043）。core 的所有年化函数必须强制接收
`periods_per_year`，不提供默认值——A 股 244/252、周频 52、月频 12 的选择属于调用方。

`indicators/indicators.py::max_drawdown` 是**滚动窗口**版本（返回序列），
`core/metrics.py::max_drawdown` 是**全样本**版本（返回标量）。两者都要，但必须分名：
`rolling_max_drawdown` 与 `max_drawdown`。混用是当前一个真实的踩坑点。

### B3 · 因子评价（`quant_core.evaluation`）

| 目标函数 | 主要来源 | 重复份数 | 差分 oracle |
|---|---|---:|---|
| `cross_sectional_ic(factor, forward_returns, *, method, min_observations)` | `core/ic_core.py:32` | 4 | `scipy.stats.spearmanr` 逐日循环 |
| 向量化实现 | `core/fast_ic.py::_vectorized_rank_ic` | — | 其 docstring 明确声称与 `ic_core` 等价，**天然的差分对** |
| `ic_mean` / `ic_std` / `ic_ir` / `ic_positive_ratio` | `core/ic_core.py` | 1 | 手算 |
| `ic_significance` / `ic_newey_west_tstat` | `core/ic_core.py` | 1 | statsmodels HAC |
| `ic_decay` / `ic_half_life` | `core/ic_core.py`（另有 `_legacy` 版本） | 2 | 手算 |
| `ic_confidence_interval` | `core/ic_core.py` | 1 | scipy |
| `quantile_returns` / 分组收益 | `evaluation/` 多处 | 多 | Alphalens |

**参数化雷：`min_stocks` 默认值不一致。** `core/ic_core.py::cross_sectional_ic` 用 `5`，
`core/_ic_kernels.py::cross_sectional_ic_fast` 用 `10`。同一份面板走不同入口得到不同 IC
序列。core 统一命名为 `min_observations` 且**不设默认值**。

`ic_half_life` 用 `scipy.optimize.curve_fit` 拟合，属于数值优化——需要显式的初值、
边界和不收敛行为，不能静默返回 NaN。

### B4 · 稳健性与统计检验（`quant_core.evaluation`）

| 目标函数 | 主要来源 | 重复份数 | 差分 oracle |
|---|---|---:|---|
| `block_bootstrap(values, *, block_size, n_resamples, rng)` | `core/ic_core.py:285`、`evaluation/robustness/bootstrap.py:19` | **2（同名）** | 固定 `rng` 的手算 |
| `benjamini_hochberg(p_values, *, alpha)` | `evaluation/robustness/bootstrap.py:99` | 1 | statsmodels `multipletests` |
| `deflated_sharpe_ratio` | `evaluation/gates/dsr_gate.py` | 1 | 原论文公式手算 |
| `probability_of_backtest_overfitting` | `evaluation/gates/pbo_gate.py` | 1 | 原论文公式 |
| `effective_dimension` | `evaluation/robustness/redundancy.py` | 1 | 特征值手算 |
| `rolling_metrics` / `stability_score` | `evaluation/robustness/stability.py` | 1 | 手算 |
| `walk_forward_split` | `evaluation/robustness/walk_forward.py` | 1 | 手算切分边界 |

两份 `block_bootstrap_ic_test` 同名不同文件，是最典型的"不知道自己复制过"案例
（跨仓库约定 6 存在的理由）。迁移时必须先逐行比对再合并，不能假设它们等价。

`rng` 必须显式传入 `numpy.random.Generator`，不使用全局随机状态
（见 [API 设计](../api-design.md) 第 6 节）。

### B5 · 技术指标（`quant_core.indicators`）

来源单一且干净：`analysis_v2/indicators/indicators.py` 共 60 个函数、1222 行，
**对 `analysis_v2` 其他包零 import，只依赖 numpy 与 pandas**。是全仓库最容易迁移的一块。

分组：

- **滚动均线**：`ma` `ema` `sma` `wma` `kama`
- **趋势与震荡**：`macd` `rsi` `kdj` `wr` `cci` `adx` `dmi` `sar` `bias` `roc` `momentum`
- **波动**：`atr` `atr_norm` `volatility` `parkinson_volatility` `garman_klass_volatility`
  `rogers_satchell_volatility` `variance` `skewness` `kurtosis` `downside_risk` `var_95`
- **通道与位置**：`boll` `boll_width` `highest` `lowest` `hhv` `llv` `percentile_rank`
  `distance_to_high` `distance_to_low` `breakout_strength`
- **量价**：`obv` `vwma` `mfi` `cmf` `force_index` `vol_ratio` `efficiency_ratio`
- **K 线形态**：`body_ratio` `upper_shadow_ratio` `lower_shadow_ratio`
  `close_location_value` `high_low_ratio` `close_open_ratio`
- **信号原语**：`cross_up` `cross_down` `ma_multi_align`

差分 oracle：TA-Lib（作为可选测试依赖，不作为运行依赖）。

**迁移时必须处理的三件事：**

1. 上文的 `252` 硬编码九处；
2. `sortino_ratio` 与 `max_drawdown` 属于绩效统计而非指标，迁移时归入 B2 的
   `evaluation`，不留在 `indicators`；
3. `talib_wrapper.py` 引入 C 依赖，与"轻量零件箱"定位冲突——**不迁移**，
   TA-Lib 只作为测试期的差分参照。

### B6 · 风险与组合（`quant_core.risk` / `quant_core.portfolio`）

| 目标函数 | 主要来源 | 差分 oracle |
|---|---|---|
| `sample_covariance` / `ewma_covariance` | `backtesting/optimization.py` | numpy |
| `ledoit_wolf_shrinkage` | `backtesting/optimization.py:16` | sklearn `LedoitWolf` |
| `risk_contribution` | `backtesting/risk_decomp.py` | 手算 |
| `equal_weight` / `inverse_volatility` | 分散 | 手算 |
| `min_variance_weights` / `mean_variance_weights` | `optimization.py::_mvo_solve` | CVXPY |
| `risk_parity_weights` | `optimization.py:291` | 手算收敛检查 |
| 约束投影（bounds / budget / group） | `backtesting/portfolio/constraints.py`（11 个函数） | 约束满足性断言 |

`black_litterman_optimization` 与 `compute_efficient_frontier` 暂不迁移：前者需要主观观点
输入（属于业务），后者是可视化辅助。

求解器后端（CVXPY 等）作为可选 extra，核心提供输入整理与结果校验，不自研 solver。

## 4. 第二档（语义型）：等第二个业务仓库

这些**不进** core，先在各业务仓库各写各的。列在这里是为了标记"知道它重复，但故意不动"。

| 计算 | 现有实现 | 为什么是语义型 |
|---|---|---|
| 可成交性判定 | `price_limit.py`、`_exit_tradable`、`limit_api.py`（3 份） | "什么算封板"（收盘价等于限价？0.999 容差？）、"停牌用成交量为零还是缺失 bar 判断"——两个团队会给出不同但都合理的答案。归属已定（[ADR-0005](../decisions/0005-market-rules-module.md)），但维持 Proposed |
| 交易成本口径 | `cost_model.py`、`execution/simulator.py`（2 份） | 公式（`turnover × rate`）是确定型；"印花税算在哪一侧""滑点用固定 bps 还是 ADV 分层"是语义型。short-alpha 的五档 ADV 表（≥0.9→15bp，≥0.7→25，≥0.5→35，≥0.3→50，else→80）是一种选择，不是唯一正确答案 |
| 账本状态转移 | `execution/accounting.py::daily_pnl` | 分批建仓的配对规则（FIFO / 加权平均）、止损覆盖层的优先级、费用归属，都随账户策略不同 |
| PIT 字段语义 | `short-alpha` 的 `data/release.py` | 用哪个时间戳截断、修订版本如何取舍，属于数据契约 |
| 分组回测与调仓时序 | `backtesting/strategy_runner.py` | 调仓发生在哪个 bar、成交价用什么基准，是执行政策 |

**拆分原则：公式归确定型，口径归语义型。** 例如成本模型可以现在就把
`turnover × rate` 和"给定 ADV 分位查表得到 bps"这两个纯函数迁进 core（后者的**表**由调用方
传入），而"这张表长什么样"留在业务仓库。

## 5. 明确不迁移

| 来源 | 理由 |
|---|---|
| `analysis_v2/data/`、`data_download/`（约 2.7 万行） | I/O、数据源、缓存（ADR-0003） |
| `analysis_v2/strategies/`（约 2.1 万行） | 策略定义属于业务 |
| `analysis_v2/ml/`（约 2.7 万行） | 模型训练与实验编排，属于研究层 |
| `analysis_v2/cli_commands/`（约 3.2 万行） | CLI 属于应用 |
| `analysis_v2/factors/` 的具体因子（约 11 万行） | 因子实现自带业务语义（池、频率、中性化方案）；只迁移其中的**算子**（B1） |
| `indicators/qlib.py` | 依赖 `os` / `shutil` / `tempfile`，有 I/O |
| `indicators/talib_wrapper.py` | C 依赖，破坏轻量定位 |
| `evaluation/gates/` 的**闸门编排** | 阈值与通过判据属于业务；只迁移其中的**统计量**（B4） |
| `jk2bt/` 的社区策略、`QuantsPlaybook` | 第三方版权，不得进入任何可能共享的仓库 |

`analysis_v2` 的角色由此明确：**算法来源与差分 oracle，而非迁移对象**。
（对应系统全景文档的未决决策 D1。）

## 6. 批次与验收

| 批次 | 内容 | 预计生产行 | 预计测试行 | 前置 |
|---|---|---:|---:|---|
| B1 | 截面算子 | 250 | 500 | 无 |
| B2 | 收益与绩效统计 | 300 | 550 | 无 |
| B3 | 因子评价 | 400 | 650 | B1、B2 |
| B4 | 稳健性与统计检验 | 350 | 600 | B2、B3 |
| B5 | 技术指标 | 900 | 1200 | 无 |
| B6 | 风险与组合 | 500 | 700 | B2 |

每批的验收条件相同，缺一不算完成：

1. 每个公共函数有独立预期结果（成熟库差分 或 手算样本）；
2. 每个公共函数有 golden 锚点（[版本与数值语义](../versioning.md) 第 5 节）；
3. 上文列出的参数化雷全部显式化，不留隐含默认；
4. "不修改输入"测试；
5. NaN、空输入、常数序列、样本不足四类边界的行为写进 docstring 并被测试；
6. 与 `analysis_v2` 对应实现的差分测试通过，或**差异被显式记录为口径统一的决定**。

第 6 条的第二种情形会很常见（比如 winsorize 统一后必然与八份实现中的至少七份不同）。
这类差异必须写进 CHANGELOG 的"谁会受影响"，见版本策略第 4 节。

**建议顺序：B5 → B1 → B2 → B3 → B4 → B6。** B5 排第一不是因为它最重要，
而是因为它来源单一、零内部依赖、有 TA-Lib 作 oracle，适合把测试脚手架和 golden 机制先跑通；
真正的价值在 B1 和 B2（消灭口径分叉）。

## 7. 与账户骨架的关系

`investment-platform/templates/account-skeleton` 当前已调用 core 的确定型计算：动量、截面排名和
绩效统计；数据可见性、目标、执行口径和账本仍留在账户侧。

B1、B2 与 B5 落地后，骨架已按以下方式改造，成为 core 的**第一个示例调用方**。它证明调用
边界可行，但不替代独立正确性 oracle，也不算语义型能力的第二个真实业务消费者：

| 骨架现有位置 | 改为调用 |
|---|---|
| `signal.py` 的动量计算 | `quant_core.indicators` + `quant_core.factors.cross_rank` |
| 自算的净值与回撤 | `quant_core.evaluation` 的绩效统计 |
| `execute.py` 的成本公式 | `quant_core.execution` 的费用纯函数（口径参数仍由 `config.py` 传入） |
| `ledger.py` | **不改**——账本是语义型，留在业务仓库 |

改造后骨架仍必须能独立运行：core 是零件箱，不是运行时。同时骨架应升级到更接近真实账户的
复杂度——PIT 面板而非单序列、行业中性化、ADV 分层成本、walk-forward 分段、归因输出——
这些正是当前版本"过于玩具"的地方，也是 B1/B2/B3 落地后自然能表达的东西。

顺序不能颠倒：**先有 core 的函数，再改骨架去调用**，否则骨架会先长出自己的一套抽象，
而那套抽象随后又要推翻。
