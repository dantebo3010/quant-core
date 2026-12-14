# 实施路线图

路线图按组件价值推进，不建设平台基础设施。

**状态（B19 完成）**：11 个候选模块目录全部建立并有公开函数（`timeseries`/`indicators`/
`factors`/`evaluation`/`risk`/`portfolio`/`execution`/`signals`/`accounting`/`market_rules`/
`backtest`），另加 B19 新建的 `attribution`，对应 B0–B19 共 19 个以上批次，见
[CHANGELOG.md](https://github.com/yuping322/quant-core/blob/main/CHANGELOG.md)。**重要限定**：
`signals`、`accounting`、`market_rules`、`backtest` 四个模块是在 ADR-0004/ADR-0006 通常要求的
"两个真实消费者"证据**没有齐备**的情况下建的——用户在 2026-09-08 明确要求跳过这道门槛
（"我自己拍板写出来"），这是记录在案的显式例外，不是准入规则被悄悄放弃；每个模块自己的
`__init__.py` 文档字符串和 CHANGELOG Batch 18 条目都重复了这一点，任何一个函数被真实消费者
使用后行为不匹配，都应该被视为预期中的、需要回来修的开放问题，而不是回归。`attribution`
不在此例外范围内——两个函数都是 Tier 1（确定型公式，`analysis_v2/backtesting/attribution.py`
直接可用作独立 oracle 并已做差分验证），按 ADR-0006 正常准入。

B19 补上了用户在同一轮对话里另行提出、当时未处理的策略基础设施缺口：`timeseries.calendar`/
`timeseries.universe`（session 位移、PIT 动态成分股、拆分/分红后复权、退市收益假设）、
`signals.alpha`（`AlphaOutput` 契约 + `combine_alpha_outputs`）、
`portfolio.expected_returns`（历史均值、EWMA、Black-Litterman 后验）、`portfolio.scoring`
（`rank_weights`/`zscore_weights`/`softmax_weights`——三个明确命名的口径，不是含糊的单一
`score_weights` 默认公式，用户对此有明确要求）、`portfolio.hrp`（层次风险平价，已与 scipy
差分验证）、`portfolio.scaling`（波动率目标缩放）、`portfolio.optimization` 的
`exposure_matrix`/`exposure_bounds`/`max_weights`/`turnover_penalty` 扩展（连续因子暴露、
流动性/ADV 约束、成本感知优化）、`execution.liquidity`（ADV 参与率上限公式）。详见
CHANGELOG.md Batch 19 条目。

B24–B27（[factor-core-plan.md](migration/factor-core-plan.md) 的 F1–F4）把因子计算的无状态
部分补齐：B24 让 `indicators` 全部 58 个既有函数轴多态化（接受 `pd.Series` 或宽面板，
`f(panel)[col] == f(panel[col])`），不新增公开函数；B25 新增 6 个因子构造原语
（`momentum`/`reversal`/`realized_volatility`/`amihud_illiquidity`/`value_ratio`/
`combine_factors`）；B26 扫完 `analysis_v2` 表达式引擎两个源文件剩余的 14 个算子
（`dma`/`ts_zscore`/`ts_argmax`/`ts_argmin`/`ts_corr`/`ts_cov`/`decay_linear`/`ts_product`/
`ts_av_diff`/`quantile`/`vec_avg`/`vec_sum`/`vec_min`/`vec_max`）；B27 新增
`factors.fundamental`（`cumulative_to_quarterly`/`trailing_twelve_months`/
`year_over_year`，报表期确定型算术，PIT 字段语义留给调用方）。该计划的 F5（292 个具名
Alpha101/Alpha191 公式）已在计划文档 D3 决定不做——公式本身留在业务仓库，这四批已经把它们
会用到的算子全部准备好。`indicators`/`factors` 的候选能力清单（[02](domains/02-indicators.md)/
[03](domains/03-factors.md)）已按此回填；`factors` 内 `group_ops.py` 与部分 `transforms.py`
函数是 B1/B8 遗留，尚未轴多态化，不在 F1–F4 范围内。

Phase 1/2 完成情况见前一版说明（`risk`/`portfolio` 的全部函数、`evaluation` 的
`permutation_test_mean`）。Phase 3 的 `execution` 目标到交易与参考成交函数已完成；`accounting`
现已实现（平均成本记账法，非 FIFO；float 而非 Decimal——两者都是本次显式拍板的选择，非默认
值，见 `accounting/types.py` 模块文档字符串）。`market_rules`（ADR-0005）已实现，`is_buyable`/
`is_sellable` 与 `short-alpha-admission::_exit_tradable` 做了差分验证；ADR-0005 原本要求的
第三方 oracle `jk2bt` 经核实是一个公开但完全空的仓库，无法比对。Phase 4 的 `backtest` 组合层
（`backtest_weights`/`rebalance_backtest`/`compare_paths`/
`reconcile_vectorized_and_event_results`）已实现。`signals` 的确定型算子
（`cross_above`/`cross_below`/`threshold_signal`/`top_k_signal`/`long_short_quantiles`）与
语义算子（`hold_signal`/`debounce_signal`/`combine_signals`）均已实现——后三者的冲突/边界策略
（反手、entry/exit 优先级、tie-break）是本次显式拍板的选择，同样标注为待真实消费者验证的
开放问题。**逐函数状态不再以本文件或
[迁移清单](migration/inventory.md) 的旧批次表为准**——inventory.md 停留在 B6，晚于它完成
的 B7–B17 从未回填——权威来源是机器可读的 [`migration/catalog.yaml`](migration/catalog.yaml)
（每个公开函数一条：来源文件、批次、oracle、消费者、状态），由 `scripts/check_catalog.py`
在 CI 中强制与实际代码同步，不会再产生这种漂移。已有两个真实业务仓库依赖
quant-core——`short-alpha-admission`（B16，`cumulative_nav`/`drawdown_series`）与
`factor-portfolio-engine`（B17，`project_psd`）——均由 `check_catalog.py --require
consumers` 独立核实（grep 下游仓库源码，而非只信任 catalog.yaml 的记录）。

领域函数清单已被实现调研证明包含多项未决口径；各 Phase 只排序已通过 Phase 0 的能力，
不得按文档中的候选签名直接批量实现。见
[领域实现调研](research/domain-implementation-survey.md)。

## Phase 0：正确性来源与契约证据

- 先按 ADR-0006 判断候选是确定型计算还是语义型计算；
- 确定型计算必须有教科书、论文、成熟库或手算提供的独立预期结果；
- 语义型计算必须记录至少两个真实调用场景，并比较输入、输出、时间、单位、缺失值和精度；
- 没有第二个真实消费者的语义型计算留在业务仓库，不为未来复用预建公共 API。

退出条件：确定型能力有独立 oracle；语义型能力另有两份可追溯的消费者证据和最小公共契约。
详细规则见 [ADR-0004](decisions/0004-consumer-driven-admission.md) 与
[ADR-0006](decisions/0006-admission-tiers.md)。后续 Phase 只表示已获准能力的实现顺序。

## Phase 1：基础数值工具

- 建立 `timeseries`、`indicators`、`factors`、`signals`、`evaluation` 模块。
- 实现索引对齐、PIT join、收益、滚动、因子截面处理和信号函数。
- 建立小型手算 fixture 与差分测试。

退出条件：可以从一份调用者传入的日线 DataFrame 计算指标、因子、信号、forward return 和 IC，全程无 I/O、无全局配置。

## Phase 2：组合工具

- 建立独立的 `risk` 与 `portfolio` 模块；
- 协方差、风险贡献、暴露与压力估计；
- 等权、逆波动、最小方差、均值方差；
- bounds、budget、group exposure 和 turnover 约束；
- 求解状态和残差结果。

退出条件：函数接受矩阵、labels 和约束参数，返回可检查的权重与诊断，不读取策略或账户配置。

## Phase 3：执行与会计计算

- target-to-trade；
- 手数与最小交易金额；
- 费用、税费、滑点；
- fill 对现金和持仓的纯状态转移；
- realized/unrealized PnL。

退出条件：给定旧状态和事件，能够纯函数式计算新状态并通过现金/持仓守恒测试。

## Phase 4：轻量回测函数

- 建立 `backtest` 模块；
- vectorized rebalance backtest；
- 对调用者提供的事件序列做 fold；
- 路径对比工具；
- 不创建 Runtime、Scheduler 或 EventBus。

退出条件：简单策略可以由外部脚本组合组件完成回测，而 `quant-core` 本身不知道策略名和运行阶段。

## 批次与逐函数清单

Phase 1—2 已完成的部分，逐函数状态见 [`migration/catalog.yaml`](migration/catalog.yaml)
（每条记录来源文件、批次号、oracle、消费者、状态，条目数随批次增长，以文件实际内容为准）。
[迁移清单](migration/inventory.md) 只覆盖到 B6，作为最初的扫描记录保留，不再更新——B7 之后
的批次只记录在 [CHANGELOG.md](https://github.com/yuping322/quant-core/blob/main/CHANGELOG.md) 和 catalog.yaml 里。提取手法与批次划分原则见
[迁移技术方案](migration/plan.md)；B0–B15 的完成顺序是
B0 → B5 → B1 → B2 → B3 → B3续+B4 → B7 → B8 → B12 → B13 → B11 → B6 → B14 → B9 → B10
（见 CHANGELOG.md 各批次条目的先后）；B16 起转入大规模回接与增量提取，不再是一次性批次序列。

## Phase 5：选择性提取旧能力

在 Phase 0 条件成立后，按函数级别评估：

- `analysis_v2`：按 `timeseries`、`indicators`、`factors`、`signals`、`evaluation` 重新归类后，提取 PIT、指标、因子评价和组合算法；
- `factor-portfolio-engine`（FPE）：优化目标、约束和诊断函数；
- JK2BT：仅提取通用费用、撮合或会计公式；
- QSearch：只提取统计方法，不迁移搜索流程和治理逻辑。

明确不迁移：CLI、数据下载、缓存管理、Run 目录、Registry、Workflow、策略包和生产配置。
