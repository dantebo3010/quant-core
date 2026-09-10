# quant-core

[English](README.md) | 简体中文

`quant-core` 是一个轻量、无状态的量化计算组件库。

它更接近 NumPy、SciPy、statsmodels 或一组高质量 `utils`，而不是研究平台、交易平台或业务框架。核心只提供可复用的函数、不可变配置对象和薄算法类：调用者传入完整数据与参数，组件返回结果，不读取外部状态，也不负责组织业务流程。

```python
result = function(data, parameters)
next_state = transition(previous_state, event, parameters)
```

## 核心原则

- 无隐藏状态：不使用全局单例、当前工作目录、环境变量或系统当前时间。
- 无 I/O：不下载数据、不连接数据库、不调用券商、不管理文件。
- 无业务规则：不包含策略准入、审批、生命周期、正式配置或账户政策。
- 无运行框架：不提供事件总线、Scheduler、Worker、Run Registry 或部署服务。
- 显式计算：时间、窗口、费用、约束和缺失值处理通过参数传入。
- 小组件优先：函数能解决的问题不创建 Engine、Manager 或 Service。
- 可组合：输出可直接作为另一个组件的输入，但没有中央编排器。

## 组件

| 模块 | 能力 | 文档 |
|---|---|---|
| `quant_core.timeseries` | 内存时间序列对齐、PIT、复权和面板变换 | [Time Series](docs/domains/01-timeseries.md) |
| `quant_core.indicators` | 滚动算子和技术指标 | [Indicators](docs/domains/02-indicators.md) |
| `quant_core.factors` | 因子构造、截面处理和中性化 | [Factors](docs/domains/03-factors.md) |
| `quant_core.signals` | 方向、进出场和目标强度计算 | [Signals](docs/domains/04-signals.md) |
| `quant_core.evaluation` | 因子、信号和绩效评价 | [Evaluation](docs/domains/05-evaluation.md) |
| `quant_core.risk` | 协方差、暴露、风险贡献和压力计算 | [Risk](docs/domains/06-risk.md) |
| `quant_core.portfolio` | 资产分配、约束和组合优化 | [Portfolio](docs/domains/07-portfolio.md) |
| `quant_core.execution` | 调仓差额、费用、滑点和参考成交 | [Execution](docs/domains/08-execution.md) |
| `quant_core.accounting` | 现金、持仓、成本与损益状态转移 | [Accounting](docs/domains/09-accounting.md) |
| `quant_core.backtest` | 纯函数式向量化与事件序列回测 | [Backtest](docs/domains/10-backtest.md) |
| `quant_core.market_rules` | 涨跌停、停牌、T+N 与手数的可成交性判定 | [Market Rules](docs/domains/11-market-rules.md) |

`types` 不再作为领域模块；共享类型按需放入内部 `_typing`、`_results`。`features` 被拆为量化语义更明确的 `indicators`、`factors`、`signals`。完整依据见[模块命名与边界](docs/naming.md)。

以上是领域候选地图，不是已承诺 API。调研已经确认同名能力在主流实现和本地项目中存在多套
不兼容口径；确定型计算必须有独立正确性 oracle，语义型计算还必须满足双消费者契约证据。详见
[领域实现调研](docs/research/domain-implementation-survey.md)和
[ADR-0004](docs/decisions/0004-consumer-driven-admission.md)。

## 不属于本项目

```text
数据源和数据发布        → 外部应用或 adapter
策略定义与研究流程      → 后续业务项目
Experiment/Run/Artifact → 外部工具，例如 MLflow
任务调度和事件总线      → 外部 runtime
准入、审批和生命周期    → 后续业务项目
券商和实盘连接          → 外部 adapter/runtime

唯一的薄例外是 `quant_core.runtime`：它只校验消费者传入的准入回执并调用消费者自己的
Adapter，不读取文件、不调度任务，也不定义 ETF/SAA 的请求和结果协议。详见
[ADR-0007](docs/decisions/0007-thin-runtime-kernel.md)。
CLI、API、UI 和报表      → 外部应用
```

## 文档

- [设计总览](docs/architecture.md)
- [模块命名与边界](docs/naming.md)
- [API 设计](docs/api-design.md)
- [组件索引](docs/index.md)
- [工程质量](docs/quality.md)
- [版本与数值语义](docs/versioning.md)
- [实施路线图](docs/roadmap.md)
- [开源项目对照](docs/references.md)
- [领域实现调研：先观察，再设计 API](docs/research/domain-implementation-survey.md)
- [迁移清单：从既有仓库到 quant-core](docs/migration/inventory.md)
- [迁移技术方案](docs/migration/plan.md)
- [详细技术方案：包结构、签名规范与实施](docs/migration/technical-spec.md)
- [CHANGELOG](CHANGELOG.md)
- [消费者驱动的能力准入](docs/decisions/0004-consumer-driven-admission.md)
- [交易所规则作为独立模块](docs/decisions/0005-market-rules-module.md)
- [按正确性来源分档的准入](docs/decisions/0006-admission-tiers.md)

当前已迁入 `timeseries`、`indicators`、`factors`、`evaluation`、`risk`、`portfolio` 和
`execution` 的确定型候选实现；`signals`、`accounting`、`backtest` 和 `market_rules` 仍需按语义
准入规则逐项判断。完整验收状态见
[领域实现调研与现状核对](docs/research/domain-implementation-survey.md)。在 golden、独立 oracle
和已知数值边界闭环前，这些 API 不视为稳定版。
