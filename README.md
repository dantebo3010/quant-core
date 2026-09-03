# quant-core

`quant-core` 是一个面向量化投研与交易系统的可复用技术能力内核。

它只回答“如何正确、确定性地计算”，不回答“公司当前采用哪条策略、是否批准上线、账户应该承担多少业务风险”。具体策略、准入政策、审批状态、生产配置、数据授权和券商账户均不属于本项目。

## 当前阶段

项目处于架构与契约设计阶段，暂不迁移任何旧仓库代码。旧实现必须通过能力准入标准后，才能以重新实现或验证移植的方式进入本项目。

## 设计目标

- 为研究、回测、paper 和 live 提供共享的金融类型与计算语义。
- 同时支持向量化研究路径和事件驱动路径，并能进行交叉验证。
- 把信号、组合目标、风险调整目标、订单、成交、持仓和损益明确分开。
- 将 point-in-time、可知时间、交易时间和接收时间作为一等语义。
- 所有关键计算可重放、可追踪、可验证，不依赖隐式全局状态。
- 通过稳定的 Python API、Arrow/Parquet 数据边界和版本化契约与外部系统互操作。

## 领域包

| 包 | 技术职责 | 设计文档 |
|---|---|---|
| `quant-types` | 金融基础类型、标识、事件与协议 | [Foundation & Types](docs/domains/01-foundation-types.md) |
| `quant-data` | 时间语义、PIT 数据、日历、复权与数据质量 | [Temporal Data](docs/domains/02-temporal-data.md) |
| `quant-features` | 指标、因子、表达式与截面预处理 | [Feature Engine](docs/domains/03-feature-engine.md) |
| `quant-evaluation` | OOS、统计检验、归因与稳健性评估 | [Evaluation](docs/domains/04-evaluation.md) |
| `quant-portfolio` | 风险模型、约束、优化与目标生成 | [Portfolio & Risk](docs/domains/05-portfolio-risk.md) |
| `quant-execution` | 订单语义、成交模型、费用、滑点和市场约束 | [Execution](docs/domains/06-execution.md) |
| `quant-accounting` | 现金、持仓、公司行动、估值和损益账本 | [Accounting](docs/domains/07-accounting.md) |
| `quant-runtime` | 时钟、事件总线、组件生命周期和确定性调度 | [Runtime](docs/domains/08-runtime.md) |
| `quant-simulation` | 向量化与事件驱动仿真、场景和 replay | [Simulation](docs/domains/09-simulation.md) |
| `quant-artifacts` | Run、manifest、哈希、血缘和不可变产物 | [Artifacts](docs/domains/10-artifacts.md) |
| `quant-testkit` | 合约测试、性质测试、基准数据和差分测试 | [Testkit](docs/domains/11-testkit.md) |

## 文档入口

- [文档索引](docs/index.md)
- [总体架构](docs/architecture.md)
- [跨领域契约](docs/contracts.md)
- [术语表](docs/glossary.md)
- [外部体系对照](docs/references.md)
- [质量与验证标准](docs/quality.md)
- [实施路线图](docs/roadmap.md)
- [核心与业务边界 ADR](docs/decisions/0001-core-business-boundary.md)
- [领域包与依赖方向 ADR](docs/decisions/0002-package-boundaries.md)
- [时间与确定性 ADR](docs/decisions/0003-time-and-determinism.md)

## 外部参照

本项目不会复制某一个现有框架，而是采用行业中已经稳定的共同语义：

- Qlib：数据、特征、模型、策略、回测和实验记录的研究链路。
- LEAN：Universe、Alpha/Insight、PortfolioTarget、Risk、Execution 的模块化对象链。
- NautilusTrader：事件驱动、ports and adapters、确定性调度和 backtest/live 共享内核。
- MLflow：Experiment、Run、Artifact、Version 和 Lineage。

详细映射见[总体架构](docs/architecture.md)。

