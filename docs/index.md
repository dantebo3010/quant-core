# quant-core 文档索引

## 阅读顺序

1. [总体架构](architecture.md)：为什么这样拆分、领域关系和运行模式。
2. [跨领域契约](contracts.md)：稳定对象、时间语义、数据格式与错误模型。
3. [术语表](glossary.md)：统一 Feature、Signal、Target、Order 等概念。
4. [外部体系对照](references.md)：与 Qlib、LEAN、NautilusTrader、MLflow 的对应关系。
5. [质量与验证标准](quality.md)：一项能力达到什么标准才允许发布。
6. [领域设计](domains/01-foundation-types.md)：逐个领域阅读详细设计。
7. [实施路线图](roadmap.md)：从零开始的交付顺序。

## 领域设计

1. [Foundation & Types](domains/01-foundation-types.md)
2. [Temporal Data](domains/02-temporal-data.md)
3. [Feature Engine](domains/03-feature-engine.md)
4. [Evaluation](domains/04-evaluation.md)
5. [Portfolio & Risk](domains/05-portfolio-risk.md)
6. [Execution](domains/06-execution.md)
7. [Accounting](domains/07-accounting.md)
8. [Runtime](domains/08-runtime.md)
9. [Simulation](domains/09-simulation.md)
10. [Artifacts](domains/10-artifacts.md)
11. [Testkit](domains/11-testkit.md)

## 架构决策

- [ADR-0001：核心技术与业务语义边界](decisions/0001-core-business-boundary.md)
- [ADR-0002：领域包和依赖方向](decisions/0002-package-boundaries.md)
- [ADR-0003：时间语义与确定性](decisions/0003-time-and-determinism.md)

## 文档状态

当前所有文档均为 `Draft`。首个垂直切片通过后，将相关契约提升为 `Accepted`；没有测试实现支撑的设计不得标记为稳定。

