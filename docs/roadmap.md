# 实施路线图

- 状态：Draft
- 原则：先契约和垂直切片，后迁移旧能力。

## Phase 0：架构冻结

- 接受核心/业务边界 ADR。
- 接受领域依赖图和命名规范。
- 为首批跨领域对象建立 versioned schema。
- 建立 workspace、CI、文档和包发布骨架。

退出条件：新功能能够被明确路由到唯一领域，不再通过新增“大而全模块”解决边界问题。

## Phase 1：最小可信基础

实现：

- `quant-types`；
- `quant-data` 的 calendar、PIT 和 DatasetManifest；
- `quant-artifacts` 的 hash、RunManifest 和 replay；
- `quant-testkit` 的最小 fixture。

退出条件：一份固定日线数据能够校验、冻结、加载和重放。

## Phase 2：向量化研究切片

实现：

- 一个简单收益/动量特征；
- winsorize、standardize、neutralize；
- forward return；
- IC、分组收益和 Walk-Forward；
- 标准 EvaluationResult。

退出条件：固定数据和参数得到确定性的 FeatureFrame 与 EvaluationResult，且通过时间泄漏测试。

## Phase 3：组合切片

实现：

- PortfolioTarget；
- 权重约束；
- 均值-方差和最小方差基线；
- 协方差 shrinkage；
- infeasible diagnostics；
- 风险暴露和约束残差。

退出条件：优化结果可解释、可重放，并能对不可行输入 fail closed。

## Phase 4：事件驱动切片

实现：

- SimulationClock 和 EventBus；
- MarketEvent → Insight → Target；
- OrderIntent、基础成交模型；
- Cash/Position/Ledger；
- 费用和 T+1/手数约束插件示例。

退出条件：简单策略从行情到 PnL 全链路可重放，账本完全勾稽。

## Phase 5：双路径一致性

- 同一简单策略分别走向量化和事件路径。
- 固定信号时间、成交时间和费用语义。
- 建立差分测试和误差预算。
- 明确哪些路径依赖差异是设计允许的。

退出条件：差异均有稳定 reason code，没有无法解释的收益漂移。

## Phase 6：选择性迁移

按领域逐项审计旧能力：

- `analysis_v2`：优先审计 PIT、因子预处理和评估算法；
- FPE：优先审计优化内核、约束诊断和 replay；
- Admission：仅审计通用 schema/invariant，不迁移业务审批逻辑；
- JK2BT：只作为外部兼容适配器和差分 oracle；
- QSearch：迁移研究方法，不迁移 production/governor 业务命名。

每迁入一个实现，必须删除或冻结一个重复来源；新系统不得永久维护双份权威实现。

## 明确延期

以下内容不属于当前 `quant-core` 建设阶段：

- `investment-platform` 领域设计；
- 正式策略 Registry；
- Admission 和审批流程；
- production alias；
- 真实券商连接；
- Web UI、日报和业务调度；
- 现有策略批量迁移。

