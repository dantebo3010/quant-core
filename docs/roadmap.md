# 实施路线图

路线图按组件价值推进，不建设平台基础设施。

**状态（B15 收口后）**：Phase 1（`timeseries`/`indicators`/`factors`/`evaluation`）与
Phase 2 的确定型部分（`risk`/`portfolio` 的协方差、风险贡献、等权/逆波动权重）已完成，
对应 B0–B14 共 15 个批次，见 [CHANGELOG.md](../CHANGELOG.md)。Phase 2 的求解器部分
（min-variance/mean-variance/risk-parity 权重函数本身）、Phase 3、Phase 4 与 `signals`
均未开始。**逐函数状态不再以本文件或 [迁移清单](migration/inventory.md) 的旧批次表为准
——inventory.md 停留在 B6，晚于它完成的 B7–B14 从未回填——权威来源是机器可读的
[`migration/catalog.yaml`](migration/catalog.yaml)（每个公开函数一条：来源文件、批次、
oracle、消费者、状态），由 `scripts/check_catalog.py` 在 CI 中强制与实际代码同步，不会
再产生这种漂移。当前没有任何业务仓库依赖 quant-core（见 catalog.yaml 里全部为空的
`consumers` 字段）；下一步（B16）是把已完成的能力大规模回接到至少一个真实消费者，而不是
继续扩张 API，见 [迁移技术方案](migration/plan.md) 与 CHANGELOG 的 B15 记录。

## Phase 0：真实消费者与契约证据

- 为候选函数记录至少两个真实调用场景；
- 对比两个调用方的输入、输出、时间、单位、缺失值和精度要求；
- 只有语义真实一致、能够脱离业务配置独立测试的计算才进入核心；
- 没有第二个真实消费者时，实现在业务仓库保留，不为未来复用预建公共 API。

退出条件：候选能力有两份可追溯的消费者证据、最小公共契约和独立预期结果。详细规则见
[ADR-0004](decisions/0004-consumer-driven-admission.md)。后续 Phase 表示能力的实现顺序，不授权绕过本阶段。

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
（149 条，每条记录来源文件、批次号、oracle、消费者、状态）。[迁移清单](migration/inventory.md)
只覆盖到 B6，作为最初的扫描记录保留，不再更新——B7 之后的批次只记录在
[CHANGELOG.md](../CHANGELOG.md) 和 catalog.yaml 里。提取手法与批次划分原则见
[迁移技术方案](migration/plan.md)；15 个批次的实际完成顺序是
B0 → B5 → B1 → B2 → B3 → B3续+B4 → B7 → B8 → B12 → B13 → B11 → B6 → B14 → B9 → B10
（见 CHANGELOG.md 各批次条目的先后）。

## Phase 5：选择性提取旧能力

在 Phase 0 条件成立后，按函数级别评估：

- `analysis_v2`：按 `timeseries`、`indicators`、`factors`、`signals`、`evaluation` 重新归类后，提取 PIT、指标、因子评价和组合算法；
- `factor-portfolio-engine`（FPE）：优化目标、约束和诊断函数；
- JK2BT：仅提取通用费用、撮合或会计公式；
- QSearch：只提取统计方法，不迁移搜索流程和治理逻辑。

明确不迁移：CLI、数据下载、缓存管理、Run 目录、Registry、Workflow、策略包和生产配置。
