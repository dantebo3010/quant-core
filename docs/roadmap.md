# 实施路线图

路线图按组件价值推进，不建设平台基础设施。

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

Phase 1—2 的具体内容已按函数级别落到[迁移清单](migration/inventory.md)：六个批次、
来源文件、重复份数、差分 oracle 与参数化雷。提取手法、批次与风险见[迁移技术方案](migration/plan.md)，实施顺序以技术方案第 6 节为准
（B0 → B5 → B7 → B1 → B8 → B2 → B3 → B4 → B11 → B6 → B9 → B10）。

## Phase 5：选择性提取旧能力

在 Phase 0 条件成立后，按函数级别评估：

- `analysis_v2`：按 `timeseries`、`indicators`、`factors`、`signals`、`evaluation` 重新归类后，提取 PIT、指标、因子评价和组合算法；
- `factor-portfolio-engine`（FPE）：优化目标、约束和诊断函数；
- JK2BT：仅提取通用费用、撮合或会计公式；
- QSearch：只提取统计方法，不迁移搜索流程和治理逻辑。

明确不迁移：CLI、数据下载、缓存管理、Run 目录、Registry、Workflow、策略包和生产配置。
