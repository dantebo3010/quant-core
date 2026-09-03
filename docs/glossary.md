# 术语表

- 状态：Draft

## 数据与研究

| 术语 | 定义 | 不等于 |
|---|---|---|
| Dataset | 具有 schema、时间和版本语义的数据集合 | 任意缓存目录 |
| DataRelease | 外部业务平台批准或发布的数据版本；核心仅提供其技术 manifest 能力 | DatasetReader |
| Observation | 某标的、时间和修订下的观测事实 | 策略决策 |
| Feature | 从合法输入确定性计算的描述变量 | 对未来收益的保证 |
| Factor | 具有投资解释或横截面用途的 Feature；正式身份由外部系统管理 | Strategy |
| Label | 明确定义起止价格、持有期和执行滞后的评估目标 | 简单的 `shift` 列 |
| Forecast | 对未来量的数值预测及 horizon/uncertainty | 仓位目标 |
| Insight | 面向某标的、方向、horizon 和置信信息的标准化观点 | 订单 |
| SignalFrame | 批量/列式的 Feature、Forecast 或 Insight 输出 | PortfolioTarget |

## 组合与执行

| 术语 | 定义 | 唯一生产职责 |
|---|---|---|
| PortfolioTarget | 优化或构建算法提出的目标数量/权重 | portfolio capability |
| RiskAdjustedTarget | 经显式风险约束调整后的目标 | portfolio/risk capability |
| FeasibleTarget | 在实时执行硬约束下可执行的目标；主要属于外部业务平台 | 非收益寻优的 projection |
| OrderIntent | 希望进行的交易变化 | rebalance/execution planning |
| OrderRequest | 提交给执行通道的具体请求 | execution capability |
| OrderEvent | 订单接受、拒绝、取消、过期等状态事件 | execution client/venue |
| FillEvent | 已实际或模拟成交的事实 | execution client/fill model |
| Position | 由成交与公司行动重建的持仓状态 | accounting capability |
| Ledger | 不可变会计 journal 及其重建规则 | accounting capability |

## 运行与治理

| 术语 | 定义 | 所属 |
|---|---|---|
| Experiment | 一组具有共同研究目的的技术 Runs | artifacts/core |
| Run | 固定输入、代码、参数和环境下的一次执行 | artifacts/core |
| Artifact | Run 产生或消费的不可变技术产物 | artifacts/core |
| Replay | 从固定输入重算或从事件 journal 重建结果 | artifacts/runtime/core |
| StrategyVersion | 具体业务策略身份、公式、参数和数据要求 | 外部业务平台 |
| CandidateBundle | 等待准入的冻结策略证据包 | 外部业务平台 |
| AdmissionDecision | 是否进入 paper/部署阶段的业务结论 | 外部业务平台 |
| PortfolioRelease | 经业务审批的权威账户/策略组合发布 | 外部业务平台 |

## 禁止混用

- Feature 不能直接当作持仓。
- Insight 不能直接当作 OrderRequest。
- PortfolioTarget 不能直接当作实际 Position。
- FillEvent 不能由策略自行声明。
- Run 成功不代表策略业务准入通过。
- 算法能力 Stable 不代表任何业务配置适合生产。

