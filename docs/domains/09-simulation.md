# Simulation：`quant-simulation`

- 状态：Draft
- 依赖：`quant-types`、`quant-data`、`quant-portfolio`、`quant-execution`、`quant-accounting`、`quant-runtime`、`quant-artifacts`

## 1. 使命

`quant-simulation` 把数据、Alpha、组合、风险、执行和会计能力装配为可重复的仿真环境。它提供向量化研究仿真和事件驱动交易仿真，但不拥有具体策略和业务通过标准。

## 2. 为什么独立

回测不是一个单独算法，而是多个技术领域的组合。如果将数据、策略、组合、费用、成交和报告全部塞进 `backtesting` 包，会形成新的单体系统。

因此本包只负责：

- 组件装配；
- 时间推进；
- 场景和输入固定；
- 运行生命周期；
- 结果收集；
- replay 和差分验证。

每项具体计算仍由对应领域包完成。

## 3. 两类仿真

### 3.1 Vectorized Research Simulation

适用：

- 大规模因子横截面研究；
- 快速参数实验；
- 日频/低频无复杂路径依赖策略；
- 组合构建初筛。

输入输出：

```text
Feature/Signal Frames
→ rebalance schedule
→ target weights
→ simplified execution/cost transform
→ holdings/returns frames
```

向量化路径必须显式说明执行时点和费用，不能把同日收盘信号按同日收盘成交作为默认。

### 3.2 Event-driven Trading Simulation

适用：

- 路径依赖；
- 盘中和多频率；
- partial fill；
- T+1、停牌、涨跌停；
- 多账户/多策略共享执行；
- 与 paper/live 行为对齐。

通过 RuntimeNode 驱动完整对象链。

## 4. 核心对象

```text
SimulationSpec
SimulationEnvironment
Scenario
ComponentBinding
DataReplaySpec
ExecutionAssumptionSet
SimulationResult
PathComparison
```

`SimulationSpec` 只包含技术配置，不包含“是否批准上线”等业务状态。

## 5. 标准组件接口

```python
environment = SimulationEnvironment(
    clock=SimulationClock(...),
    data_source=HistoricalEventSource(...),
    alpha_model=alpha_component,
    portfolio_model=portfolio_component,
    risk_model=risk_component,
    execution_model=fill_model,
    accounting=ledger,
)

result = environment.run(spec)
```

外部业务策略通过 Protocol 注入；仿真包不 import `strategy_packs`。

## 6. 场景能力

- historical replay；
- deterministic synthetic market；
- missing/stale data；
- suspension/limit state；
- liquidity shock；
- spread/fee changes；
- delayed data/order acknowledgement；
- corporate action；
- component failure/recovery。

场景修改形成新的输入 artifact，不覆盖基线数据。

## 7. 双路径一致性

对于同时支持两条路径的策略，比较：

- signal timestamp；
- target weights；
- rebalance date；
- turnover；
- gross return；
- cost；
- net return；
- position path。

差异必须归类：

```text
EXPECTED_EXECUTION_DETAIL
EXPECTED_ROUNDING
EXPECTED_PATH_DEPENDENCE
DATA_ALIGNMENT_ERROR
TIMING_ERROR
ACCOUNTING_ERROR
UNKNOWN_DIFFERENCE
```

存在 `UNKNOWN_DIFFERENCE` 时不得把两条路径声明为等价。

## 8. 明确不做

- 不搜索最佳参数。
- 不批准策略。
- 不把 historical replay 称为 forward paper。
- 不在仿真内部下载最新数据。
- 不使用真实 broker 状态补全历史仿真。
- 不以默认零成本掩盖缺失费用模型。
- 不生成无法追踪输入的漂亮报告替代结构化结果。

## 9. 核心不变量

- 每次运行引用不可变数据、组件和假设版本。
- 输入事件只按明确排序规则推进。
- 策略不能读取 SimulationClock 未来时间。
- event-driven 账本由实际 FillEvent 驱动。
- vectorized 权重生效时点晚于合法 signal known_at。
- 运行失败不产生 `SUCCEEDED` 结果或部分伪成功 NAV。
- replay 前验证全部输入哈希。

## 10. 性能设计

- 向量化研究任务支持分区和进程级并行。
- 事件路径以正确性和确定性优先，热点可逐步下沉 native backend。
- 性能 benchmark 分数据读取、feature、portfolio、event dispatch、matching、accounting。
- 不使用改变事件语义的“快速模式”。如有简化模型，必须是显式新模型版本。

## 11. 测试策略

- buy-and-hold 与手算 NAV。
- 定期再平衡与目标漂移。
- 同日信号/次日成交的时间边界。
- partial fill 和未成交订单。
- 公司行动及账本影响。
- 固定输入 replay hash。
- vectorized/event differential tests。
- 故意引入未来数据后必须失败。
- crash/checkpoint/resume 与完整运行等价。

## 12. 外部对照

- Qlib：高吞吐研究工作流和组合回测。
- LEAN：模块化 Algorithm Framework 的历史回测。
- NautilusTrader：backtest、sandbox、live 共享核心组件和事件语义。

## 13. MVP

- 日频 vectorized runner；
- 基础 event-driven runner；
- HistoricalEventSource；
- next-open execution；
- 单币种股票 ledger；
- SimulationSpec/Result；
- buy-and-hold、定期再平衡和双路径差分示例。

