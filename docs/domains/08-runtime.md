# Runtime：`quant-runtime`

- 状态：Draft
- 依赖：`quant-types`

## 1. 使命

`quant-runtime` 提供事件驱动组件的时钟、消息总线、生命周期、调度、状态快照和可观测性基础，使相同业务组件可以运行在 backtest、sandbox/paper 和 live 环境。

它不提供具体策略、数据源、券商或投资政策。

## 2. 架构原则

- event-driven；
- ports and adapters；
- 单一逻辑时钟；
- 显式组件生命周期；
- 确定性优先；
- 状态变化由事件驱动；
- 环境差异由 adapter 和 Clock 实现承担。

## 3. 核心组件

```text
Clock
  SimulationClock
  SystemClock

EventBus
  publish / subscribe
  request / response（有限使用）

Scheduler
Component
ComponentGraph
StateStore
CheckpointManager
TelemetrySink
RuntimeNode
```

### 3.1 Clock

所有当前时间从注入 Clock 获得。禁止核心组件直接调用系统时间。

```python
class Clock(Protocol):
    def now(self) -> Timestamp: ...
    def schedule(self, when, callback_ref) -> ScheduleId: ...
```

### 3.2 EventBus

EventBus 提供进程内确定性消息路由：

- typed topics；
- stable sequence number；
- correlation/causation ID；
- backpressure policy；
- dead-letter/error channel；
- 可选持久化 hook。

分布式消息中间件是外部 adapter，不作为核心语义前提。

### 3.3 Component Lifecycle

```text
CREATED → INITIALIZED → READY → RUNNING
                         ↓         ↓
                       STOPPED ← STOPPING
                         ↓
                       DISPOSED
```

失败状态和恢复行为必须明确。组件不能在未 READY 时消费生产事件。

## 4. 标准组件协议

运行时支持装配类似 LEAN 的模块链：

```text
Data Component
→ Universe Component
→ Alpha Component
→ Portfolio Component
→ Risk Component
→ Execution Component
→ Accounting Component
```

这只是技术组件协议；具体策略及其业务配置位于外部。

## 5. 环境模式

| 模式 | Clock | 数据 | Execution | Replay |
|---|---|---|---|---|
| Backtest | SimulationClock | 历史事件 | FillModel | 输入+算法重算 |
| Sandbox/Paper | SystemClock | 实时/延迟数据 | Paper Client | 记录事件重放 |
| Live | SystemClock | 实时数据 | Broker Adapter | 以外部事件日志重放 |

三种环境共享事件和组件协议，但不能声称实时非确定输入可以通过重新请求完全重现；live replay 依赖已记录事件。

## 6. 并发模型

首版采用单线程逻辑事件序列，允许 I/O adapter 在边缘异步工作，但进入核心时必须赋予稳定 sequence。

原因：

- 降低订单、成交和账本竞态；
- 便于 backtest/live 行为对齐；
- 简化 replay；
- 性能瓶颈可以通过批事件、native backend 和进程级并行解决。

并行研究任务在多个独立 RuntimeNode/进程运行，不在同一账户核心状态上无序并发。

## 7. 明确不做

- 不实现分布式工作流平台。
- 不内置 Redis/Kafka/PostgreSQL。
- 不拥有业务 cron 和审批任务。
- 不在消息总线中传递无 schema 字典。
- 不把日志当作权威事件存储。
- 不允许组件通过全局 singleton 偷渡状态。

## 8. 核心不变量

- 每个已处理事件有稳定 sequence、event time 和 causation。
- 相同输入序列和组件版本产生相同输出序列，除非组件声明非确定性。
- Accounting 在 FillEvent 之后更新，不能先于成交。
- 同一账户状态只有一个逻辑写入序列。
- checkpoint 对应明确事件 offset。
- 恢复后不会重复产生已确认副作用；外部副作用使用幂等键。

## 9. 可观测性

- structured event/command trace；
- component latency；
- queue depth/backpressure；
- dropped/retried event；
- clock lag；
- checkpoint 和 recovery 状态；
- correlation/causation 链。

业务 KPI 和投资绩效不属于 runtime telemetry。

## 10. 测试策略

- 固定事件序列的 deterministic replay。
- 同时间事件 priority 测试。
- component lifecycle 全状态转换。
- crash/checkpoint/recovery。
- duplicate command/event 幂等性。
- slow consumer/backpressure。
- paper/live adapter contract tests。
- 禁止直接调用系统时间的静态检查。

## 11. 外部对照

- NautilusTrader：事件驱动、统一 kernel、backtest/live 环境节点和确定性顺序。
- LEAN Engine：模块链和实时/回测共用算法接口。
- LMAX 风格：单一逻辑事件序列用于关键状态更新。

## 12. MVP

- SimulationClock/SystemClock；
- typed EventBus；
- Component 生命周期；
- stable sequence 和 causation；
- 单进程 RuntimeNode；
- checkpoint/replay hook；
- Data → Alpha → Portfolio → Execution → Accounting 示例链。

