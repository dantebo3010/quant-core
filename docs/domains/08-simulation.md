# Simulation：`quant_core.simulation`

## 目标

提供少量把其他纯组件组合起来的参考仿真函数。它不是事件运行时，也不是完整回测框架。

## 向量化仿真

```python
simulate_weights(
    target_weights,
    asset_returns,
    *,
    costs=None,
    rebalance_mask=None,
) -> SimulationResult
```

适合：

- 日频或低频权重回测；
- 因子分组收益；
- 组合算法快速验证；
- 成本敏感性分析。

调用者负责生成 signal、target weights 和交易日期。

## 事件序列 fold

```python
final_state, outputs = fold_events(
    initial_state,
    events,
    transition,
)
```

`fold_events` 只按给定顺序调用纯 transition：

```python
def transition(state, event):
    ...
    return new_state, output
```

它不提供 EventBus、Clock、Scheduler、Checkpoint 或 Worker。

## 调仓参考函数

```python
simulate_rebalances(
    initial_account,
    targets,
    prices,
    *,
    trade_fn,
    fill_fn,
    fee_fn,
) -> SimulationResult
```

该函数用于证明 portfolio、execution 和 accounting 组件可以组合，不试图覆盖所有交易场景。

## 结果

轻量 `SimulationResult` 可以包含：

```text
returns
equity
positions
trades
costs
final_state
```

不包含 Run ID、Artifact、审批状态或报告文件。

## 不属于本模块

- 完整策略框架；
- 数据加载和缓存；
- backtest/paper/live 模式管理；
- 事件总线和组件生命周期；
- 运行目录、manifest 和 replay service；
- 参数搜索、批量任务和并发调度；
- Broker adapter；
- HTML/Markdown 报告。

## 时间语义

函数不猜测信号和成交时点。调用者必须传入已经对齐的 targets、prices 或 events。可提供小型检查函数：

```python
validate_decision_execution_order(decision_times, execution_times)
```

但不建设统一时间状态机。

## 测试重点

- buy-and-hold 手算结果；
- 定期再平衡；
- 零费用时毛净收益一致；
- target shift 防止同日未来成交；
- 不同事件输入顺序产生预期差异；
- transition 不修改旧状态；
- 向量化结果与手工循环差分。

## 退出条件

如果 simulation 开始需要连接、持久状态、任务状态、生命周期或大量 adapter，说明它已经成长为外部应用，应停止向 `quant-core` 增加这类能力。

