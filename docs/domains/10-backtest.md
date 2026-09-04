# Backtest：`quant_core.backtest`

## 定义

用历史输入按明确的时间顺序组合 `quant-core` 组件，产生可复算的参考回测结果。采用 `backtest` 而不是 `simulation`，因为前者直接表达量化语义，也与 Qlib、NautilusTrader 和常见研究工具一致。

本模块是薄组合层，不是 Runtime 或研究平台。删除它不应影响其他算法模块。

## 能力

### 向量化参考函数

```python
backtest_weights(weights, returns, *, costs=None, lag=1)
rebalance_backtest(prices, target_weights, *, frequency, cost_model=None)
```

### 显式事件折叠

```python
final_state, snapshots = fold_events(
    initial_state,
    events,
    transition,
)
```

### 路径比较

```python
compare_paths(*equity_curves)
reconcile_vectorized_and_event_results(vectorized, event_driven, tolerance)
```

## 输入责任

调用方提供完整、已经加载的数据、日历、信号、目标权重、费用参数和初始状态。回测函数不寻找策略、不下载数据、不读取配置，也不把结果写入 Run 目录。

## 不包含

- Strategy、Runtime、Clock、EventBus 或 Scheduler；
- 数据加载、缓存和 artifact 管理；
- 参数搜索和实验追踪；
- paper/live 运行模式；
- 报表、审批和发布流程。

## 测试重点

- 所有信息至少滞后一周期，防止 look-ahead；
- 交易成本、现金和持仓守恒；
- 向量化与事件折叠在简化条件下等价；
- 改变未来数据不影响过去结果；
- 空仓、停牌、缺失价格和最后一期处理；
- 相同输入产生逐位一致的结果。
