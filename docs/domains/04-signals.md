# Signals：`quant_core.signals`

> 状态：领域候选清单，不是已承诺 API。dense 状态数组、独立 entry/exit 数组和稀疏事件流
> 是不同契约；详见[领域实现调研](../research/domain-implementation-survey.md#4-signals)。

## 定义

信号是从指标、因子或预测中得到的方向、入场、退出、持有或目标强度表达。它比因子更接近交易意图，但还不是订单。

该命名与 `analysis_v2.signals`、vectorbt `signals` 和 LEAN Alpha/Insight 层的职责接近。

## 候选能力（未准入）

优先研究无状态的比较与交叉原语。持有、去抖、top-k 和信号组合必须先定义冲突、反手、
tie、universe mask、持有期计数和缺失 bar 行为。

```python
cross_above(left, right)
cross_below(left, right)
threshold_signal(values, lower=None, upper=None)
top_k_signal(scores, k, *, long=True)
long_short_quantiles(scores, long_quantile, short_quantile)
hold_signal(entries, exits=None, periods=None)
debounce_signal(signal, min_gap)
combine_signals(signals, weights=None, method="vote")
```

## 对象边界

```text
Factor/Indicator → Signal → Target Weight → Trade/Order
```

- Signal 可以是 bool、方向值 `{-1, 0, 1}` 或连续强度；
- Position sizing 属于 portfolio；
- 目标到交易差额属于 execution；
- 策略负责选择并组合这些函数。

## 不包含

- 命名策略；
- 信号调度和实时扫描；
- Signal Registry；
- 组合权重与风险预算；
- 订单提交和账户状态。

## 无状态要求

需要持有期或去抖时，状态通过完整序列计算，或显式作为参数传入并返回。函数不保存上次信号。

## 测试重点

- cross 的边界和 NaN；
- top-k 并列值；
- entry/exit 冲突；
- 持有期 off-by-one；
- 不使用未来 observation；
- bool、方向和连续强度类型稳定。
