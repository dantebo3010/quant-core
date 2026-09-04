# Features：`quant_core.features`

## 目标

提供指标、滚动算子、截面处理和表达式求值函数。模块只计算数值，不维护因子注册表或研究流程。

## 函数组

### 基础时序

```python
returns(values, periods=1, method="simple")
rolling_mean(values, window, min_periods=None)
rolling_std(values, window, ddof=1)
rolling_rank(values, window)
rolling_corr(left, right, window)
ema(values, span)
```

### 常用指标

```python
rsi(close, window=14)
macd(close, fast=12, slow=26, signal=9)
atr(high, low, close, window=14)
bollinger(close, window=20, width=2.0)
```

指标实现优先对齐公开定义，并用成熟库做差分测试。

### 截面处理

```python
cross_sectional_rank(values, axis="columns")
winsorize(values, limits=(0.01, 0.99))
standardize(values, method="zscore")
neutralize(values, exposures, weights=None)
```

### 表达式

表达式能力只作为纯计算便利层：

```python
expression = compile_expression("zscore(returns(close, 20))")
result = expression({"close": close})
```

`compile_expression` 返回只持有编译树的 callable，不访问数据源或 Registry。

## 无状态要求

- callable 指标类只能保存固定参数；
- 不保存上次计算数据；
- 增量计算状态由调用者显式传入；
- 不维护跨调用缓存；
- 不自动注册为“正式因子”。

增量形式示例：

```python
new_value, new_state = update_ema(value, old_state, alpha=alpha)
```

## 不属于本模块

- 因子发现和搜索；
- Feature Store；
- 因子版本、champion 和生命周期；
- 信号选股和策略；
- 回测与绩效判断；
- 数据读取和批处理任务调度。

## NaN 和窗口

- 每个函数说明 warmup 长度；
- `min_periods` 尽量沿用 pandas 习惯；
- 常数截面的标准化结果明确处理；
- 不提供项目级统一缺失值 policy；
- 输入 Inf 默认报错或按函数文档处理。

## 测试重点

- 手算短序列；
- 全常数、全 NaN、短于窗口；
- pandas/TA-Lib/独立公式差分；
- batch 与显式增量状态一致；
- 截面计算不跨时间；
- 表达式拒绝任意 Python 执行；
- 不修改输入。

## 初期范围

先做 10～20 个稳定高复用函数，不以“因子数量”作为目标。新增函数应有两个以上明确使用场景，或解决现有成熟库没有覆盖的金融语义。

