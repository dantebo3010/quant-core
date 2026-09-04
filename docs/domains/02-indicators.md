# Indicators：`quant_core.indicators`

## 定义

技术指标是对一个或多个市场时间序列的确定性变换，主要描述趋势、波动、量价或市场状态。指标本身不是因子，也不直接表达买卖意图。

这与 `analysis_v2.indicators`、vectorbt `indicators` 和 NautilusTrader `indicators` 的命名一致。

## 能力

### 滚动原语

```python
rolling_mean(values, window, min_periods=None)
rolling_std(values, window, ddof=1)
rolling_rank(values, window)
rolling_corr(left, right, window)
ema(values, span)
```

### 技术指标

```python
ma(close, window)
macd(close, fast=12, slow=26, signal=9)
rsi(close, window=14)
atr(high, low, close, window=14)
bollinger(close, window=20, width=2.0)
obv(close, volume)
```

## 与因子的边界

```text
RSI(14)                              Indicator
每日截面上对 RSI 做行业中性化和排名   Factor
RSI 上穿 30 形成入场布尔序列          Signal
```

同一个数学结果可以成为因子的输入，但不能因此把所有指标都叫 factor。

## 不包含

- 基本面因子和截面中性化；
- 因子注册、评估和筛选；
- entry/exit 信号；
- TA-Lib 数据下载或状态管理。

## 无状态要求

批量函数不持有历史。增量版本显式接收和返回状态：

```python
value, next_state = update_ema(observation, previous_state, alpha)
```

## 测试重点

- 与公开公式和 TA-Lib 差分；
- warmup、NaN、常数和短序列；
- batch 与显式增量计算一致；
- 输入不被修改。
