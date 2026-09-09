# Indicators：`quant_core.indicators`

> 状态：64 个公开函数已实现（B5/B7/F3，[migration/catalog.yaml](../migration/catalog.yaml)
> 逐函数记录来源、oracle 和 golden 锚点）。同名指标会因平滑、seed、lookback、warmup 和 NaN
> 处理得到不同结果，已知的口径差异见
> [领域实现调研](../research/domain-implementation-survey.md#2-indicators同名不一定同公式)。
>
> 自 [factor-core-plan.md](../migration/factor-core-plan.md) 批次 F1 起，本模块全部函数
> 接受 `pd.Series` **或**宽 (date x symbol) 面板（`_typing.Panel`），逐列独立计算——
> `f(panel)[col] == f(panel[col])`，由
> `tests/property/indicators/test_axis_polymorphism.py` 对全部函数强制执行。这不是"未来
> 因子层的候选形态"，是已经落地的契约；因子构造原语见
> [Factors](03-factors.md#因子构造原语)。

## 定义

技术指标是对一个或多个市场时间序列的确定性变换，主要描述趋势、波动、量价或市场状态。指标本身不是因子，也不直接表达买卖意图。

这与 `analysis_v2.indicators`、vectorbt `indicators` 和 NautilusTrader `indicators` 的命名一致。

## 候选能力（已全部实现）

函数名和周期不足以构成指标契约。每项实现必须先选择明确的公式变体，并用手算样例或指定
兼容实现验证。以下候选签名已实现，圆括号内是实际名称/位置（与候选签名不同的地方）：

### 滚动原语

```python
ma(series, *, window)                       # rolling_mean
ts_std(series, *, window, ddof=1)            # rolling_std
ts_rank(series, *, window)                   # rolling_rank
ts_corr(x, y, *, window)                     # rolling_corr（ts_ops.py）
ema(series, *, span)
```

### 技术指标

```python
ma(close, *, window)
macd(close, *, fast=12, slow=26, signal=9)
rsi(close, *, window=14)
atr(high, low, close, *, window=14)
boll(close, *, window=20, num_std=2.0)       # bollinger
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
