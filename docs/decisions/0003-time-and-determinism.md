# ADR-0003：时间语义与确定性

- 状态：Proposed
- 日期：2026-09-03

## 背景

量化系统中最危险的错误通常不是语法错误，而是混淆事件时间、可知时间、决策时间和成交时间，或者让运行结果依赖当前时间、输入顺序和隐式随机状态。

## 决策

### 时间

核心对象至少能够表达：

```text
event_time
known_at
received_at
decision_at
submitted_at
effective_at
produced_at
```

每个算法只使用其声明允许的时间字段。研究和仿真硬约束为 `known_at <= decision_at <= submitted_at`。

### 时钟

- 核心组件只能通过注入的 Clock 获取当前时间。
- backtest 使用 SimulationClock。
- paper/live 使用 SystemClock，但记录所有外部事件时间。

### 确定性

- 事件进入核心后获得稳定 sequence。
- 随机算法必须接受 seed。
- 运行固定代码、输入、参数、calendar、backend 和容差。
- 成功产物必须可以 exact replay 或按声明容差重算等价。
- live 非确定性通过 event journal 重放，不重新请求外部系统假装重现。

## 结果

- API 会比普通 DataFrame 工具更严格。
- 不完整数据可能被拒绝，而不是自动猜测。
- 性能优化必须通过 deterministic/differential tests。
- 所有缓存键必须包含时间语义和输入版本。

## 禁止事项

- naive datetime；
- import 时读取当前日期；
- 使用文件修改时间推断数据可知时间；
- 在未记录 seed 的情况下使用随机抽样；
- 依赖 DataFrame 当前行顺序；
- 同 bar 使用收盘信号并按该收盘价成交而不显式声明；
- 用当前指数成分回填历史。

