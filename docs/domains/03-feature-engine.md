# Feature Engine：`quant-features`

- 状态：Draft
- 依赖：`quant-types`、`quant-data`

## 1. 使命

`quant-features` 提供可复用的指标、因子、表达式、滚动计算、截面预处理和增量计算能力。它把标准数据转换为带完整语义和血缘的 FeatureFrame。

它不判断某个因子是否值得交易，也不拥有正式因子清单。

## 2. 核心对象

### 2.1 FeatureDefinition

```text
feature_id
semantic_version
input_schema
required_fields
frequency
lookback
availability_lag
parameters
output_dtype / unit
cross_sectional_or_time_series
missing_policy
implementation_ref
```

同一 feature 修改公式、方向、窗口语义或缺失处理时必须产生新版本。

### 2.2 FeatureFrame

标准键：

```text
instrument_id
event_time
known_at
feature_id
value
quality_flags
```

宽表可用于内部性能优化，但跨系统发布必须能还原上述语义。

## 3. 能力范围

### 3.1 时间序列算子

- lag/diff/return；
- rolling sum/mean/std/min/max/rank；
- EMA/EWM；
- correlation/covariance；
- rolling regression；
- drawdown、volatility、momentum；
- 常用技术指标的可验证实现。

窗口必须说明是 observation-based、calendar-based 还是 session-based。

### 3.2 截面算子

- rank/percentile；
- winsorize；
- z-score/robust scale；
- industry/size neutralization；
- group transform；
- missingness-aware aggregation。

截面计算必须声明 universe 和有效样本数。

### 3.3 表达式引擎

表达式采用受限 AST，不直接执行任意 Python：

```text
lex → parse → type check → temporal validation → plan → execute
```

编译阶段验证：

- 函数存在；
- 输入字段和类型；
- lookback 上界；
- 是否引用未来数据；
- 横截面/时序上下文；
- 输出单位。

### 3.4 批量与增量计算

- batch：面向研究全历史计算；
- incremental：基于 watermark 和状态更新；
- batch/incremental 必须在相同输入窗口上等价；
- 缓存键包含 definition、parameters、data release 和 engine version。

## 4. 公共 API 草案

```python
definition = FeatureDefinition(...)

frame = compute_feature(
    definition=definition,
    dataset=data_ref,
    universe=universe_frame,
    context=ComputeContext(as_of=..., calendar=...),
)

plan = compile_expression("ZScore(Return(close, 20))")
frame = plan.execute(dataset)
```

## 5. 明确不做

- 不选择证券或生成订单。
- 不进行完整策略回测。
- 不宣布“生产因子”或维护 champion alias。
- 不负责 OOS 通过阈值。
- 不自动搜索表达式或参数；搜索编排属于外部研究应用。
- 不内置数据商字段名和抓取逻辑。

## 6. 核心不变量

- 输出 `known_at` 不早于所有输入及所需窗口的最大 `known_at`。
- 正窗口只允许引用当前及历史 observation。
- 输入行顺序改变不能改变按键排序后的结果。
- batch 与 incremental 在定义容差内等价。
- 截面处理不跨越 `event_time` 或未声明 universe。
- neutralization 必须报告设计矩阵秩、样本数和残差诊断。
- 缓存命中不能跨 DataRelease 或 feature version。

## 7. 性能设计

- Arrow/NumPy 为核心批计算边界，允许可选 Polars/Numba/Rust backend。
- backend 是实现细节，结果契约和数值容差保持稳定。
- 计算计划可做公共子表达式消除和窗口复用。
- 不以牺牲时间正确性换取吞吐；优化前后必须跑差分测试。

## 8. 测试策略

- 与手算小样本比较。
- 常数序列、短序列、全缺失和重复时间边界。
- 随机面板 property tests。
- batch/incremental differential tests。
- 不同 backend differential tests。
- 表达式拒绝未来引用和任意代码执行的安全测试。
- 横截面 universe 变化测试。
- lookback/warmup 精确性测试。

## 9. 外部对照

- Qlib 的表达式特征和 Data Handler 是主要研究路径参照。
- TA-Lib 可作为部分指标的 differential oracle，但不是契约来源。
- Feast 一类 Feature Store 的 offline/online 一致性思想可用于 batch/incremental 语义，但本项目不建设业务 Feature Registry。

## 10. MVP

- Return、SMA、EMA、rolling std、rank、z-score；
- winsorize、standardize、neutralize；
- 受限表达式 AST；
- FeatureDefinition/FeatureFrame；
- batch 计算；
- 时间泄漏、warmup 和结果重放测试。

