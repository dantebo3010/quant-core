# 跨领域契约

- 状态：Draft

## 1. 契约原则

跨包边界优先传递不可变领域对象、Arrow Table 或带版本 manifest 的 Parquet，不传递语义不明确的任意字典。公共契约必须说明单位、币种、时区、空值、排序、唯一键和版本兼容策略。

## 2. 通用 Envelope

所有可持久化对象至少包含：

```text
object_id           内容或业务对象标识
schema_name         契约名称
schema_version      契约版本
produced_at         产物生成时间
producer            生产组件和版本
code_revision       代码 revision 或构建标识
input_refs          上游对象 ID 与内容哈希
content_hash        规范化内容哈希
metadata            受 schema 约束的扩展信息
```

`content_hash` 不包含文件路径、随机临时目录和机器相关元数据。

## 3. 时间模型

时间字段不得用单个 `date` 混用：

| 字段 | 含义 |
|---|---|
| `event_time` | 市场或业务事件实际发生时间 |
| `known_at` | 信息最早可被策略合法使用的时间 |
| `received_at` | 系统接收到事件的时间 |
| `decision_at` | 策略形成决策的时间 |
| `submitted_at` | 订单提交时间 |
| `effective_at` | 公司行动或规则开始生效的时间 |
| `produced_at` | 计算产物生成时间 |

硬约束：

```text
known_at <= decision_at <= submitted_at
```

如果数据源不能证明 `known_at`，必须显式标记为未知；核心不得用 `event_time` 推断 `known_at`。

## 4. 数值模型

- 价格、数量、金额和比率使用强语义类型或附带明确 metadata。
- 货币金额必须带 currency。
- 收益率统一使用小数，不使用百分数字符串。
- 时间戳持久化为 UTC；交易日语义附带 calendar ID 和本地时区。
- 原始市场价格和复权研究价格是不同字段或不同数据集。
- 浮点比较必须定义 tolerance；现金与成交会计优先使用定点/Decimal 语义。

## 5. 核心对象

### 5.1 数据与研究

```text
DatasetManifest
FeatureDefinition
FeatureFrame
Forecast
SignalFrame
EvaluationResult
```

### 5.2 组合与执行

```text
PortfolioTarget
RiskAdjustedTarget
OrderIntent
OrderEvent
FillEvent
PositionSnapshot
AccountSnapshot
```

### 5.3 运行与产物

```text
RunSpec
RunManifest
ComponentSpec
MetricRecord
ArtifactRef
ReplayReceipt
```

具体策略身份、准入状态、审批人和 production alias 不属于核心契约，由外部业务系统定义。

## 6. 表格契约

每个 Arrow/Parquet 数据集必须声明：

- 主键与排序键；
- 分区策略；
- schema 和字段单位；
- calendar、timezone 和 frequency；
- adjustment policy；
- `known_at` 来源；
- duplicate policy；
- missing-value policy；
- 数据覆盖范围；
- 数据源和许可引用；
- 内容指纹。

## 7. 错误模型

错误按稳定类别暴露：

```text
ContractError
TemporalIntegrityError
DataQualityError
NumericalError
InfeasibleOptimizationError
ExecutionConstraintError
AccountingInvariantError
ReplayMismatchError
UnsupportedCapabilityError
```

禁止把以下情况转换成空结果：

- 数据缺失；
- 优化不可行；
- schema 不兼容；
- 时间顺序错误；
- 组件版本不兼容；
- 数值未收敛。

## 8. 版本兼容

- 补充可选字段可以是 minor 版本。
- 删除、改名、改变单位或时间含义必须是 major 版本。
- Reader 可以支持有限旧版本，但 Writer 只写当前版本。
- 自动迁移必须产生新的对象 ID 和迁移记录，不覆盖原产物。

