# Temporal Data：`quant-data`

- 状态：Draft
- 依赖：`quant-types`

## 1. 使命

`quant-data` 提供面向量化研究的 point-in-time 数据语义、交易日历、标准化、复权、查询、数据质量和列式数据接口。

它解决“数据在当时是否可知、字段是什么意思、如何一致地读取”，不负责选择正式数据供应商或执行数据采购政策。

## 2. 核心模型

### 2.1 DatasetManifest

每个可消费数据集必须有 manifest：

```text
dataset_id
schema_name / schema_version
asset_class / region
frequency / calendar_id / timezone
primary_key / sort_key / partitions
event_time_field / known_at_field / received_at_field
adjustment_policy
currency_and_units
coverage
source_refs
license_ref
content_hash
quality_summary
```

`DatasetManifest` 描述技术事实，不判断该数据是否被业务批准使用。

### 2.2 双时间或多时间观察

基础 Observation 至少区分：

```text
event_time       经济事件所属时间
known_at         最早可合法使用时间
received_at      当前系统实际接收时间（可选）
revision_id      同一事实的修订版本
```

财务数据、指数成分、行业分类和公司行动必须支持修订与 as-of 查询。不能用报告期、公告日期和抓取日期中的任意一个替代全部时间语义。

### 2.3 数据集类型

首批标准类型：

- instrument master；
- trading calendar；
- OHLCV bars；
- quotes/trades；
- corporate actions；
- universe membership；
- fundamentals with revision；
- benchmark series；
- FX and rates。

## 3. 主要能力

### 3.1 Calendar

- session 查询；
- 开收盘与交易时段；
- half-day、夜盘和跨午夜 session；
- session offset；
- 多市场 calendar 对齐；
- calendar version 固定。

### 3.2 Point-in-time 查询

```python
result = pit_join(
    observations=fundamentals,
    decisions=decision_times,
    by="instrument_id",
    known_at="known_at",
    revision_policy="latest_known",
)
```

PIT 查询必须返回匹配证据，例如被选择记录的 `known_at` 和 revision，而不只是最终数值。

### 3.3 标准化与复权

- 数据商字段映射后的 canonical schema 校验；
- 单位转换和货币转换接口；
- 前复权、后复权和原始价明确分离；
- 公司行动生成的 adjustment factor 可验证；
- 原始数据不可被标准化流程覆盖。

### 3.4 数据质量

技术质量检查：

- schema、主键、排序、重复；
- OHLC 一致性；
- 时间与 session 合法性；
- 缺口、覆盖率和新鲜度；
- 极端值和单位突变；
- revision 冲突；
- cross-source reconciliation 的差异报告。

质量引擎只报告技术事实和严重度，不决定业务是否继续运行。

## 4. Ports

```python
class DatasetReader(Protocol):
    def scan(self, query: DataQuery) -> ArrowTable: ...

class DatasetWriter(Protocol):
    def write_immutable(self, batch, manifest) -> DatasetRef: ...

class CalendarProvider(Protocol): ...
class InstrumentResolver(Protocol): ...
```

AKShare、Tushare、JoinQuant、数据库和对象存储实现位于外部 adapter 包。

## 5. 明确不做

- 不持有 API token 和账号。
- 不自动选择数据商。
- 不在 import 时联网。
- 不定义业务数据白名单或采购授权。
- 不计算具体因子。
- 不把缓存目录视为正式 DataRelease。
- 不以“最新抓到的数据”覆盖历史 revision。

## 6. 数据格式

- 内存列式边界优先 Arrow。
- 持久化批数据优先 Parquet + manifest。
- 流式数据使用标准 MarketEvent envelope。
- DataFrame 只作为便利 adapter，不作为唯一公共契约。
- 字符串股票代码必须在边界处解析为 `InstrumentId`。

## 7. 核心不变量

- PIT 查询结果满足 `known_at <= decision_at`。
- 同一数据发布的内容 hash 不受文件绝对路径影响。
- 原始价格、复权价格和总回报序列不可混列。
- universe membership 使用当期成分，不能用当前成分回填历史。
- 多市场对齐必须显式选择 inner/outer/session policy。
- 缺数据不能默认 forward-fill；每个字段族声明填充政策。

## 8. 错误与诊断

```text
SchemaMismatch
DuplicateKey
UnknownTemporalSemantics
FutureKnowledgeViolation
CalendarMismatch
AdjustmentMismatch
UnitMismatch
RevisionConflict
CoverageGap
```

每个错误应包含 dataset、partition、key、字段、预期和实际值，便于定位而不是只给出“数据为空”。

## 9. 测试策略

- 构造财报多次修订的 PIT golden cases。
- 指数成分进入/退出的幸存者偏差测试。
- 除权、分红、拆并股的价格/总回报恒等式测试。
- 跨时区、夜盘和节假日 calendar 测试。
- Arrow/Parquet round-trip 和 schema evolution 测试。
- 不同分区顺序下 content hash 稳定性测试。
- 故意注入单位变化和重复键的数据质量测试。

## 10. 外部对照

- Qlib Data Layer：高性能列式研究读取和表达式数据访问。
- NautilusTrader DataEngine：标准市场事件及 adapter 边界。
- Arrow/Parquet：跨语言 schema 和批数据交换。

本领域在这些基础上强化 `known_at`、revision 和 DatasetManifest，使数据能够支持审计级 PIT 研究。

## 11. MVP

- A 股日线 canonical schema；
- 交易日历；
- DatasetManifest；
- immutable Parquet reader/writer；
- PIT join；
- 基础复权与公司行动；
- 主键、覆盖率、时间和 OHLC 质量检查。

