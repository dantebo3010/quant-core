# Foundation & Types：`quant-types`

- 状态：Draft
- 稳定性目标：最高
- 运行依赖：Python 标准库及极少量序列化依赖

## 1. 使命

`quant-types` 定义所有核心包共同使用的金融值对象、标识、事件 envelope 和最小 Protocol。它的职责是消除“同一个字段在不同模块含义不同”，而不是提供任何计算引擎。

该包应当是依赖图根节点。其他生产包可以依赖它，它不依赖其他 `quant-*` 包。

## 2. 包含能力

### 2.1 标识

```text
InstrumentId      标的唯一标识，不等于展示代码
VenueId           交易场所
AccountId         技术账户引用；不携带真实账户配置
Currency          ISO 4217 或明确扩展
CalendarId        交易日历版本引用
ComponentId       运行组件标识
RunId             技术运行标识
ArtifactId        内容寻址产物标识
```

`InstrumentId` 建议使用结构化形式：

```text
instrument_type + venue + local_symbol + optional_contract_spec
```

展示代码、数据商代码和券商代码由 adapter 映射，不能替代核心标识。

### 2.2 数值类型

```text
Price             带精度和合法性检查的价格
Quantity          带数量精度的持仓/成交量
Money             amount + currency
Rate              小数形式的比率
Weight            有界或可校验的组合权重
BasisPoints       显式基点
Notional          Price × Quantity 的金额语义
```

值对象必须拒绝 NaN、无穷值和不允许的负数。研究数组可以使用浮点，但进入订单、成交和账本边界前必须转换为受约束类型。

### 2.3 时间类型

```text
Timestamp         timezone-aware 时间戳
TradingDate       指定 Calendar 下的交易日
TimeRange         明确开闭区间
Frequency         tick/second/minute/day/irregular
TemporalContext   event/known/received/decision 时间集合
```

禁止公共 API 接受无时区 `datetime`。仅表示交易日时使用 `TradingDate`，不能用 UTC 午夜伪装。

### 2.4 市场与决策对象

基础契约定义对象身份，具体计算由下游包完成：

```text
MarketEvent
Bar / Quote / TradeTick
CorporateAction
Forecast / Insight
PortfolioTarget
RiskAdjustedTarget
OrderIntent
OrderEvent
FillEvent
PositionSnapshot
AccountSnapshot
```

`PortfolioTarget` 与 `OrderIntent` 必须是不同类型，即使简单策略中二者字段相似。

### 2.5 组件协议

仅放置跨领域稳定且不含实现的协议：

```python
class Clock(Protocol): ...
class EventPublisher(Protocol): ...
class MarketDataSource(Protocol): ...
class AlphaModel(Protocol): ...
class PortfolioModel(Protocol): ...
class RiskModel(Protocol): ...
class ExecutionModel(Protocol): ...
```

具体引擎、默认实现和业务策略不属于本包。

## 3. 明确不做

- 不提供数据下载或存储。
- 不计算因子、风险和收益。
- 不实现订单撮合或账户记账。
- 不定义正式策略、审批和生命周期状态。
- 不包含数据商、券商和交易所的私有代码映射表。
- 不定义 `CURRENT_PRODUCTION`、`champion` 等业务 alias。

## 4. 公共 API 草案

```python
instrument = InstrumentId.parse("XSHG:600000:EQUITY")
price = Price.from_decimal("10.23", precision=2)
qty = Quantity.from_int(100)
money = price * qty

event = Bar(
    instrument_id=instrument,
    event_time=Timestamp(...),
    known_at=Timestamp(...),
    open=...,
    high=...,
    low=...,
    close=...,
    volume=...,
)
```

所有值对象应支持：

- 结构化构造；
- 显式验证；
- 规范序列化；
- 稳定 hash 输入；
- 清晰的 `repr`；
- schema version。

## 5. 核心不变量

- `high >= max(open, close, low)` 且 `low <= min(open, close, high)`，异常行情必须显式标记而不是静默修复。
- `known_at` 不早于数据真正可获得时间；缺失时标记 unknown。
- Money 不允许跨币种直接相加。
- Quantity 必须满足标的数量精度，但是否满足交易手数由 execution 领域判断。
- 事件 ID 在规范化字段相同时保持稳定。
- schema 升级不能静默改变单位或时间含义。

## 6. 扩展与序列化

核心类型应提供 Python 对象与 Arrow/JSON schema 之间的明确映射。扩展字段只能进入受约束的 metadata namespace，不能覆盖标准字段。

序列化遵守：

- 字段顺序规范化；
- 时间统一为 UTC 存储；
- decimal 精度不经过二进制浮点往返；
- enum 使用稳定字符串值；
- 未知字段的 Reader 行为由 schema 版本决定。

## 7. 测试策略

- Money 跨币种运算必须失败。
- Price/Quantity 的精度和非法数值性质测试。
- 时区往返和 DST 边界测试。
- JSON/Arrow round-trip 测试。
- hash 在不同机器和路径下保持一致。
- 不同对象类型不能因字段相同产生错误等价。

## 8. 外部对照

- 对齐 LEAN 的 Insight、PortfolioTarget、OrderEvent 分离方式。
- 对齐 NautilusTrader 的强金融类型、事件对象和组件协议思路。
- 不直接复刻任何框架类层级，保持跨运行时互操作能力。

## 9. MVP

首版只实现：

- 标识、货币、价格、数量和时间；
- Bar、Insight、PortfolioTarget、OrderIntent、FillEvent；
- schema/version/hash 基础协议；
- Arrow/JSON round-trip；
- 不变量测试。

