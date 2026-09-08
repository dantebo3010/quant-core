# Time Series：`quant_core.timeseries`

> 状态：领域候选清单，不是已承诺 API（PIT、as-of、bar 重采样和价格调整的真实实现存在
> 多套不兼容口径；详见[领域实现调研](../research/domain-implementation-survey.md#1-time-series)）。
> 但 `pit.py`/`validate.py`（更早批次）与 B19 新增的 `calendar.shift_sessions`
> （对应下方候选签名 `shift_by_sessions`，改为显式 `periods=`/`sessions=` 关键字，越界
> 直接抛错而非静默 clamp）、`universe.dynamic_universe_mask`/`adjust_for_splits`/
> `adjust_for_dividends`/`delisting_return`（PIT 动态成分股 mask、拆分/分红后复权、
> 退市收益的显式无默认假设）已实际实现并有 catalog.yaml 条目——见该批次在 CHANGELOG.md
> Batch 19 的记录，权威以 [`migration/catalog.yaml`](../migration/catalog.yaml) 为准。
> 下方"候选能力"其余签名（`align_index`/`asof_join`/`resample_bars`/`adjust_prices`
> 泛化版/`validate_ohlc`/`to_wide`/`to_long`）仍未准入。

## 定义

对调用者已加载到内存的时间序列和面板数据进行对齐、变换和校验。

使用 `timeseries` 而不是 `data`，因为 Qlib、NautilusTrader 和 `analysis_v2` 中的 `data` 通常包含数据源、加载、缓存或 DataEngine；这些都不属于本项目。

## 候选能力（未准入）

以下签名只用于定位待研究的最小计算。实现前必须补齐排序、时区、session、桶边界、
`known_at`/业务期间/修订优先级，以及公司行动和总回报口径。

```python
align_index(*objects, join="inner")
asof_join(left, right, by=None, left_time=..., right_time=...)
shift_by_sessions(values, periods, sessions)
resample_bars(bars, frequency)
simple_returns(prices, periods=1)
log_returns(prices, periods=1)
adjust_prices(prices, factors, method="forward")
validate_ohlc(frame)
to_wide(frame, ...)
to_long(frame, ...)
```

PIT 能力也是时间序列变换：

```python
pit_select(observations, decision_times, *, known_at, by, revision=None)
```

## 不包含

- 数据下载、DataSource、Reader/Writer；
- Parquet、数据库和缓存；
- 数据目录、版本和发布；
- 供应商字段映射；
- 因子、信号和回测。

## 无状态要求

- 只处理传入对象；
- 不读取当前日期或全局日历；
- calendar/session 作为参数传入；
- 不原地修改输入；
- 不自动 forward-fill 或猜测复权方式。

## 测试重点

- as-of 边界和多次 revision；
- 时区、节假日和非交易日；
- 索引乱序、重复和缺失；
- 复权和总回报恒等式；
- 输入重排后的正确对齐。
