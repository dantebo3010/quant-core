# Data：`quant_core.data`

## 目标

提供对调用者已经加载到内存的数据进行时间、索引和面板变换的纯函数。

## 核心函数组

### 时间和索引

```python
align_index(*objects, join="inner")
align_calendar(frame, sessions, method=None)
asof_join(left, right, by=None, left_time=..., right_time=...)
shift_by_sessions(values, periods, sessions)
```

### Point-in-time

```python
pit_select(observations, decision_times, *, known_at, by, revision=None)
detect_future_knowledge(frame, *, known_at, decision_at)
```

函数只执行调用者指定的时间关系，不维护 DataRelease、数据版本或授权信息。

### 价格和公司行动

```python
adjust_prices(prices, factors, method="forward")
total_return(close, dividends=None, splits=None)
validate_ohlc(frame)
```

### 面板变换

```python
to_wide(frame, *, index, columns, values)
to_long(frame, ...)
deduplicate(frame, *, keys, keep)
panel_coverage(frame, *, time, entity)
```

## 输入输出

- 主要接受 pandas Series/DataFrame；
- 性能热点可以接受 NumPy ndarray；
- 保留调用者的 Index 和列名；
- 不原地修改输入；
- 不读写 Parquet、CSV、数据库或缓存。

## 参数原则

- `known_at`、`decision_at` 由调用者指定列名或数组；
- join 类型和填充方法显式传入；
- 不自动 forward-fill；
- 不根据列名猜测复权方式；
- 不自动识别股票市场或数据商。

## 不属于本模块

- DatasetManifest；
- DataSource/Reader/Writer；
- 数据下载、更新、缓存和发布；
- 数据许可和供应商选择；
- 全局交易日历服务；
- 数据质量工作流和报告系统。

## 测试重点

- as-of 边界等于、小于和大于场景；
- 多次 revision；
- 指数成分进入和退出；
- 时区和非交易日；
- duplicate index；
- 调整前后总回报恒等式；
- 输入顺序变化后结果正确对齐；
- 函数不修改输入。

## 可参考实现

- pandas merge_asof、Index alignment；
- Qlib 的数据表达式和 PIT 数据处理；
- 不重复实现 pandas 已经可靠提供的普通表操作。

