# ADR-0003：I/O、运行时和业务逻辑外置

- 状态：Accepted
- 日期：2026-09-04

## 决策

以下能力不进入 `quant-core`：

- 文件、数据库、网络和对象存储；
- 数据下载与 provider；
- Broker adapter；
- EventBus、Scheduler、RuntimeNode、Checkpoint；
- Experiment、Run、Artifact 和 Lineage 管理；
- Strategy、Admission、Approval 和 Lifecycle；
- production 配置、账户政策和运营任务；
- CLI、API、UI 和报表。

## 边界例子

核心可以提供：

```python
aligned = asof_join(left, right, on="known_at")
```

核心不提供：

```python
download_and_publish_tushare_dataset(...)
```

核心可以提供：

```python
new_account = apply_fill(account, fill)
```

核心不提供：

```python
run_live_account_until_market_close(...)
```

## 后果

外部项目可以自由选择数据、运行和持久化技术。`quant-core` 保持可复用、易测试和低依赖。

