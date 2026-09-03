# Testkit：`quant-testkit`

- 状态：Draft
- 依赖：可以依赖所有 `quant-*` 包
- 限制：仅测试、示例和验证环境使用

## 1. 使命

`quant-testkit` 提供跨领域可复用的 fixtures、生成器、contract suites、golden datasets、差分 oracle 和故障注入能力，让金融正确性成为可重复的工程资产。

生产包禁止依赖 `quant-testkit`。

## 2. 能力范围

### 2.1 Canonical Fixtures

小而完整的确定性市场：

- 两只股票、十个交易日；
- 含周末、节假日和停牌；
- 含分红、拆股和成分变更；
- 含财报修订及 known_at；
- 含涨跌停、T+1 和 partial fill；
- 所有结果可以手算。

另提供中型性能 fixture，但不把真实受限数据提交仓库。

### 2.2 Generators

- 合法/非法 Bar、Quote、Fill；
- 带修订的 fundamentals；
- 随机但可重现的价格路径；
- PSD/非 PSD covariance；
- 可行/不可行 constraints；
- order lifecycle sequences；
- corporate action sequences。

### 2.3 Contract Suites

外部实现只需绑定 factory 即可运行统一测试：

```text
DatasetReaderContract
FeatureBackendContract
OptimizerContract
ExecutionClientContract
ArtifactStoreContract
ClockContract
```

### 2.4 Differential Oracles

- 向量化 vs 事件驱动；
- Python vs native backend；
- 新实现 vs 独立成熟库；
- 迁移前旧实现 vs 新契约；
- backtest replay vs event journal replay。

旧实现只作为 oracle 输入，不成为生产依赖。

### 2.5 Fault Injection

- 缺失/重复/乱序数据；
- 时钟跳变；
- adapter timeout；
- duplicate event；
- partial write；
- solver non-convergence；
- broker reject/cancel race；
- checkpoint corruption。

## 3. 金融性质测试库

示例性质：

- 收益价格缩放不变性；
- 资产顺序置换不变性；
- 现金与持仓价值守恒；
- split 前后经济价值一致；
- 约束收紧不会扩大可行域；
- 无费用条件下 gross = net；
- 零成交条件下持仓不变化；
- PIT 查询不会选择未来 revision；
- 同一 event journal replay 得到相同 snapshot。

## 4. Golden 规则

- golden 数据必须有人工说明和生成脚本。
- 不允许直接把当前实现输出保存为 golden 后自证正确。
- golden 更新需要说明数学、契约或 bug 修复原因。
- 旧 golden 永久保留其适用 schema/version。
- tolerance 和比较方式随 golden 固定。

## 5. 时间泄漏工具

- 自动追踪输出 `known_at`；
- 注入 future sentinel；
- 检查 label window 与 train/test overlap；
- 检查同 bar 决策与成交；
- 检查 universe 和 fundamental revision；
- 检查缓存是否跨 as-of 污染。

## 6. 明确不做

- 不包含正式策略和生产配置。
- 不复制大规模真实市场数据。
- 不以高覆盖率替代金融不变量。
- 不允许生产代码为通过 fixture 加特殊分支。
- 不让 snapshot testing 取代语义断言。

## 7. 核心不变量

- production package 不得依赖 `quant-testkit`。
- 相同 seed 和生成器版本产生相同 fixture。
- contract suite 不读取调用者的业务配置。
- golden 结果拥有独立依据，不能由被测实现自我生成。
- fault injection 不得静默改变非目标输入。
- test oracle、tolerance 和适用 schema 均随测试版本固定。
- 受限真实数据不得进入 wheel 或公开 fixture。

## 8. 测试策略与分层

```text
L0  type/schema/unit
L1  pure algorithm
L2  cross-domain contract
L3  vectorized/event integration
L4  replay/fault recovery
L5  performance and long-run stability
```

每个 Stable 包至少通过 L0-L2；simulation/runtime/accounting 必须通过 L3-L4。

## 9. 外部 adapter 验收

数据商和券商 adapter 不进入核心，但必须能够复用：

- schema contract；
- pagination/idempotency；
- timezone/calendar；
- duplicate/revision；
- disconnect/reconnect；
- reject/partial fill；
- content hash/replay。

adapter 通过 contract suite 只说明技术兼容，不说明业务授权或 production 批准。

## 10. 外部对照

- Hypothesis：性质测试和受约束生成器。
- pytest：fixture、参数化和 contract suite 的基础运行框架。
- MLflow/artifact replay：运行结果和测试证据的持久化参照。
- Qlib、LEAN、NautilusTrader：独立行为实现可作为差分 oracle，但不替代本项目契约。

## 11. MVP

- canonical two-asset market；
- Bar/fundamental/order generators；
- DatasetReader、Optimizer、ArtifactStore contracts；
- PIT、portfolio、ledger properties；
- future sentinel；
- fault injection 基础设施；
- vectorized/event comparison helper。
