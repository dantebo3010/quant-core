# 外部体系对照

- 状态：Draft
- 目的：保持概念可比较，不复制单一框架的全部边界。

## 1. Qlib

官方资料：

- [Qlib Data Layer](https://qlib.readthedocs.io/en/latest/component/data.html)
- [Qlib Workflow](https://qlib.readthedocs.io/en/latest/component/workflow.html)
- [Qlib Portfolio Strategy and Backtest](https://qlib.readthedocs.io/en/latest/component/strategy.html)
- [Qlib GitHub](https://github.com/microsoft/qlib)

采用：

- 面向量化研究的数据层；
- Feature/Model/Signal/Strategy/Backtest 的松耦合链路；
- Recorder/Experiment 对参数、指标和产物的记录；
- 高吞吐向量化研究路径。

不采用：

- 让单一研究框架同时拥有业务准入和真实账户治理；
- 把 Qlib 数据格式作为唯一外部契约；
- 把具体 model/strategy registry 放入技术内核。

## 2. QuantConnect LEAN

官方资料：

- [LEAN Algorithm Framework](https://www.quantconnect.com/docs/v2/writing-algorithms/algorithm-framework/overview)
- [LEAN GitHub](https://github.com/QuantConnect/Lean)

采用：

```text
Universe Selection
→ Alpha Model / Insight
→ Portfolio Construction / PortfolioTarget
→ Risk Management
→ Execution
```

- 模块职责分离；
- Insight、PortfolioTarget、Order 等标准对象不混用；
- 组件可替换；
- 策略算法与执行模型分开。

扩展：

- 在前端增加 Dataset/Feature/Evaluation 技术能力；
- 在后端增加不可变 ledger、artifact 和 replay；
- 将业务审批和生命周期留给外部平台。

## 3. NautilusTrader

官方资料：

- [Architecture](https://nautilustrader.io/docs/latest/concepts/architecture/)
- [Message Bus](https://nautilustrader.io/docs/latest/concepts/message_bus/)
- [NautilusTrader GitHub](https://github.com/nautechsystems/nautilus_trader)

采用：

- event-driven architecture；
- ports and adapters；
- DataEngine/RiskEngine/ExecutionEngine/Portfolio 分离；
- backtest、sandbox 和 live 共用核心类型和组件；
- 单一逻辑事件序列和确定性优先；
- 数据源和 venue/broker 位于 adapter 边缘。

不采用：

- 首期直接重建完整低延迟交易平台；
- 为追求技术栈一致而立即使用 Rust 重写所有算法；
- 把实时 runtime 的复杂度强加给纯向量化研究函数。

## 4. MLflow

官方资料：

- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)

采用：

- Experiment、Run、Parameters、Metrics、Artifacts；
- code version 和 input lineage；
- 版本化、可查询、可重现的运行记录。

边界：

- `quant-artifacts` 提供后端无关的最小契约；
- MLflow 可以成为外部 ArtifactStore/Tracking adapter；
- StrategyVersion、Admission 和 PortfolioRelease 的业务 Registry 不放入核心。

## 5. Arrow 与 Parquet

官方资料：

- [Apache Arrow](https://arrow.apache.org/docs/)
- [Apache Parquet](https://parquet.apache.org/docs/)

采用：

- Arrow 作为批量列式内存交换的优先边界；
- Parquet 作为不可变批数据产物的优先格式；
- schema、metadata 和分区均由 DatasetManifest 约束。

不会假设 Parquet 文件本身已经表达了 PIT、单位、许可和数据血缘；这些仍需要显式 manifest。

## 6. CVXPY 与数值后端

官方资料：

- [CVXPY Documentation](https://www.cvxpy.org/)

采用：

- 将成熟 solver 作为优化后端；
- 公开约束残差、solver 状态和不可行诊断。

`quant-portfolio` 的公共契约不绑定 CVXPY；未来可以使用其他凸优化、商业 solver 或原生实现。

## 7. 对照总结

```text
研究吞吐与实验结构       参考 Qlib
信号到执行的对象边界     参考 LEAN
事件运行与仿真实盘一致性 参考 NautilusTrader
Run/Artifact/Lineage     参考 MLflow
列式互操作               参考 Arrow/Parquet
数值求解后端             参考 CVXPY 等成熟 solver
```

`quant-core` 的区别在于：它刻意停在技术能力边界，不试图成为包含业务策略、准入、审批和生产运营的全栈产品。

