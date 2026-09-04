# quant-core

`quant-core` 是一个轻量、无状态的量化计算组件库。

它更接近 NumPy、SciPy、statsmodels 或一组高质量 `utils`，而不是研究平台、交易平台或业务框架。核心只提供可复用的函数、不可变配置对象和薄算法类：调用者传入完整数据与参数，组件返回结果，不读取外部状态，也不负责组织业务流程。

```python
result = function(data, parameters)
next_state = transition(previous_state, event, parameters)
```

## 核心原则

- 无隐藏状态：不使用全局单例、当前工作目录、环境变量或系统当前时间。
- 无 I/O：不下载数据、不连接数据库、不调用券商、不管理文件。
- 无业务规则：不包含策略准入、审批、生命周期、正式配置或账户政策。
- 无运行框架：不提供事件总线、Scheduler、Worker、Run Registry 或部署服务。
- 显式计算：时间、窗口、费用、约束和缺失值处理通过参数传入。
- 小组件优先：函数能解决的问题不创建 Engine、Manager 或 Service。
- 可组合：输出可直接作为另一个组件的输入，但没有中央编排器。

## 组件

| 模块 | 能力 | 文档 |
|---|---|---|
| `quant_core.types` | 轻量配置、结果和通用类型 | [Types](docs/domains/01-types.md) |
| `quant_core.data` | 时间对齐、PIT join、复权和面板变换 | [Data](docs/domains/02-data.md) |
| `quant_core.features` | 指标、滚动算子、截面处理和表达式计算 | [Features](docs/domains/03-features.md) |
| `quant_core.stats` | 收益、IC、统计检验、OOS 和归因函数 | [Statistics](docs/domains/04-statistics.md) |
| `quant_core.portfolio` | 风险估计、约束和组合优化函数 | [Portfolio](docs/domains/05-portfolio.md) |
| `quant_core.execution` | 调仓差额、费用、滑点和成交模型 | [Execution](docs/domains/06-execution.md) |
| `quant_core.accounting` | 现金、持仓、成本与损益状态转移 | [Accounting](docs/domains/07-accounting.md) |
| `quant_core.simulation` | 纯函数式向量化与事件序列仿真 | [Simulation](docs/domains/08-simulation.md) |

## 不属于本项目

```text
数据源和数据发布        → 外部应用或 adapter
策略定义与研究流程      → 后续业务项目
Experiment/Run/Artifact → 外部工具，例如 MLflow
任务调度和事件总线      → 外部 runtime
准入、审批和生命周期    → 后续业务项目
券商和实盘连接          → 外部 adapter/runtime
CLI、API、UI 和报表      → 外部应用
```

## 文档

- [设计总览](docs/architecture.md)
- [API 设计](docs/api-design.md)
- [组件索引](docs/index.md)
- [工程质量](docs/quality.md)
- [实施路线图](docs/roadmap.md)
- [开源项目对照](docs/references.md)

当前只建立架构和最小 Python 包骨架，尚未迁移旧项目代码。

