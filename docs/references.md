# 开源项目对照

`quant-core` 不做另一套 Qlib、LEAN 或 NautilusTrader。它定位在这些平台可以共同调用的底层计算层。

## NumPy / SciPy / pandas / statsmodels

主要借鉴：

- 普通函数和小型算法对象；
- 调用者持有数据和流程；
- 输入输出可以单独理解；
- 不要求初始化平台；
- 算法与 I/O 分离。

这组项目是 `quant-core` 形态上最重要的参考。

- [NumPy](https://numpy.org/doc/stable/)
- [SciPy](https://docs.scipy.org/doc/scipy/)
- [pandas](https://pandas.pydata.org/docs/)
- [statsmodels](https://www.statsmodels.org/stable/)

## Qlib

参考其数据表达式、特征计算、因子分析和组合算法，但不复制 Workflow、Recorder、数据准备和完整研究平台。

- [Qlib Data Layer](https://qlib.readthedocs.io/en/latest/component/data.html)
- [Qlib GitHub](https://github.com/microsoft/qlib)

对应关系：

```text
Qlib feature/data expressions → quant_core.data / features
Qlib analysis                → quant_core.stats
Qlib portfolio algorithms    → quant_core.portfolio
Qlib workflow/recorder       → 不属于 quant-core
```

## LEAN

参考 Insight、PortfolioTarget、费用、滑点、订单和持仓计算之间的概念分离，但不实现 Algorithm Framework 或交易节点。

- [LEAN Algorithm Framework](https://www.quantconnect.com/docs/v2/writing-algorithms/algorithm-framework/overview)
- [LEAN GitHub](https://github.com/QuantConnect/Lean)

对应关系：

```text
Portfolio math / models → quant_core.portfolio
Fee / slippage models   → quant_core.execution
Holdings / PnL math     → quant_core.accounting
Algorithm runtime       → 不属于 quant-core
```

## NautilusTrader

参考其金融计算、订单、成交和账户语义。EventBus、RuntimeNode、Cache、live/backtest infrastructure 明确不进入本项目。

- [NautilusTrader Architecture](https://nautilustrader.io/docs/latest/concepts/architecture/)
- [NautilusTrader GitHub](https://github.com/nautechsystems/nautilus_trader)

## CVXPY

CVXPY 等成熟求解器作为 `portfolio` 的可选数值后端。核心提供简单输入整理、结果校验和金融常用目标，不重新开发通用 solver。

- [CVXPY](https://www.cvxpy.org/)

## 不采用的参考方向

- MLflow Run/Artifact/Registry：属于调用方基础设施。
- Airflow/Prefect/Dagster：属于工作流层。
- Kafka/Redis：属于 runtime/infrastructure。
- Feast Feature Store：属于数据服务和注册层。
- Broker SDK：属于 adapter。

