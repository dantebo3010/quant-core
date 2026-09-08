# Attribution：`quant_core.attribution`

> 状态：B19 新建。两个函数均已实现——`brinson.brinson_attribution`（Brinson-Hood-Beebower
> 配置/选股/交互效应分解）与 `factor.factor_return_attribution`（时间序列 OLS 因子归因）。
> 两者都是 ADR-0006 Tier 1（确定型公式，`analysis_v2/backtesting/attribution.py` 提供独立
> oracle，已做差分验证），不属于 signals/accounting/market_rules/backtest 那种 Tier 2 显式
> 例外准入。权威以 [`migration/catalog.yaml`](../migration/catalog.yaml) 为准。

## 定义

把组合相对基准的超额收益，或组合收益本身，分解成可解释的若干部分。这是回测之后的诊断层，
不产生权重、不影响回测结果，只解释已经发生的收益从哪里来。

## 已实现能力

### Brinson-Hood-Beebower 绩效归因

```python
brinson_attribution(portfolio_weights, benchmark_weights, portfolio_returns, benchmark_returns)
```

四个输入都是 `(n_periods, n_groups)` 的 numpy 数组（分组通常是行业/板块），必须已对齐——
本模块不做源代码里那套 DataFrame 日期/列交集对齐，遵循本包 numpy-first 的约定，对齐工作
留给调用方（`pandas` 的 `.align`/`.reindex`）。

返回 `BrinsonAttributionResult`：`total_return`（组合减基准的均值收益）严格等于
`allocation_return + selection_return + interaction_return`（分解公式的恒等式，浮点误差范围内），
以及三个按分组拆开的 `*_by_group` 数组。

### 时间序列因子归因

```python
factor_return_attribution(portfolio_returns, factor_returns, *, periods_per_year, risk_free_rate=0.0)
```

`R_p - R_f = alpha + factor_returns @ beta + residual` 的 OLS 解，用 `np.linalg.lstsq`
求闭式解，不依赖 statsmodels（与 `evaluation.benchmark.alpha_beta` 同样的处理）。
`periods_per_year` 无默认值；`risk_free_rate` 默认 `0.0`（数值基准，与
`portfolio.optimization.maximum_sharpe_weights` 的 `risk_free` 一致），不是源代码的 `0.03`。
观测数不足（少于 `n_factors + 2`）时直接抛错，不像源代码那样在样本不足时静默返回全零结果。

## 与其他模块的边界

```text
backtest 输出的收益/权重序列 → attribution 分解 → 报告/诊断
```

- `evaluation` 产生绩效指标（Sharpe、drawdown 等），`attribution` 解释这些指标从何而来；
- `risk.exposure.factor_exposure`/`tracking_error` 是事前（ex-ante）风险度量，`attribution`
  是事后（ex-post）收益分解，两者不是同一件事，不要互相替代；
- `portfolio`/`backtest` 的输出可以直接喂给这里的输入，本模块不反向影响它们。

## 不包含

- 多期 Carino 链接（`analysis_v2/backtesting/attribution.py` 的 `link_multi_period_attribution`/
  `decompose_excess_period`/`compute_multi_period_attribution` 部分）：依赖一个完整的
  `RiskModel`（风格+行业暴露、因子收益）作为输入，属于业务层的风险模型对象，这里没有把
  它一并抽象成通用契约，留给调用方在有风险模型时自行组合；
- 归因报告渲染、图表和 CLI；
- 从持仓快照计算行业权重（`compute_sector_weights_from_holdings`）：这是业务层的行业映射
  查表逻辑，不是通用数学。

## 测试重点

- Brinson 分解恒等式（三项效应之和严格等于 total_return）；
- 按分组的效应求和等于对应的汇总效应；
- 因子归因在无噪声数据上精确恢复已知 alpha/beta；
- 因子归因与 `analysis_v2`/statsmodels 的差分验证；
- 观测数不足、输入形状不匹配时正确抛错。
