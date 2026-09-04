# Risk：`quant_core.risk`

## 定义

风险模块估计收益与持仓的风险、暴露和压力结果，为组合构建和评价提供输入。它只回答“风险是多少、来自哪里”，不负责决定业务是否接受这些风险。

将 `risk` 从 `portfolio` 中独立出来，与 LEAN、NautilusTrader 的模块边界以及 PyPortfolioOpt 的 `risk_models` 命名一致。

## 能力

### 风险估计

```python
sample_covariance(returns)
ewma_covariance(returns, span)
ledoit_wolf_covariance(returns)
historical_var(returns, level=0.95)
historical_cvar(returns, level=0.95)
```

### 组合风险与暴露

```python
portfolio_volatility(weights, covariance)
marginal_risk_contribution(weights, covariance)
component_risk_contribution(weights, covariance)
factor_exposure(weights, exposures)
tracking_error(weights, benchmark_weights, covariance)
```

### 压力和情景

```python
stress_pnl(positions, shocks)
scenario_returns(exposures, factor_shocks)
```

已实现收益路径的 drawdown、Sharpe 等事后绩效指标归入 `evaluation`；本模块聚焦可供组合构建使用的风险估计和前瞻情景计算。

## 与其他模块的边界

```text
timeseries/evaluation → 风险样本与统计量
risk                  → covariance、exposure、VaR、stress
portfolio             → 使用这些估计生成目标权重
业务平台              → 限额、告警、审批和处置
```

## 不包含

- 风险限额和超限处置；
- 实时监控、告警和风控审批；
- 账户适当性或监管规则；
- 组合优化器；
- 市场数据加载和情景库管理。

## 测试重点

- 协方差矩阵对称性与半正定性质；
- 风险贡献求和等于组合风险；
- labels 和矩阵轴严格对齐；
- 极端尾部、短样本和缺失值；
- 与 NumPy、SciPy、sklearn 或已知解析解差分。
