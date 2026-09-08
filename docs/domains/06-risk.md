# Risk：`quant_core.risk`

> 状态：候选能力已在 B6/B17 实现完毕（见下方逐项标注与
> [`migration/catalog.yaml`](../migration/catalog.yaml)，权威以其为准）。本文件保留作为
> 领域边界与测试重点的说明；详见[领域实现调研](../research/domain-implementation-survey.md#6-risk)。

## 定义

风险模块估计收益与持仓的风险、暴露和压力结果，为组合构建和评价提供输入。它只回答“风险是多少、来自哪里”，不负责决定业务是否接受这些风险。

将 `risk` 从 `portfolio` 中独立出来，与 LEAN、NautilusTrader 的模块边界以及 PyPortfolioOpt 的 `risk_models` 命名一致。

## 候选能力（已实现，见 catalog.yaml）

风险结果需要保留资产顺序、频率/单位、估计窗口、PSD 处理和诊断——以下每个签名旁标注了
实现它的实际函数名（与本文签名不完全一致时以实现为准，因为签名在实现时被具体化，比如
补上了 `*` 强制关键字参数）。

### 风险估计

```python
sample_covariance(returns)          # 见 pandas .cov()，quant_core 未重复封装
ewma_covariance(returns, span)      # -> risk.covariance.ewma_covariance
ledoit_wolf_covariance(returns)     # -> risk.covariance.ledoit_wolf_shrinkage /
                                     #    risk.covariance.constant_correlation_shrinkage（两种历史口径，见 B17 说明）
historical_var(returns, level=0.95)   # -> risk.exposure.historical_var（已实现）
historical_cvar(returns, level=0.95)  # -> risk.exposure.historical_cvar（已实现）
```

### 组合风险与暴露

```python
portfolio_volatility(weights, covariance)          # -> risk.contribution.risk_contribution 的第一个返回值
marginal_risk_contribution(weights, covariance)    # -> risk.contribution.risk_contribution 的第二个返回值
component_risk_contribution(weights, covariance)   # -> risk.contribution.risk_contribution 的第三个返回值
factor_exposure(weights, exposures)                # -> risk.exposure.factor_exposure（已实现）
tracking_error(weights, benchmark_weights, covariance)  # -> risk.exposure.tracking_error（已实现，
                                                          # 与 evaluation.benchmark.information_ratio 的
                                                          # 事后跟踪误差是两个不同问题，见该函数文档字符串）
```

### 压力和情景

```python
stress_pnl(positions, shocks)              # -> risk.exposure.stress_pnl（已实现）
scenario_returns(exposures, factor_shocks) # -> risk.exposure.scenario_returns（已实现）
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
