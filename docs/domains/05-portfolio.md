# Portfolio：`quant_core.portfolio`

## 目标

提供风险矩阵、组合权重、约束检查和优化函数。调用者决定资产集合、预期收益和约束参数，核心只求解数学问题。

## 函数组

### 风险估计

```python
sample_covariance(returns)
ewma_covariance(returns, halflife)
shrink_covariance(returns, method="ledoit_wolf")
nearest_psd(matrix)
portfolio_volatility(weights, covariance)
risk_contributions(weights, covariance)
historical_cvar(weights, returns, alpha=0.95)
```

### 简单构建

```python
equal_weights(labels)
rank_weights(scores, *, long_only=True)
inverse_volatility_weights(volatility)
risk_parity_weights(covariance, bounds=None)
```

### 优化

```python
minimum_variance_weights(covariance, *, bounds, budget=1.0)
mean_variance_weights(expected_returns, covariance, risk_aversion, *, constraints)
tracking_error_weights(expected_returns, covariance, benchmark, *, constraints)
cvar_weights(scenarios, *, alpha, constraints)
```

### 约束与诊断

```python
check_bounds(weights, lower, upper)
check_budget(weights, budget, tolerance)
check_exposure(weights, exposure_matrix, limits)
constraint_residuals(weights, constraints)
```

## 输入对齐

- pandas 输入保留 labels 并自动按 label 安全对齐；
- NumPy 输入要求调用者保证轴顺序，复杂结果建议同时传 `labels`；
- covariance 必须是方阵；
- 预期收益与 covariance 轴不一致时明确报错；
- 不允许静默按位置拼接不同 Index。

## 结果

优化返回轻量 `OptimizationResult`：

```text
weights
success
objective_value
residuals
solver_status
message
```

不包含审批状态、PortfolioRelease、账户或策略生命周期。

## 后端

- 解析或 NumPy 实现用于简单算法；
- SciPy/CVXPY 可作为可选后端；
- 不重新开发通用凸优化 solver；
- solver 对象不泄漏为唯一公共返回类型；
- 调用者显式选择 fallback，不在函数内部偷偷换方法。

## 不属于本模块

- 哪些策略或资产有资格参与；
- 账户资金和风险政策；
- 组合审批与发布；
- 自动再平衡调度；
- 持仓、订单和成交；
- 优化结果持久化。

## 测试重点

- 两资产、三资产解析解；
- labels 置换不变性；
- covariance 非对称、非 PSD 和奇异情况；
- 约束不可行；
- 权重和残差容差；
- 风险贡献加总；
- 与 CVXPY/独立 solver 差分；
- 输入不被修改。

## 初期范围

从等权、逆波动、最小方差、均值方差和通用线性约束开始。策略预算、因子组合和股票组合都使用同一数学 API，不在核心建立不同业务产品。

