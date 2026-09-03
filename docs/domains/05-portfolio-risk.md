# Portfolio & Risk：`quant-portfolio`

- 状态：Draft
- 依赖：`quant-types`
- 可选数值后端：NumPy/SciPy、专用凸优化器

## 1. 使命

`quant-portfolio` 提供从预测、预期收益、风险估计和显式约束生成 PortfolioTarget 的数值能力，并提供风险度量、暴露分析、约束编译和不可行诊断。

它不决定哪些策略已经通过准入，也不审批自己的输出。

## 2. 子领域

```text
estimators/       expected return、covariance、exposure 估计
risk/             volatility、VaR/CVaR、drawdown proxy、scenario
constraints/      约束类型、编译、残差和冲突诊断
optimizers/       数值求解器及统一结果
construction/     rank/equal/risk parity/optimized target
projection/       对既有目标做最小偏离的可行性投影
diagnostics/      边际贡献、稳定性、集中度和敏感性
```

## 3. 核心对象

```text
AssetVector / StrategyVector
ExpectedReturnEstimate
CovarianceEstimate
ExposureMatrix
ScenarioMatrix
ConstraintSet
ObjectiveSpec
OptimizationProblem
OptimizationResult
PortfolioTarget
RiskAdjustedTarget
InfeasibilityReport
```

所有向量和矩阵必须携带有序 ID 轴，不允许仅靠 NumPy 下标假定资产顺序。

## 4. 风险估计

### 4.1 协方差

- sample covariance；
- shrinkage；
- EWMA；
- factor covariance；
- missing-data aware estimation；
- PSD 检查与修复；
- condition number 和有效秩诊断。

### 4.2 风险度量

- volatility；
- marginal/component contribution；
- tracking error；
- historical/parametric VaR；
- empirical CVaR；
- concentration、HHI；
- factor/industry/style exposure；
- stress scenario loss。

技术包计算风险，不解释某个数值是否被业务允许。

## 5. 约束

标准约束：

- budget、cash、gross/net exposure；
- long-only/long-short；
- lower/upper bounds；
- turnover；
- transaction-cost approximation；
- group/family/sector caps；
- factor exposure；
- cardinality 的可选近似或专用求解；
- minimum trade/lot 的投影接口；
- frozen position；
- target deviation。

约束必须可独立计算残差、解释违反原因，并能生成稳定 constraint ID。

## 6. 优化器

首批算法：

- equal weight、rank weight；
- inverse volatility；
- minimum variance；
- mean-variance；
- risk parity；
- tracking-error minimization；
- robust return；
- empirical CVaR；
- minimum-deviation feasibility projection。

统一结果包含：

```text
status
weights
objective_value
solver_name / solver_version
iterations / tolerance
constraint_residuals
duals_if_available
warnings
input_fingerprint
```

## 7. 公共 API 草案

```python
problem = OptimizationProblem(
    assets=axis,
    objective=MeanVariance(...),
    expected_returns=mu,
    covariance=cov,
    constraints=constraints,
)

result = solve(problem, solver=SolverSpec(...))
target = result.require_feasible().to_portfolio_target(as_of=...)
```

## 8. 组合与业务的边界

外部业务系统负责：

- 选择 eligible instruments/strategies；
- 确定 capital、风险上限和 policy 参数；
- 审批 OptimizationResult；
- 发布权威 PortfolioRelease；
- 决定何时重新优化。

核心只接受已经解析好的问题并给出可审计数值结果。

`projection` 与 `optimization` 必须区分：

- optimization 可以包含收益观点；
- projection 只最小化对既有目标的偏离并满足硬约束；
- projection 不得添加新的预期收益目标。

## 9. 明确不做

- 不读取策略准入状态。
- 不维护账户级 production 目标。
- 不自动批准、发布或执行目标。
- 不在求解失败时偷偷切换成另一业务策略。
- 不把不可行结果填零后标记成功。
- 不将 solver-specific 对象泄漏到稳定公共契约。

## 10. 核心不变量

- 权重轴与输入估计轴严格对齐。
- 成功结果满足所有硬约束容差。
- 不可行、未收敛和数值失败是不同状态。
- 风险贡献之和在定义容差内等于组合风险。
- 资产重排不改变重新对齐后的结果。
- 估计和优化的 as-of/known-at 不晚于目标决策时间。
- fallback 必须由调用者显式请求并记录，不能隐式发生。

## 11. 测试策略

- 两资产和三资产解析解 golden tests。
- 约束残差 property tests。
- 资产顺序 permutation invariance。
- 奇异、非 PSD 和 ill-conditioned covariance 测试。
- 不可行约束最小冲突集诊断。
- 与至少一个独立 solver 差分验证。
- 微小输入扰动的稳定性测试。
- projection 不增加目标外资产的负向测试。

## 12. 外部对照

- LEAN Portfolio Construction/Risk Management：目标与风险调整对象分离。
- Qlib Portfolio Strategy：预测到组合决策的松耦合接口。
- CVXPY/成熟优化器：后端能力来源，但核心契约不绑定单一 solver。

## 13. MVP

- 带 ID 轴的向量/矩阵；
- sample + shrinkage covariance；
- equal、inverse-vol、minimum-variance、mean-variance；
- budget/bounds/group/turnover 约束；
- PortfolioTarget；
- solver receipt 和 infeasibility report；
- FPE 现有能力的独立差分验证计划。

