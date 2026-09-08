# Portfolio：`quant_core.portfolio`

> 状态：B6/B17 已实现"优化"与"约束与诊断"两节列出的全部函数（`score_weights` 除外，
> 见该小节标注）；实际签名按问题族显式列出关键字参数（`weight_bounds`、`group_membership`
> + `group_bounds`、`previous_weights` + `turnover_limit`），**不是**下方 `constraints=None`
> 的通用占位形式——这一点在实现时被证明是对的，保留下方原始候选签名供历史对照。权威以
> [`migration/catalog.yaml`](../migration/catalog.yaml) 为准；详见[领域实现调研](../research/domain-implementation-survey.md#7-portfolio)。

## 定义

把预期收益、风险估计、资产分数和显式约束转换为目标权重或目标持仓。模块只做组合构建数学，不持有“当前组合”，也不决定某个策略是否获准交易。

`portfolio` 是 LEAN、NautilusTrader、vectorbt 和 PyPortfolioOpt 中都可比较的标准名称。

## 候选能力（未准入）

每个优化函数必须先限定 long/short、现金、预算、交易可行性、成本、约束的凸性和 solver
状态政策。连续权重与离散股数/手数分配应分开准入。

### 直接分配

```python
equal_weights(assets)                        # -> portfolio.weights.equal_weight（已实现，B6）
score_weights(scores, *, long_only=True)      # 未实现：score->weight 映射（比例？排名？softmax？）
                                               # 本身带业务口径色彩，未纳入 B17
inverse_volatility_weights(volatility)        # -> portfolio.weights.inverse_volatility_weights（已实现，B6）
risk_budget_weights(covariance, budgets=None) # -> portfolio.optimization.risk_budget_weights（已实现，B17）
```

### 优化

```python
minimum_variance_weights(covariance, constraints=None)
mean_variance_weights(expected_returns, covariance, risk_aversion, constraints=None)
maximum_sharpe_weights(expected_returns, covariance, risk_free=0.0, constraints=None)
tracking_error_weights(expected_returns, covariance, benchmark, constraints=None)
```

四个均已在 `portfolio.optimization` 实现（B17），签名见该模块文档字符串；`constraints=None`
被拆成显式关键字参数，而不是一个通用约束对象。

### 约束与诊断

```python
weight_bounds(lower, upper)                              # -> 每个优化函数自己的 weight_bounds 关键字参数
budget_constraint(total=1.0)                              # -> 每个优化函数内置 sum(w)=1 约束，未做成独立函数
group_exposure_constraint(groups, lower=None, upper=None) # -> group_membership + group_bounds 关键字参数对
turnover_constraint(previous_weights, maximum)            # -> previous_weights + turnover_limit 关键字参数对
validate_weights(weights, constraints)                    # -> portfolio.diagnostics.validate_weights（已实现，B17）
```

结果返回权重、求解状态、目标值（`OptimizationResult`）和约束残差（`validate_weights`），
而不只返回一个数组。

## 与其他模块的边界

- `risk` 产生 covariance、volatility 和 exposure；
- `signals` 或调用方产生 score/alpha；
- `portfolio` 计算目标权重；
- `execution` 把目标权重转换为交易差额；
- 资产池资格、策略额度和账户政策属于业务层。

## 不包含

- 标的准入、黑白名单和审批；
- 策略生命周期与资金分配流程；
- 当前账户或实时行情读取；
- 自动选择优化目标；
- 订单、成交和账本。

## 测试重点

- 等权、两资产和对角协方差解析解；
- 权重和、bounds、group exposure 与 turnover 残差；
- 不可行问题明确报错；
- 资产顺序改变时 labels 正确对齐；
- 不同 solver 后端结果在容差内一致。
