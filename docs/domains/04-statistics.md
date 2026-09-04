# Statistics：`quant_core.stats`

## 目标

提供收益、标签、因子评价、统计检验、样本切分、稳健性和归因的纯计算函数。

## 函数组

### 收益与标签

```python
forward_returns(prices, periods, *, entry_shift=1, method="simple")
excess_returns(returns, benchmark)
compound_returns(returns)
drawdown_series(returns)
```

函数参数明确进入时点和持有期，不把所有语义隐藏在 `shift(-n)` 中。

### 因子评价

```python
pearson_ic(factor, forward_return)
rank_ic(factor, forward_return)
quantile_returns(factor, forward_return, quantiles=5)
turnover(weights_or_ranks)
decay_curve(factor, prices, horizons)
```

### 绩效统计

```python
annualized_return(returns, periods_per_year)
annualized_volatility(returns, periods_per_year)
sharpe_ratio(returns, periods_per_year, risk_free=0.0)
max_drawdown(returns)
information_ratio(returns, benchmark, periods_per_year)
```

### 样本与稳健性

```python
walk_forward_splits(index, train, test, step)
purged_splits(index, label_end, n_splits, embargo=0)
block_bootstrap(values, block_size, n_samples, rng)
hac_tstat(values, max_lags=None)
multiple_test_adjust(pvalues, method="fdr_bh")
```

### 归因

```python
contribution_by_asset(weights, returns)
factor_attribution(returns, exposures, factor_returns)
cost_attribution(gross, costs)
```

## 返回值

- 单一统计量返回 float/Series；
- 需要 estimate、stderr、t-stat、p-value、nobs 时使用轻量结果 dataclass；
- 不生成 HTML、Markdown 或审批结论；
- 不把 IS/OOS 结果写入 Registry。

## 不属于本模块

- 实验管理和排行榜；
- 自动搜索参数；
- OOS 通过门槛；
- Promote/Reject；
- 策略报告生成；
- 数据加载和缓存。

## 测试重点

- 手算收益、复利和回撤；
- forward return 的 entry/exit 边界；
- 常量因子与反向因子；
- split 不重叠及 purge/embargo；
- 固定 RNG 的 bootstrap；
- 与 SciPy/statsmodels 差分；
- 索引重排不改变对齐后的结果；
- 年化必须显式传入 periods_per_year。

## API 风格

尽量接近 SciPy/statsmodels：函数只计算并返回统计结果。研究人员如何解释和使用统计量由外部项目决定。

