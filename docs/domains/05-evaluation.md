# Evaluation：`quant_core.evaluation`

> 状态：基础绩效、IC 和部分统计候选已经实现，但尚未通过稳定 API 的完整验收。算术年化与
> CAGR 已用参数区分；`ddof`、risk-free、forward return 和 B4 方法学仍需继续收敛。详见
> [领域实现调研](../research/domain-implementation-survey.md#5-evaluation漂亮数字背后可能是不同公式)。

## 定义

对因子、信号、预测和回测结果进行统计评价。采用 `evaluation` 而不是 `stats`，因为 SciPy/statsmodels 已经覆盖通用统计，本模块只保留量化评价语义。

该名称与 `analysis_v2.evaluation`、Qlib `contrib.evaluate` 接近。

## 候选能力（其中一部分已实现）

绩效指标必须以公式命名并明确输入是 simple/log return 还是净值。purge、HAC、bootstrap
和 multiple testing 在方法学契约与本地消费者出现前仅保留为调研主题。

### 标签和收益

```python
forward_returns(prices, periods, *, entry_shift=1)  # 已实现
excess_returns(returns, benchmark)
compound_returns(returns)
drawdown_series(returns)
```

### 因子和信号评价

```python
pearson_ic(factor, forward_return)
rank_ic(factor, forward_return)
quantile_returns(factor, forward_return, quantiles=5)
signal_turnover(signal)
decay_curve(factor, prices, horizons)
```

### 绩效指标

```python
annualized_return(returns, periods_per_year)
annualized_volatility(returns, periods_per_year)
sharpe_ratio(returns, periods_per_year, risk_free=0.0)
max_drawdown(returns)
information_ratio(returns, benchmark, periods_per_year)
```

### 稳健性

```python
walk_forward_splits(index, train, test, step)
purged_splits(index, label_end, n_splits, embargo=0)
block_bootstrap(values, block_size, n_samples, rng)
hac_tstat(values, max_lags=None)
multiple_test_adjust(pvalues, method="fdr_bh")
```

## 不包含

- 通用概率分布和回归库的重复实现；
- 因子排行榜、证书和 Gate；
- 自动参数搜索；
- 报告页面和 Experiment 管理；
- 是否通过的业务结论。

## 测试重点

- forward return 时点；
- 复利与最大回撤；
- 常量/随机/反向因子；
- purge 和 embargo 无重叠；
- 与 SciPy/statsmodels/empyrical 差分；
- 年化频率必须显式。
