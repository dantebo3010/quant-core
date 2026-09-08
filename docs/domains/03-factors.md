# Factors：`quant_core.factors`

> 状态：部分截面原语已经实现，但尚未通过稳定 API 的完整验收。本地项目对去极值、标准化、
> 中性化和面板形状已有不同语义；当前完成度与已知问题见
> [领域实现调研](../research/domain-implementation-survey.md#3-factors关键是在哪个截面算)。

## 定义

因子是用于解释、预测或排序资产收益/风险的量化变量，通常具有明确的横截面、时序或风险暴露语义。

`factor` 是股票量化研究的标准术语。Zipline 直接使用 `pipeline.factors`；`analysis_v2` 也把 `factors` 作为因子实现位置。Qlib 在 ML 数据集中称其为 `feature`，但预置集合仍命名为 Alpha158/Alpha360。

## 候选能力（其中一部分已实现）

候选函数必须先固定截面轴、universe、缺失值、tie、回归 design matrix 和秩亏行为。
`quality_score` 等无唯一金融公式的便利函数不应在没有双消费者证据时进入 core。

### 因子构造原语

```python
momentum(close, window)
reversal(close, window)
realized_volatility(returns, window)
value_ratio(numerator, denominator)
quality_score(*components, weights=None)
```

### 截面处理

```python
rank(factor, axis="columns", pct=True)
winsorize(factor, limits=(0.01, 0.99))
standardize(factor, method="zscore")
neutralize(factor, exposures, weights=None)
orthogonalize(factors, method="regression")
```

### 因子组合

```python
combine_factors(factors, weights, *, normalize=True)
```

这里只计算组合值，不根据历史效果自动选择权重。

## Feature 与 Factor

```text
Feature：ML 模型输入的通用名称，可能包括日期、编码或任意派生列。
Factor：具有投资、风险或资产排序语义的变量。
```

`quant-core` 面向量化研究，所以公开模块使用 `factors`。未来 ML 应用可以把 factor/indicator 输出组织成 feature matrix，但不需要 core 建立 `features` 顶层模块。

## 不包含

- 因子搜索、挖掘和排行榜；
- champion/production 因子；
- Factor Store 和缓存；
- IC、分组收益和准入门槛；
- 具体策略。

## 测试重点

- 截面处理不跨时间；
- 行业/市值中性化残差；
- 极端值、缺失值和常数截面；
- 资产顺序变化后的对齐；
- 因子公式手算与独立实现差分。
