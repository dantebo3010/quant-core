# Factors：`quant_core.factors`

> 状态：截面算子（B1）、时序变换（B8）与因子构造原语（F2/F3/F4，
> [factor-core-plan.md](../migration/factor-core-plan.md)）均已实现，共 40 个公开函数，
> 逐函数来源/oracle/golden 锚点见 [migration/catalog.yaml](../migration/catalog.yaml)。
> 本地项目对去极值、标准化、中性化和面板形状曾有不同语义，已知口径差异见
> [领域实现调研](../research/domain-implementation-survey.md#3-factors关键是在哪个截面算)。
> 其中 17 个（因子构造原语 + 报表期原语 + 组合原语，即 F2/F3/F4 新增部分）是轴多态的
> （`_typing.Panel`：接受 `pd.Series` 或宽面板，逐列独立计算），与 [Indicators](02-indicators.md)
> 同一契约；截面算子（`cross_section.py`/`neutralize.py`，6 个）按定义只接受宽面板；早于该
> 契约（B1/B8 遗留，`group_ops.py` 与 `transforms.py` 其余 17 个）仍是 `pd.Series` only，
> 尚未回填。

## 定义

因子是用于解释、预测或排序资产收益/风险的量化变量，通常具有明确的横截面、时序或风险暴露语义。

`factor` 是股票量化研究的标准术语。Zipline 直接使用 `pipeline.factors`；`analysis_v2` 也把 `factors` 作为因子实现位置。Qlib 在 ML 数据集中称其为 `feature`，但预置集合仍命名为 Alpha158/Alpha360。

## 候选能力（除 `quality_score` 外均已实现）

候选函数必须先固定截面轴、universe、缺失值、tie、回归 design matrix 和秩亏行为。
`quality_score` 等无唯一金融公式的便利函数不应在没有双消费者证据时进入 core——
是本节唯一仍未实现的候选，原因正是缺一个真实的第二消费者（ADR-0004）。

### 因子构造原语

```python
momentum(close, *, window, skip=0)                              # construction.py
reversal(close, *, window)
realized_volatility(returns, *, window, ddof, periods_per_year)
value_ratio(numerator, denominator, *, zero_denominator="nan")
amihud_illiquidity(returns, turnover_value, *, window)           # 候选签名未列出，F2 新增
quality_score(*components, weights=None)                         # 未实现，见上
```

### 报表期原语（候选签名未列出，F4 新增；仅确定型算术，字段/日历语义留给调用方）

```python
cumulative_to_quarterly(cumulative, *, is_period_start)   # fundamental.py
trailing_twelve_months(quarterly)
year_over_year(values, *, periods_per_year, zero_denominator="nan")
```

### 截面处理

```python
cross_rank(panel, *, method="average", clip=None)          # rank
winsorize(panel, *, method, limits)
cross_zscore(panel, *, ddof=1, zero_variance="nan")        # standardize
neutralize(panel, *, industry, min_group_size=10)
group_vector_neut(series, x, *, group)                      # orthogonalize（因子对因子；
                                                              # 面板对面板的正交化未实现）
```

### 因子组合

```python
combine_factors(factors, *, weights=None, normalize=True)
vec_avg(*series_args)   # 及 vec_sum / vec_min / vec_max，逐元素多路归约，F3 新增
```

`combine_factors` 只计算组合值，不根据历史效果自动选择权重。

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
