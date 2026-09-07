# API 设计

## 1. 函数优先

默认形式：

```python
output = function(input, *, explicit_options)
```

只有当一组固定参数需要复用时才提供 callable class：

```python
cost_model = LinearCost(rate=0.0008)
cost = cost_model(trades)
```

该对象不保存调用历史、账户状态或缓存。

## 2. 输入输出

- 输入不被原地修改，除非函数名和文档明确包含 `_inplace`。
- 返回类型由已准入的消费者契约决定，不承诺一个函数自动兼容 sequence、NumPy 和 pandas。
- 多轴数值计算可返回选定后端对象；需要诊断、单位或时间语义时使用轻量 frozen dataclass。
- 多结果使用 dataclass，不使用位置含义不清晰的长 tuple。
- 数组轴必须通过参数、Index 或结果 metadata 明确。
- 表示瞬间的时间戳必须带 timezone；仅表示交易 session 的值可以使用明确的 date/session label。

## 3. 参数

- 除主要数据外优先使用 keyword-only 参数。
- 不使用项目级 config singleton。
- 不读取环境变量填补缺失参数。
- 不根据当前日期自动确定样本范围。
- 费用、窗口、年化频率、缺失值方法必须显式或有数学上清楚的默认值。

## 4. 错误

使用普通、明确的异常：

```text
ValueError          输入值、形状、区间不合法
TypeError           输入类型不支持
AlignmentError      轴或索引无法安全对齐
InsufficientData    样本不足
NumericalError      未收敛、非有限值等数值问题
InfeasibleError     组合约束不可行
```

异常类型表是候选分类，不要求首版一次性建立全部自定义异常。不返回空表或零权重掩盖错误，
也不把异常只写入日志。

## 5. 状态转移

会计和仿真需要状态，但组件自身仍然无状态：

```python
new_account, entries = apply_fill(
    account=old_account,
    fill=fill,
    fee=fee,
)
```

- `old_account` 不被修改；
- 新状态完整返回；
- 顺序由调用者管理；
- 核心不持有“当前账户”。

## 6. 随机性

随机算法显式接收 RNG；如果 NumPy 成为该能力的已选后端，可以接受
`numpy.random.Generator`：

```python
samples = block_bootstrap(values, block_size=20, rng=rng)
```

组件不调用全局 `numpy.random` 状态。

## 7. 数值约定

- 收益率使用小数形式。
- 年化函数必须接收 `periods_per_year`。
- 组合向量使用显式 labels 或保留 pandas Index。
- NaN 行为逐函数说明，不建立复杂全局 missing policy。
- 研究向量和连续优化可以使用浮点数。
- 会计数值类型由已声明的精度和审计需求选择，可以是整数 minor units、定点值对象、
  `Decimal`，或具有明确误差界限的浮点内部计算。
- 交易金额计算必须说明 rounding、precision 和币种；若结果将进入权威账本，还必须保留
  原始事件和量化规则，不能用事后类型转换声称恢复精度。

## 8. 命名

优先使用动词或标准数学名称：

```text
align_asof
forward_returns
rank_ic
ledoit_wolf_covariance
min_variance_weights
linear_transaction_cost
apply_fill
backtest_weights
```

避免没有必要的抽象名称：

```text
DataManager
FactorEngine
PortfolioService
ExecutionOrchestrator
UnifiedFramework
```

领域名也使用量化行业惯例：

- 市场序列变换叫 `indicator`；
- 具有收益、风险或资产排序语义的变量叫 `factor`；
- 方向、进出场或目标强度叫 `signal`；
- `feature` 只作为机器学习调用方组织输入矩阵时的通用概念，不设顶层模块。
