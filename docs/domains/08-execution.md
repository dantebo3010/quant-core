# Execution：`quant_core.execution`

> 状态：领域候选清单，不是已承诺 API。纯成本算术、target-to-order projection 和 bar fill
> simulation 是三个不同层次；详见[领域实现调研](../research/domain-implementation-survey.md#8-execution)。

## 定义

执行模块计算从目标持仓到交易意图、理论成交和交易成本的纯数学结果。这里的 `execution` 是执行算法与市场微观结构计算，不是券商连接或订单服务。

该名称与 LEAN、NautilusTrader 和 QSTrader 的 execution 层一致。

## 候选能力（未准入）

订单类型、side、bid/ask/OHLC、交易时段、partial fill、累计最低佣金、税和流动性状态会改变
结果。以下简写签名尚未表达这些必要输入。

### 目标到交易

```python
target_quantities(weights, equity, prices, *, multipliers=None)
trade_deltas(current_quantities, target_quantities)
round_lots(quantities, lot_sizes, method="toward_zero")
filter_minimum_notional(trades, prices, minimum)
```

### 成本和滑点

```python
fixed_commission(trades, fee)
proportional_commission(trades, prices, rate)
market_impact(trades, volume, volatility, coefficient)
apply_slippage(reference_prices, trades, model)
```

### 参考成交模型

```python
fill_at_price(order, price, *, available_quantity=None)
participation_fill(order, bar, participation_rate)
```

这些函数返回显式 fill 值，不提交订单，也不等待市场事件。

## 与其他模块的边界

```text
portfolio target → execution trade/fill calculation → accounting state transition
```

订单生命周期、重试、撤单、路由和 Broker API 属于外部 adapter/runtime。

## 不包含

- Broker、Exchange 或 OMS 连接；
- 异步订单状态机；
- 实盘行情订阅；
- 订单审批和交易时段政策；
- 永久保存 order/fill。

## 测试重点

- 买卖方向和现金符号；
- 手数、最小金额和精度边界；
- 零成交量与部分成交；
- 成本非负和冲击单调性；
- 拆单前后线性费用守恒、非线性冲击符合预期。
