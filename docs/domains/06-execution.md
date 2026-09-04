# Execution：`quant_core.execution`

## 目标

提供从目标持仓到交易差额，以及费用、滑点、手数和模拟成交的纯计算组件。不连接券商，不维护订单状态机服务。

## 函数组

### 目标到交易

```python
target_quantities(weights, equity, prices, *, lot_sizes=None)
trade_deltas(current_quantities, target_quantities)
round_to_lot(quantities, lot_sizes, method="toward_zero")
drop_small_trades(trades, prices, min_notional)
net_trades(*trade_vectors)
```

### 费用和滑点

```python
linear_commission(notional, rate, minimum=0.0)
stamp_tax(notional, side, rate)
half_spread_cost(quantity, bid, ask)
fixed_bps_slippage(price, side, bps)
volume_impact(quantity, volume, volatility, coefficient)
```

可复用模型可以做成 frozen callable：

```python
model = LinearCommission(rate=0.0003, minimum=5.0)
fees = model(notional)
```

模型不累计历史费用或账户状态。

### 模拟成交

```python
fill_at_next_open(order, next_bar, *, participation=1.0)
fill_limit_order(order, bar, *, price_priority="conservative")
cap_by_volume(quantity, bar_volume, participation)
```

函数只使用传入的 market snapshot，不读取未来数据或市场连接。

### 可交易数量

```python
sellable_quantity(position_lots, as_of, settlement_rule)
clip_to_sellable(order_quantity, sellable)
clip_to_price_band(price, lower, upper)
```

核心提供计算函数；具体市场当前采用什么规则，由调用者传参。

## 不属于本模块

- Broker client 和 gateway；
- 订单提交、撤单和重试；
- 长期订单状态存储；
- EventBus 和异步执行；
- 交易时段调度；
- 业务上选择哪种成交模型；
- 真实成交真实性判断。

## 无状态要求

- 订单或市场状态作为参数；
- 函数返回 fill/fee/adjusted trade；
- 不保存“当前订单”；
- 不生成全局 order ID；
- 不写日志或文件；
- 随机成交必须显式传入 RNG。

## 测试重点

- 买卖方向与符号；
- 手数取整和残余现金；
- 最低佣金；
- 只对卖出收税；
- limit price 边界；
- volume participation；
- 不使用当前不可知价格；
- 零交易、零费用和输入不变性。

## 外部对照

参考 LEAN 和 NautilusTrader 中费用、滑点和 fill model 的概念，但不引入它们的 ExecutionEngine、订单服务和交易节点。

