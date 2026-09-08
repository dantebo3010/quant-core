# Execution：`quant_core.execution`

> 状态：三层均已实现——成本/冲击（B14，`execution.cost`）、目标到交易算术（B17，
> `execution.sizing`）、参考成交（B17，`execution.fills`，见该小节标注的收窄范围）；B19 新增
> 流动性/ADV（`execution.liquidity.max_participation_weights`，见下方小节）。权威以
> [`migration/catalog.yaml`](../migration/catalog.yaml) 为准；详见[领域实现调研](../research/domain-implementation-survey.md#8-execution)。

## 定义

执行模块计算从目标持仓到交易意图、理论成交和交易成本的纯数学结果。这里的 `execution` 是执行算法与市场微观结构计算，不是券商连接或订单服务。

该名称与 LEAN、NautilusTrader 和 QSTrader 的 execution 层一致。

## 候选能力（已实现，见 catalog.yaml；参考成交模型收窄了范围）

订单类型、side、bid/ask/OHLC、交易时段、partial fill、累计最低佣金、税和流动性状态会改变
结果。目标到交易与成本/滑点两组是纯算术，已按下方签名原样实现；参考成交模型组因为这段
歧义，实现时刻意收窄为不含 Order/OHLC 对象的纯信号量夹逼函数，见该小节说明。

### 目标到交易（已实现，`execution.sizing`）

```python
target_quantities(weights, equity, prices, *, multipliers=None)
trade_deltas(current_quantities, target_quantities)
round_lots(quantities, lot_sizes, method="toward_zero")
filter_minimum_notional(trades, prices, minimum)
```

### 成本和滑点（已实现，`execution.cost`，B14）

```python
fixed_commission(trades, fee)                                    # -> execution.cost 未单独实现（过于trivial，
                                                                   #    调用方可直接用 trades*fee）
proportional_commission(trades, prices, rate)                     # 同上
market_impact(trades, volume, volatility, coefficient)            # -> execution.cost.participation_impact /
                                                                   #    almgren_chriss_impact
apply_slippage(reference_prices, trades, model)                   # -> execution.cost.tiered_slippage
```

### 参考成交模型（已实现，`execution.fills`，B17，范围收窄）

```python
fill_at_price(quantity, price, *, available_quantity=None)   # signature narrowed: quantity 为带符号 float，
                                                               # 不是 Order 对象；price 只用于算 notional，
                                                               # 不做价格撮合逻辑
participation_fill(quantity, bar_volume, *, participation_rate)  # 同样收窄：直接传 bar_volume，
                                                                  # 不传 bar 对象，避免猜测用哪个 OHLC 字段
```

这些函数返回显式 fill 值，不提交订单，也不等待市场事件。

### 流动性/ADV（已实现，`execution.liquidity`，B19）

```python
max_participation_weights(adv, aum, *, max_participation)
```

把参与率预算（"单日最多交易某资产 ADV 的百分之几"）转成每资产组合权重上限，直接喂给
`portfolio.optimization` 各 QP 求解函数新增的 `max_weights` 参数。`max_participation` 无默认值——
这是流动性风险容忍度的业务选择，不是数值中性常量。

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
