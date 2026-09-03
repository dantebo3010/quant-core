# Execution：`quant-execution`

- 状态：Draft
- 依赖：`quant-types`

## 1. 使命

`quant-execution` 定义从 PortfolioTarget 或 OrderIntent 到订单生命周期和 FillEvent 的技术语义，提供费用、滑点、市场冲击、可成交性和撮合模型。

它不拥有账户账本，也不决定业务上是否允许部署某个策略。

## 2. 对象链

```text
PortfolioTarget
    ↓ target diff / rebalance planner
OrderIntent
    ↓ validation / sizing / routing
OrderRequest
    ↓ venue or simulator
OrderEvent(accepted/rejected/cancelled/expired/...)
    ↓
FillEvent(partial/full)
```

订单状态变化必须由事件表达，不能直接修改一个可变订单对象后丢失历史。

## 3. 能力范围

### 3.1 Rebalance Planning

- target 与当前持仓的差额；
- cash buffer；
- rounding/lot；
- minimum notional；
- frozen instrument；
- order netting；
- residual cash 诊断。

业务目标不能在此阶段根据收益观点重新优化。

### 3.2 订单状态机

支持：

- market、limit、stop 等基础订单类型；
- submit/accept/reject/cancel/expire；
- partial fill；
- replace/amend 的事件历史；
- time-in-force；
- client/order/venue ID 映射；
- 幂等提交和重复事件处理。

### 3.3 成交模型

- next-open/next-bar；
- bar volume participation；
- quote/tick-based matching；
- limit price crossing；
- partial fill；
- latency model；
- deterministic priority policy。

### 3.4 成本模型

- commission；
- tax/levy；
- spread；
- fixed/linear/piecewise slippage；
- volume/volatility impact；
- borrow/funding 接口。

费用模型返回逐项分解，不能只返回一个总成本。

### 3.5 市场约束插件

- tick size；
- lot size；
- price band；
- halt/suspension；
- T+1 sellability；
- auction/session rules。

规则算法可在核心实现，具体市场参数和当前业务启用政策由外部 adapter/policy 注入。

## 4. Ports

```python
class ExecutionClient(Protocol):
    def submit(self, request: OrderRequest) -> None: ...
    def cancel(self, order_id: OrderId) -> None: ...

class FillModel(Protocol): ...
class FeeModel(Protocol): ...
class MarketRuleSet(Protocol): ...
```

真实券商实现不进入 `quant-core`。

## 5. 明确不做

- 不修改策略信号。
- 不利用未来 bar 决定当前成交。
- 不把未成交量当作成交。
- 不直接修改 Cash/Position；由 accounting 消费 FillEvent。
- 不保存真实账户凭据。
- 不选择券商或执行算法的业务默认值。
- 不在无法成交时寻找替代证券。

## 6. 核心不变量

- 累计成交量不超过订单允许数量，除非订单协议显式允许 overfill 并报错。
- 每个 FillEvent 引用有效订单及其状态历史。
- 成交价格满足订单价格约束和市场规则。
- 同一外部事件重复送达不会重复记为新成交。
- 手续费、税费和滑点分量非重复计提。
- 订单不能在提交前成交。
- 模拟模型只使用当时可见的市场状态。

## 7. 确定性

- 模拟排序使用稳定 event sequence。
- 同时间多订单的优先级规则显式配置。
- 随机成交/延迟模型要求 seed。
- 撮合模型、市场规则和费用版本写入 run manifest。
- live venue 的非确定性进入事件日志，replay 使用已记录事件而不是重新请求券商。

## 8. 测试策略

- 完整订单状态转换表测试。
- partial fill、cancel race、duplicate event 测试。
- limit/market 边界价格测试。
- T+1、停牌、涨跌停和手数规则示例测试。
- 费用分解和金额精度测试。
- 不可使用当前 bar 收盘价提前成交的泄漏测试。
- replay 后 FillEvent 序列一致性测试。

## 9. 外部对照

- LEAN Execution Model：从风险调整目标到订单。
- NautilusTrader ExecutionEngine：订单事件、执行客户端和仿真/live adapter 统一。
- vn.py gateway：具体中国市场交易接口应位于外部 adapter 层。

## 10. MVP

- OrderIntent/Request/Event/Fill；
- market/limit 状态机；
- next-open 和基础 bar fill model；
- commission、tax、spread/slippage；
- lot、tick、T+1 和 suspension 规则接口；
- paper ExecutionClient；
- 状态机与重复事件测试。

