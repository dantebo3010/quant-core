# Accounting：`quant-accounting`

- 状态：Draft
- 依赖：`quant-types`

## 1. 使命

`quant-accounting` 根据成交、现金流、公司行动、融资和估值事件维护可审计账本，生成现金、持仓、成本基础、净值和损益。

该领域必须独立于策略与订单决策：相同 FillEvent 流应得到相同账本结果。

## 2. 核心对象

```text
LedgerEntry
CashBalance
PositionLot
Position
CostBasis
RealizedPnL
UnrealizedPnL
AccruedFee
AccountSnapshot
ValuationSnapshot
ReconciliationReport
```

账本建议使用双分录或具有同等可验证性的不可变 journal 模型，而不是每天覆盖当前持仓表。

## 3. 事件来源

账本消费：

- FillEvent；
- fee/tax/funding/borrow event；
- deposit/withdrawal；
- dividend/coupon；
- split/consolidation；
- symbol/instrument change；
- expiration/exercise/assignment；
- mark/FX rate；
- correction/reversal。

所有更正通过反向和新条目完成，不原地改写历史。

## 4. 会计能力

### 4.1 现金

- 多币种余额；
- settled/unsettled；
- reserved/available；
- fee accrual；
- FX valuation；
- external cash flow。

### 4.2 持仓

- long/short；
- average/FIFO 等成本基础算法插件；
- lot-level sellability；
- corporate action 调整；
- realized/unrealized PnL；
- notional 和 exposure。

### 4.3 估值与收益

- mark source 和时间；
- stale/missing mark；
- base currency conversion；
- NAV/equity；
- time-weighted return；
- money-weighted return 接口；
- gross/net/cost PnL 分解。

## 5. 公共 API 草案

```python
ledger = Ledger.open(base_currency="CNY", initial_cash=...)
ledger = ledger.apply(fill_event)
ledger = ledger.apply(dividend_event)
snapshot = ledger.value(marks=mark_set, at=timestamp)
report = reconcile(snapshot, external_statement)
```

实现可以内部使用可变状态提升性能，但外部观察必须体现顺序化 journal 和版本。

## 6. 明确不做

- 不生成订单。
- 不判断信号有效性。
- 不进行组合优化。
- 不读取业务账户配置或券商凭据。
- 不静默补齐缺失 mark。
- 不使用算术累计替代定义要求的几何收益。
- 不将模拟账本声称为真实券商账本。

## 7. 核心不变量

- 现金变化 = 外部现金流 + 成交现金流 + 收益现金流 - 费用税费，在定义范围内可勾稽。
- Position 由有效 ledger entries 唯一重建。
- realized + unrealized + income - costs 与权益变化相符。
- 拆股不凭空改变经济价值。
- 多币种估值记录使用的 FX rate 和时间。
- 同一事件幂等应用，不重复记账。
- 账本任一 snapshot 可以从 genesis 或 checkpoint + journal 重建。

## 8. 精度

- 现金与费用使用 Decimal/定点语义。
- 市场风险分析可使用浮点，但入账前必须量化到币种精度。
- rounding policy 是显式配置并写入 ledger metadata。
- FX 转换保留原币金额、汇率和本位币金额。

## 9. 测试策略

- 买入、部分卖出、全部卖出的手算 golden ledger。
- 多次 partial fill 与费用分摊。
- dividend、split、rights 等公司行动。
- 多币种和 FX 变动。
- reversal/correction。
- journal replay 与 snapshot hash。
- 独立现金流/持仓恒等式 property tests。
- 与券商对账单 fixture 的 reconciliation 测试。

## 10. 外部对照

- NautilusTrader Portfolio/Cache 的账户状态和事件更新方式。
- 传统不可变 journal/双分录会计原则。
- LEAN SecurityPortfolioManager 可作为行为差分参照，但不复制其业务对象结构。

## 11. MVP

- 单币种现金股票账户；
- buy/sell/fee/tax；
- T+1 lot sellability 数据；
- average cost 和 realized/unrealized PnL；
- dividend/split；
- AccountSnapshot；
- journal replay 与完整勾稽测试。

