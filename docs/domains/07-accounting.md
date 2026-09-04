# Accounting：`quant_core.accounting`

## 目标

提供现金、持仓、成本基础和损益的纯状态转移函数。账户状态由调用者持有，核心函数不保存当前账户。

## 状态模型

使用轻量 frozen dataclass：

```python
@dataclass(frozen=True)
class AccountState:
    cash: Decimal
    quantities: pd.Series
    cost_basis: pd.Series
    realized_pnl: Decimal
    fees_paid: Decimal
```

初期只支持单币种现金股票账户。多币种、衍生品和完整双分录账本等有真实需求后再扩展。

## 状态转移

```python
new_state, entry = apply_fill(state, fill, fee)
new_state, entry = apply_dividend(state, dividend)
new_state, entry = apply_split(state, split_ratio)
new_state = deposit_cash(state, amount)
```

规则：

- 不修改旧状态；
- 返回完整新状态；
- 不保存 journal；
- 事件顺序由调用者负责；
- 核心不读取成交系统。

## 估值与损益

```python
market_value(state, prices)
unrealized_pnl(state, prices)
equity(state, prices)
pnl_breakdown(previous_state, current_state, prices)
reconcile_state(state, fills, cash_flows)
```

金额运算优先 Decimal 或明确 rounding 的数值方式。市场分析结果可使用 float，但必须避免在同一函数中模糊两种精度语义。

## 成本基础

首期实现 average cost：

```python
new_basis, realized = average_cost_transition(
    old_quantity,
    old_basis,
    fill_quantity,
    fill_price,
)
```

FIFO/LIFO 只有出现明确消费者时增加，并通过独立函数实现。

## 不属于本模块

- 真实账户和凭据；
- 持久化 ledger/journal；
- 券商对账工作流；
- 订单生成和组合优化；
- 账户审批与风险限额；
- 实时估值服务；
- 多账户 Runtime。

## 不变量

- 无 fill、现金流或公司行动时状态不变；
- 买入数量增加、现金减少；
- 卖出数量减少并形成 realized PnL；
- fee 只计提一次；
- split 改变数量和单位成本，但不改变经济价值；
- equity 能由 cash 和 position market value 勾稽；
- 同一事件重复应用是否幂等由调用者保证，核心不维护已处理 ID 集合。

## 测试重点

- 买入、加仓、部分卖出、清仓；
- 多次 partial fill；
- 最低费用与 Decimal rounding；
- dividend 和 split；
- 空仓和价格缺失；
- 手算现金/持仓/PnL；
- 旧状态不被修改。

