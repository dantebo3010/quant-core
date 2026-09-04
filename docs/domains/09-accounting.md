# Accounting：`quant_core.accounting`

## 定义

根据显式旧状态和金融事件计算新账户状态、持仓成本与损益。模块实现纯状态转移，不持有当前账户，不保存账本。

保留 `accounting` 而不采用 `ledger`：Zipline 的 `ledger` 包含持续记录语义，而本项目只提供入账公式和不可变状态转换。

## 能力

```python
new_state, entry = apply_fill(account, fill, fee)
new_state, entry = apply_dividend(account, dividend)
new_state, entry = apply_split(account, split_ratio)
mark_to_market(account, prices)
realized_pnl(position, fill)
unrealized_pnl(position, price)
portfolio_equity(account, prices)
```

状态可以使用 frozen dataclass：

```python
from decimal import Decimal

@dataclass(frozen=True)
class AccountState:
    cash: Decimal
    positions: Mapping[str, Position]
```

类只是值对象。每次转换完整返回新状态，事件顺序由调用方决定。

`str` 键是调用方传入的、不解释语义的稳定标识；核心不负责证券代码标准化。现金、费用、
成交金额和已实现损益使用 `Decimal`（或明确实现相同定点语义的类型）。价格或权重可以在
研究计算中使用浮点数，但必须在进入权威账本前按调用方声明的币种精度量化。

## 会计恒等式

- 现金变化 = 交易现金流 + 外部现金流 - 费用；
- 权益 = 现金 + 持仓市值；
- 总损益 = 已实现损益 + 未实现损益 + 收益分配 - 费用；
- corporate action 前后经济价值在约定条件下守恒。

## 不包含

- 数据库 journal 和审计日志；
- Broker 对账；
- 税务会计和监管报表；
- 多账户权限、冻结和审批；
- 自动读取价格或 corporate action。

## 测试重点

- 开仓、加仓、减仓、平仓和反手；
- long/short 的平均成本与 realized PnL；
- 手续费和现金守恒；
- dividend、split 与 mark-to-market；
- 旧状态保持不变；
- 事件分段处理和一次处理结果一致。
