> **1.0 Boundary Notice**: `quant_core.accounting` has been moved out of `quant-core` into upper-layer execution/trading frameworks. This design note is preserved for historical ADR reference.

# Accounting：`quant_core.accounting`

> 状态：B18 已实现 `apply_fill`/`apply_dividend`/`apply_split`/`realized_pnl`/`unrealized_pnl`/
> `mark_to_market`/`portfolio_equity`（见 [`migration/catalog.yaml`](../migration/catalog.yaml)），
> 在 ADR-0004 两消费者证据**未齐备**时的显式例外准入下（用户 2026-09-08 拍板）。已选定：
> **平均成本法**（非 FIFO）、**float**（非 Decimal/定点）、**有符号 quantity** 表示多空方向——
> 均是本文档原先列为待定的口径，具体理由见 `accounting/types.py` 模块文档字符串，标注为待真实
> 消费者验证的开放问题，见 CHANGELOG.md Batch 18 条目。netting/hedging、多币种、合约规格仍未
> 涉及；详见[领域实现调研](../research/domain-implementation-survey.md#9-accounting)。

## 定义

根据显式旧状态和金融事件计算新账户状态、持仓成本与损益。模块实现纯状态转移，不持有当前账户，不保存账本。

保留 `accounting` 而不采用 `ledger`：Zipline 的 `ledger` 包含持续记录语义，而本项目只提供入账公式和不可变状态转换。

## 已实现能力

本模块采用平均成本、signed quantity 和 float 算术；这些选择已记录在
`quant_core.accounting.types` 的模块文档中。以下是实际公共契约：

```python
new_state, entry = apply_fill(account, fill, fee)
new_state, entry = apply_dividend(account, dividend, withholding_rate=0.10)

# Explicit non-trade cash movements (tax, cash-in-lieu, reconciliation):
new_state, entry = apply_cash_adjustment(account, -2.50)
new_state, entry = apply_split(account, split)
mark_to_market(account, prices)
realized_pnl(position, fill)
unrealized_pnl(position, price)
portfolio_equity(account, prices)
```

状态可能使用 frozen dataclass，但数值类型必须由消费者的精度需求决定：

```python
from typing import Generic, TypeVar

AmountT = TypeVar("AmountT")

@dataclass(frozen=True)
class AccountState(Generic[AmountT]):
    cash: AmountT
    positions: Mapping[str, Position]
```

类只是值对象。每次转换完整返回新状态，事件顺序由调用方决定。

`str` 键是调用方传入的、不解释语义的稳定标识；核心不负责证券代码标准化。现金、费用、
成交金额和已实现损益不能预先假定统一使用 `Decimal`。可选方案包括整数 minor units、
定点值对象、`Decimal`，或明确误差界限的浮点内部计算；权威账本还需保留原始 fill 与
rounding 规则，不能靠把浮点结果转回小数恢复精度。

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
- dividend（可选代扣税）、显式现金调整、split 与 mark-to-market；
- 旧状态保持不变；
- 事件分段处理和一次处理结果一致。
