# Market Rules：`quant_core.market_rules`

> 状态：B18 已实现 `is_buyable`/`is_sellable`/`tradable_mask`/`settlement_date`/
> `sellable_quantity`/`round_to_lot`/`meets_minimum`/`in_session`/`session_of`（见
> [`migration/catalog.yaml`](../migration/catalog.yaml)）。ADR-0005 原本要求先满足
> [ADR-0004](../decisions/0004-consumer-driven-admission.md) 的两消费者门槛，本次是用户
> 2026-09-08 明确要求的显式例外准入，不是门槛被取消。`is_buyable`/`is_sellable` 已与
> `short-alpha-admission::_exit_tradable` 做差分验证（analysis_v2 的 `price_limit.py` 输入
> 是百分比而非限价，按 ADR-0005 本身的要求不适合作为该函数的 oracle）；ADR-0005 提到的第三方
> `jk2bt` 经核实是一个公开但完全空的仓库，无法比对，见 `market_rules/tradability.py` 模块
> 文档字符串与 CHANGELOG.md Batch 18 条目。

## 定义

交易所制度约束的纯判定计算：给定价格、限价、成交量、持仓时间和规则参数，判断某标的在某一
时点**能否成交、能成交多少**。

制度约束与费用计算分开：`market_rules` 回答"能不能"，`execution` 回答"多少钱"，`accounting`
回答"成交后账户变成什么样"。

## 能力

### 可成交性判定

```python
is_buyable(price, *, up_limit=None, volume=None, block_limit_up=True, block_suspended=True)
is_sellable(price, *, down_limit=None, volume=None, block_limit_down=True, block_suspended=True)
tradable_mask(price, *, side, up_limit=None, down_limit=None, volume=None)
```

`side="buy"`/`"sell"` 是规范写法，`"long"`/`"short"` 保留为兼容别名；`price` 是实际成交参考价，
不限定为收盘价。

`bar` 中的 `up_limit` / `down_limit` 由调用方提供，core 不按比例推算（见"不包含"）。

### 结算与可卖数量

```python
sellable_quantity(lots, *, as_of, settlement_days)
settlement_date(trade_date, *, settlement_days, sessions)
```

`lots` 是带建仓时间的批次序列；调用方决定批次的先进先出或其他配对规则。
交易日历尾部没有足够的未来 session 时返回 `None`（数组对应位置为 `None`），而不是把正常的
“尚无已知结算日”当作异常；不在日历中的 `trade_date` 仍抛出异常。

### 下单量规整

```python
round_to_lot(quantities, *, lot_size, method="toward_zero")
meets_minimum(quantities, prices, *, minimum_value)
```

与 `execution.round_lots` 的区别：此处的规整依据是**交易所允许的最小单位**，`execution` 的
规整依据是**策略自身的下单粒度**。两者参数来源不同，实现可共享。

### 交易时段

```python
in_session(timestamps, sessions)
session_of(timestamps, sessions)
```

`sessions` 是调用方传入的区间定义，core 不内置任何交易所的时段表。

## 不包含

- 任何市场的规则默认值：涨跌幅比例、结算周期 N、手数、最小金额、交易时段；
- 由收盘价与比例反推涨跌停价——不同板块比例不同且历史多次调整，推算会引入无法审计的假设；
- 停牌、ST、退市、风险警示的数据来源与判定依据；
- "当前业务是否启用该规则"的开关语义；
- 券商可用性、账户权限、融券可得性、报撤单频率限制；
- 规则随时间变化的历史版本表。

前两项与最后一项属于业务仓库：会因监管公告而变化的是**取值**，只有**算法**属于 core。

## 无状态要求

- 判定只依据传入的 bar、批次和规则参数；
- 不读取当前日期，`as_of` 显式传入；
- 不持有标的状态或历史规则表；
- 不原地修改输入。

## 测试重点

- 一字板：开盘价等于收盘价等于涨停价时的买入判定；
- 触及限价但未封板（收盘价接近而非等于限价）的容差方向；
- 停牌判据：成交量为零、缺失 bar、缺失价格三种情形的区分；
- T+N 边界：建仓当日、第 N 日、跨节假日；
- 手数规整的方向（向零取整不得产生反向交易）与最小金额过滤后的剩余目标；
- 与三份既有实现（`analysis_v2/indicators/price_limit.py`、
  `short-alpha-admission` 的 `_exit_tradable`、`jk2bt/api/limit_api.py`）的差分测试；
- 规则参数缺失时抛出异常，而不是回退到某个市场的隐含默认值。
