# 详细技术方案：包结构、签名规范与实施

> 状态：Draft
>
> 日期：2026-09-04
>
> 上游：[迁移技术方案](plan.md)（手法与批次）、[迁移清单](inventory.md)（逐函数目标）
>
> 本文是实施级规格：给出目标包的完整文件树、公共 API 的签名规范、测试基础设施的文件契约、
> CI 配置和逐函数验收清单。写到可以直接开工的粒度。

## 1. 目标包结构

```text
src/quant_core/
├── __init__.py              只导出版本号，不做聚合导入
├── py.typed
├── _typing.py               ArrayLike / PanelLike / Labels 等共享别名
├── _results.py              共享 frozen dataclass 结果对象
├── _validate.py             内部：形状、轴、NaN 策略的统一检查与报错
├── exceptions.py            AlignmentError / InsufficientData / NumericalError / InfeasibleError
│
├── timeseries/
│   ├── align.py             align_index / asof_join / shift_by_sessions
│   ├── returns.py           simple_returns / log_returns / cumulative_nav / adjust_prices
│   ├── resample.py          resample_bars / session_bucket
│   ├── pit.py               pit_select / apply_disclosure_lag
│   ├── panel.py             to_wide / to_long
│   └── validate.py          validate_ohlc / coverage_ratio / missing_pattern / duplicate_index
│
├── indicators/
│   ├── moving.py            ma / ema / sma / wma / dma / kama
│   ├── oscillator.py        rsi / kdj / wr / cci / macd
│   ├── trend.py             adx / dmi / sar / bias / roc / momentum / efficiency_ratio
│   ├── volatility.py        atr / true_range / parkinson / garman_klass / rogers_satchell
│   ├── channel.py           boll / boll_width / highest / lowest / percentile_rank
│   ├── volume.py            obv / vwma / mfi / cmf / force_index / vol_ratio
│   ├── candle.py            body_ratio / shadow_ratio / close_location_value
│   └── ts_ops.py            ts_mean/sum/std/max/min/rank / ref / diff / slope /
│                            hhv / llv / barslast / count / every / exist
│
├── factors/
│   ├── cross_section.py     cross_rank / cross_zscore / winsorize / demean / quantile_bucket
│   ├── neutralize.py        neutralize / group_neutralize / vector_neut
│   ├── group_ops.py         group_rank / group_zscore / group_mean
│   ├── transforms.py        pasteurize / humpdecay / bucket / days_from_last_change
│   └── chip.py              triangular_chip_pdf / winner_ratio / cost_quantile / cgo
│
├── signals/
│   ├── cross.py             cross_up / cross_down / ma_cross / macd_cross
│   ├── divergence.py        find_local_extrema / detect_divergence
│   ├── candle_pattern.py    doji / hammer / engulfing / gap / n_consecutive
│   ├── strength.py          rsrs_slope / rsrs_zscore
│   └── selection.py         top_k_mask / threshold_mask
│
├── evaluation/
│   ├── performance.py       annualized_return / volatility / sharpe / sortino /
│   │                        calmar / drawdown_series / max_drawdown / ulcer_index /
│   │                        recovery_time / win_rate / tail_ratio / downside_deviation
│   ├── benchmark.py         alpha_beta / information_ratio / capture_ratios /
│   │                        treynor_ratio / rolling_beta / relative_drawdown
│   ├── ic.py                cross_sectional_ic / ic_mean / ic_std / ic_ir /
│   │                        ic_decay / ic_half_life / ic_newey_west_tstat
│   ├── grouping.py          quantile_returns / long_short_return / turnover
│   ├── significance.py      deflated_sharpe_ratio / pbo / benjamini_hochberg / t_test
│   ├── resampling.py        block_bootstrap / bootstrap_ci / permutation_test
│   ├── splitting.py         walk_forward_split / purged_kfold_split
│   └── similarity.py        pnl_overlap / drawdown_overlap / holding_overlap /
│                            effective_dimension / cluster_by_correlation
│
├── risk/
│   ├── covariance.py        sample_covariance / ewma_covariance / ledoit_wolf_shrinkage
│   ├── contribution.py      risk_contribution / factor_risk_decomposition
│   └── scenario.py          historical_var / monte_carlo_var / stress_scenario
│
├── portfolio/
│   ├── weights.py           equal_weight / inverse_volatility / min_variance /
│   │                        mean_variance / risk_parity / kelly_fraction
│   ├── constraints.py       bounds / budget / group_exposure / turnover 投影
│   └── backends.py          可选 CVXPY 后端，缺失时抛 NumericalError
│
├── execution/
│   ├── sizing.py            target_quantities / trade_deltas / round_lots
│   ├── cost.py              proportional_cost / turnover_cost / tiered_slippage
│   └── impact.py            almgren_chriss_impact / participation_impact
│
├── accounting/              第二档，等两个消费者（本期不动）
├── market_rules/            第二档，ADR-0005 Proposed（本期不动）
└── backtest/                第二档（本期不动）
```

**结构规则：**

1. 每个域目录下按**计算族**分文件，不按来源仓库分；
2. 文件内不设子类层次，只有模块级函数与 frozen dataclass；
3. `__init__.py` 只做显式 re-export，不写逻辑，不做条件导入；
4. 私有辅助以 `_` 前缀留在使用它的文件内，跨文件复用的才进 `_validate.py`；
5. 目录深度不超过两层（`quant_core/<domain>/<family>.py`）。

## 2. 依赖与可选后端

```toml
[project]
dependencies = ["numpy>=1.26", "pandas>=2.2"]

[project.optional-dependencies]
solver = ["cvxpy>=1.4"]
dev    = ["pytest>=8", "ruff>=0.6", "mypy>=1.11"]
oracle = ["scipy>=1.11", "statsmodels>=0.14", "empyrical-reloaded", "scikit-learn", "TA-Lib"]
```

- `scipy` **不是**运行时依赖。需要 scipy 的函数（`spearmanr`、`curve_fit`）在 core 里用
  numpy 重新实现，scipy 只作 oracle。理由：`spearmanr` 的逐日循环正是原实现的性能瓶颈，
  向量化实现本来就要自己写；
- 缺 `solver` extra 时，`mean_variance` 抛 `NumericalError` 并说明装哪个 extra，
  **不静默降级**为等权；
- `oracle` extra 只在差分测试里 import，`src/` 下任何文件出现这些 import 即为违规。

## 3. 公共 API 签名规范

### 3.1 通用形式

```python
def function_name(
    data,                    # 主数据，位置参数，只此一个
    *,
    required_param,          # 无合理默认的参数，keyword-only 且无默认值
    optional_param=default,  # 有数学上明确默认的才给默认
    min_periods=None,
    nan_policy="propagate",
): ...
```

### 3.2 强制无默认值的参数

以下参数**必须由调用方给出**，任何默认都会让一部分调用方静默改变行为：

| 参数 | 出现在 | 理由 |
|---|---|---|
| `periods_per_year` | 所有年化函数 | 原实现 `252` 硬编码 9 处；A 股 244/252、周 52、月 12 |
| `method`（winsorize） | `winsorize` | 分位数法与 MAD 法结果显著不同，八份实现各选一种 |
| `min_observations` | `cross_sectional_ic` 等 | 原实现两个入口分别是 5 和 10 |
| `ddof` | 所有涉及标准差的 | numpy 0 / pandas 1，原仓库同一模块内两种约定并存 |
| `rng` | 所有随机算法 | 不使用全局随机状态 |
| `sessions` | 涉及交易日位移的 | 日历属于调用方 |

### 3.3 需显式化的行为参数

| 参数 | 取值 | 默认 |
|---|---|---|
| `nan_policy` | `"propagate"` / `"omit"` / `"raise"` | `"propagate"` |
| `zero_variance` | `"nan"` / `"zero"` / `"raise"` | `"nan"`（多数原实现的行为，且更安全） |
| `ties` | `"average"` / `"min"` / `"max"` / `"first"` | `"average"`（与 pandas/scipy 一致） |
| `clip`（rank） | `None` 或 `(lo, hi)` | `None`（`safe_rank` 的 `[0.01,0.99]` 由调用方传） |

### 3.4 返回值

- 单值 → 标量或 `pd.Series`；
- 同形状变换 → 与输入同类型同索引；
- 多结果 → `_results.py` 的 frozen dataclass，字段带单位注释，**不用 tuple**；
- 诊断信息（迭代次数、是否收敛、被丢弃的样本数）放进结果对象，不写日志。

### 3.5 命名对照

原仓库命名混乱（`compute_` / `calculate_` / `cs_` / `cross_` / 裸名五种前缀并存）。
core 统一：

| 语义 | 命名 | 例 |
|---|---|---|
| 计算一个量 | 直接用量的名字 | `sharpe_ratio` `max_drawdown` `ulcer_index` |
| 变换 | 动词 | `winsorize` `neutralize` `align_index` |
| 截面操作 | `cross_` 前缀 | `cross_rank` `cross_zscore` |
| 时序算子 | `ts_` 前缀 | `ts_mean` `ts_rank` `ts_regression` |
| 分组操作 | `group_` 前缀 | `group_rank` `group_neutralize` |
| 滚动版本 | `rolling_` 前缀 | `rolling_beta` `rolling_max_drawdown` |
| 布尔判定 | `is_` / `has_` | `is_buyable` |

**禁止**：`compute_` `calculate_` `get_` `do_` `run_` `process_` 前缀。

## 4. 测试基础设施（B0）

### 4.1 文件树

```text
tests/
├── conftest.py                  全局 fixture：panel_factory / series_factory / rng
├── unit/                        零 oracle 依赖，只用手算样本
│   └── <domain>/test_<family>.py
├── property/                    性质测试
│   └── test_<domain>_properties.py
├── differential/                需要 oracle extra
│   ├── conftest.py              oracle 缺失时整目录 skip
│   ├── _oracles.py              对 TA-Lib / empyrical / statsmodels / analysis_v2 的封装
│   └── test_<family>_vs_<oracle>.py
└── golden/
    ├── _harness.py              load / assert_matches / update
    └── data/<domain>/<function>.json
```

### 4.2 `conftest.py` 的数据工厂契约

必须提供的 fixture，覆盖所有已知边界：

```python
@pytest.fixture
def panel_factory():
    """返回 make(n_dates, n_symbols, *, seed, holes, constant_cols,
                 all_nan_rows, single_symbol_dates, duplicate_index) -> DataFrame"""
```

每个批次的测试必须至少覆盖这六种形态：正常、含 NaN 空洞、常数列、
整行全 NaN、单标的日期（截面样本数为 1）、重复索引。

### 4.3 `golden/_harness.py` 契约

```python
def assert_golden(name: str, value, *, rtol: float, atol: float) -> None:
    """比对 golden；不存在且 QUANT_CORE_UPDATE_GOLDEN=1 时写入，否则失败。"""
```

- 容差必须逐调用显式给出，不设全局默认；
- `QUANT_CORE_UPDATE_GOLDEN` 在 CI 中永不设置；
- golden 文件含 `inputs_digest`，输入变了但没更新 golden 时报错信息要指出这一点。

### 4.4 `differential/_oracles.py` 契约

```python
def require(name: str):
    """返回 oracle 模块；不可用时 pytest.skip 并说明缺哪个 extra。"""
```

`analysis_v2` 作为 oracle 通过路径注入而非包依赖：环境变量 `ANALYSIS_V2_PATH` 指向本地
仓库，未设置则 skip。core 的 `pyproject.toml` **不得**出现 `analysis_v2`。

### 4.5 CI

```yaml
jobs:
  core:            # 证明零依赖可用
    - pip install -e ".[dev]"
    - ruff check src tests scripts
    - mypy src
    - pytest tests/unit tests/property tests/golden
    - python -c "import quant_core, sys; assert 'scipy' not in sys.modules"

  differential:    # 允许失败但必须可见
    - pip install -e ".[dev,oracle,solver]"
    - pytest tests/differential -v

  docs:
    - python scripts/check_docs.py
```

`core` job 最后一行是**依赖泄漏探针**：导入包之后 `sys.modules` 里不得出现任何 oracle。

## 5. B5 详细规格（技术指标，60 函数）

作为首批的完整样板，其余批次照此格式展开。

### 5.1 签名重写清单

| 原签名 | core 签名 | 变更点 |
|---|---|---|
| `ma(series, window)` | `ma(series, *, window, min_periods=None)` | keyword-only；`min_periods` 显式 |
| `volatility(close, window=20, annualize=True)` | `volatility(close, *, window, periods_per_year, ddof)` | 去掉 `annualize` 布尔开关，改为必填 `periods_per_year`；`ddof` 显式 |
| `parkinson_volatility(...)` 内含 `*np.sqrt(252)` | `parkinson_volatility(high, low, *, window, periods_per_year)` | 252 参数化 |
| `garman_klass_volatility` | 同上 | 252 参数化 |
| `rogers_satchell_volatility` | 同上 | 252 参数化 |
| `variance(close, window=20, annualize=True)` | `variance(close, *, window, periods_per_year=None)` | `None` 表示不年化 |
| `atr_norm` | `atr_norm(high, low, close, *, window)` | 252 移除（该处年化无意义，见下） |
| `max_drawdown(close, window=20)` | **移出 indicators** → `evaluation.rolling_max_drawdown` | 归属修正 |
| `sortino_ratio(...)` | **移出 indicators** → `evaluation.sortino_ratio` | 归属修正 |
| `downside_risk` / `var_95` | **移出** → `evaluation.performance` | 归属修正 |
| `rsi(close, window=14)` | `rsi(close, *, window=14, method="wilder")` | 平滑方式显式（Wilder vs SMA，TA-Lib 用 Wilder） |
| `kdj(...)` | `kdj(high, low, close, *, n, k_period, d_period, method)` | 平滑方式显式 |
| `cross_up/cross_down` | 移入 `signals.cross` | 归属修正：它们产生方向，不是指标 |

**九处 `252` 的处理**：行 426/754/796/837/849/945/1014/1036/1043 全部改为必填
`periods_per_year`。其中 `atr_norm`（行 945）的年化在数学上可疑——ATR 归一化本身是比率，
再乘 √252 没有明确含义。迁移时**保留原行为并标注存疑**，按拆解纪律不在迁移期修改，
记入缺陷清单等迁移后处理。

### 5.2 差分矩阵

| 函数族 | oracle 1 | oracle 2 | 容差 |
|---|---|---|---|
| `ma/ema/wma/sma` | TA-Lib | `panel_compute.compute_ma_ema_factors` | rtol 1e-10 |
| `rsi/kdj/wr/cci` | TA-Lib | `panel_compute.compute_oscillator_factors` | rtol 1e-8（平滑差异） |
| `macd/boll` | TA-Lib | `panel_compute.compute_bollinger_factors` | rtol 1e-10 |
| `atr/true_range` | TA-Lib | `panel_compute.compute_atr_factors` | rtol 1e-10 |
| `adx/dmi/sar` | TA-Lib | — | rtol 1e-6（递归初值敏感） |
| Parkinson/GK/RS 波动 | 论文公式手算 | `panel_compute.compute_stat_factors` | rtol 1e-12 |
| `obv/mfi/cmf` | TA-Lib | `panel_compute.compute_money_flow_factors` | rtol 1e-10 |
| K 线比率族 | 手算 | `panel_compute.compute_candlestick_factors` | 精确 |

**双 oracle 是 B5 排在首位的理由**：TA-Lib 与 `panel_compute` 互相独立，两者同时对齐
才算通过，能挡住"抄错了但两边一样错"。

### 5.3 逐函数验收清单

每个函数合入前，PR 描述里逐条打勾：

```text
[ ] 签名符合 §3，无隐含默认
[ ] docstring 写明：输入形状、单位、min_periods 语义、NaN 行为、返回类型
[ ] 单元测试：正常样本（手算期望值）
[ ] 单元测试：NaN 空洞 / 全 NaN / 常数序列 / 长度不足 window
[ ] 性质测试：不修改输入
[ ] 性质测试：该函数适用的不变量（见 §5.4）
[ ] 差分测试：对齐 §5.2 的两个 oracle
[ ] golden 锚点已写入，容差有依据说明
[ ] 与原实现的差异（若有）已记入 CHANGELOG 并说明受影响的历史结论
```

### 5.4 指标类的性质不变量

| 不变量 | 适用 |
|---|---|
| 平移不变：`f(x + c)` 与 `f(x)` 的关系符合定义 | `ma` `ema` → 同样平移；`rsi` `roc` → 不变 |
| 缩放不变 | `rsi` `kdj` `wr` `cci` 等有界振荡指标 |
| 有界性 | `rsi ∈ [0,100]`、`wr ∈ [-100,0]`、`percentile_rank ∈ [0,1]` |
| 单调性 | `highest` 关于窗口单调不减 |
| 首 `window-1` 个值为 NaN（`min_periods=None` 时） | 全部滚动函数 |
| 常数序列 → `atr = 0`、`volatility = 0`、`rsi` 为定义域边界或 NaN | 全部 |

## 6. B0 → B5 实施步骤

| 步 | 动作 | 产出 | 判定 |
|---:|---|---|---|
| 1 | 建 `exceptions.py` `_typing.py` `_validate.py` | 约 150 行 | mypy 通过 |
| 2 | 建 `tests/conftest.py` 数据工厂（§4.2 六形态） | 约 120 行 | 自测试通过 |
| 3 | 建 `golden/_harness.py`（§4.3） | 约 80 行 | 自测试通过 |
| 4 | 建 `differential/_oracles.py`（§4.4） | 约 100 行 | 无 oracle 时整目录 skip |
| 5 | 改 `pyproject.toml` 与 CI（§2、§4.5） | — | 两个 job 均绿，泄漏探针通过 |
| 6 | 迁 `indicators/moving.py`（6 函数） | 约 90 行 | §5.3 清单全绿 |
| 7 | 迁 `oscillator.py` `trend.py`（16 函数） | 约 260 行 | 同上 |
| 8 | 迁 `volatility.py` `channel.py`（17 函数） | 约 280 行 | 同上；九处 252 全部参数化 |
| 9 | 迁 `volume.py` `candle.py`（13 函数） | 约 190 行 | 同上 |
| 10 | 归属修正：4 个函数移入 `evaluation`，2 个移入 `signals` | — | 原名在 `indicators` 下不再存在 |
| 11 | 写 `CHANGELOG.md` 的 0.1.0 条目 | — | 列出全部口径变更与受影响历史结论 |

第 1–5 步是 B0，第 6–11 步是 B5。B0 完成前不写任何计算函数。

## 7. 排期与工作量

| 批次 | 函数数 | 生产行 | 测试行 | 手法 |
|---|---:|---:|---:|---|
| B0 基础设施 | — | 450 | 200 | — |
| B5 技术指标 | 54 | 900 | 1300 | A |
| B7 时序算子 | 30 | 600 | 900 | A |
| B1 截面算子 | 12 | 350 | 750 | A+B |
| B8 WQ 族算子 | 22 | 450 | 700 | A |
| B2 收益绩效 | 20 | 350 | 600 | A |
| **B12 基准相对统计**（新） | 12 | 250 | 450 | A |
| B3 因子评价 | 15 | 400 | 650 | A+B |
| B4 显著性与重采样 | 12 | 400 | 700 | B |
| **B13 切分与防泄漏**（新） | 5 | 300 | 600 | B |
| B11 相似度与冗余 | 8 | 250 | 400 | A |
| B6 风险与组合 | 18 | 550 | 800 | A+B |
| **B14 冲击与成本公式**（新） | 8 | 250 | 450 | A+B |
| B9 PIT 与偏差 | 8 | 500 | 900 | C |
| B10 数据校验原语 | 10 | 250 | 450 | B |
| **合计** | **234** | **约 6250** | **约 9850** | |

第三轮新增三个批次：

- **B12 基准相对统计** — `alpha_beta` `information_ratio` `capture_ratios`
  `treynor_ratio` `rolling_beta` `relative_drawdown` `ulcer_index` `recovery_time`
  `tail_ratio` `downside_deviation`。oracle：empyrical；
- **B13 切分与防泄漏** — `walk_forward_split` `purged_kfold_split`（含 embargo）
  `sensitivity_analysis`。这批**必须有专门的泄漏测试**：构造一个人为泄漏的数据集，
  验证 purged 切分能挡住而普通切分挡不住；
- **B14 冲击与成本公式** — `almgren_chriss_impact` `participation_impact`
  `turnover_cost` `tiered_slippage`（表由调用方传）`estimate_capacity`。
  oracle：Almgren-Chriss 原论文数值例。

**建议排期：B0 → B5 → B7 → B1 → B8 → B2 → B12 → B3 → B4 → B13 → B11 → B6 → B14 → B9 → B10。**

B13 紧跟 B4 是因为两者共用重采样与切分的测试夹具；B14 排在 B6 之后是因为容量估计要用到
组合权重。

## 8. 每批的门禁

除[迁移清单](inventory.md)第 6 节的六条通用验收：

1. `core` job 的依赖泄漏探针必须通过——任何一批引入运行时新依赖即为阻断；
2. 该批涉及的**全部参数化雷**（§3.2 表）已消除，用 grep 自证：
   `grep -rn "252\|365\|ddof=1\|min_stocks" src/` 无命中；
3. 该批的差分矩阵全绿，或每条不绿都有 CHANGELOG 条目；
4. `mypy src` 无 error（strict）；
5. 单批耗时超过两周则按族拆分交付，不整批悬空。

## 9. 与账户骨架的接续

B5 + B7 + B1 + B2 + B12 完成后改造骨架，具体映射见
[迁移技术方案](plan.md)第 9 节。新增两条：

- B13 完成后，骨架加入 purged walk-forward 分段，替代当前"一次跑完全程"；
- B14 完成后，骨架的固定费率换成 ADV 分层 + Almgren-Chriss 冲击，**分层表仍由
  `config.py` 传入**，core 只提供查表与公式。
