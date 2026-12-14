# quant-core

**量化研究与统计验证领域的 SciPy（The SciPy of Quantitative Research & Validation）。**

[English README](README.md) · [完整文档](docs/index.md) · [外部库数值对拍](docs/numerical-comparison.md) · [千万级面板性能基准](docs/benchmarks.md) · [变更日志](CHANGELOG.md)

`quant-core` 是一个轻量、零 I/O、无状态的 Python 量化数学与统计验证基础库，专注于因子工程、风险模型、组合优化与防过拟合统计评估。

- **纯 Python 单包、极简依赖**：核心仅依赖 `numpy` 与 `pandas`（凸优化求解器 `cvxpy` 为可选依赖），免 C 编译、零数据源/数据库耦合、零交易框架绑架。
- **零隐性口径陷阱**：所有在量化代码中容易静默分叉的金融语义参数（`periods_per_year`、`winsorize(method=...)`、`min_observations`、`ddof`、随机种子）均强制显式声明，杜绝静默默认值。
- **输入不可变与轴多态**：严禁原地修改调用方数据；时序与技术指标算子严格满足 `f(panel)[col] == f(panel[col])`，`Series` 与 `DataFrame` 数学完全等价。
- **可审计六层验证体系**：内置 1,994+ 自动化测试，覆盖单元测试、Hypothesis 数学不变量属性测试、独立第三方库差分对拍（TA-Lib、SciPy、statsmodels、scikit-learn、empyrical-reloaded）、冻结 Golden 数值锚点、端到端集成测试与千万级大面板基准测试。

## 安装

```bash
pip install quant-core

# 安装可选凸优化求解器（cvxpy）
pip install "quant-core[solver]"
```

运行环境要求：Python 3.11+、NumPy 1.26–2.4、pandas 2.2.x。

## 核心模块（248 项审计级公开函数）

| 模块 | 核心能力 |
| :--- | :--- |
| `quant_core.evaluation` | 截面 IC 家族、绩效指标（`sharpe_ratio`、`sortino_ratio`、`calmar_ratio`、`max_drawdown`）、防过拟合与显著性检验（`deflated_sharpe_ratio`、`probability_of_backtest_overfitting`、`newey_west_tstat`、`benjamini_hochberg`、块自助法、`purged_kfold_split`、`walk_forward_split`） |
| `quant_core.factors` | 截面处理（`cross_rank`、`cross_zscore`、`winsorize`、`demean`、`quantile_bucket`）、行业/市值中性化、因子合成、财报 TTM / YoY / 单季拆分 |
| `quant_core.timeseries` | Point-in-Time（PIT）防前视公告掩码、幸存者偏差诊断与动态成分股掩码、交易日历偏移、复权处理 |
| `quant_core.risk` | Ledoit-Wolf 与常数相关收缩、EWMA / Newey-West / 特征因子协方差调整、半正定投影（`project_psd`）、历史 VaR/CVaR、因子暴露与风险贡献 |
| `quant_core.portfolio` | 最小方差、最大夏普、均值方差、风险预算、HRP、Black-Litterman 后验、分数转权重、波动率目标与权重约束校验 |
| `quant_core.indicators` | 80 项轴多态技术指标与滚动算子（含 Qlib 兼容 `qlib_*` 与 Wilder 平滑），与 TA-Lib 逐项差分对拍 |
| `quant_core.signals` | 均线穿越、阈值信号、Top-K 与多空分位选股、持仓期/去抖滤波与 `AlphaOutput` 合成 |
| `quant_core.backtest` | 极简向量化权重转净值回测（`backtest_weights`、`rebalance_backtest`）与净值路径对账 |
| `quant_core.execution` | 调仓股数计算、成交额参与率约束、Almgren-Chriss 滑点/冲击与策略容量模型 |
| `quant_core.attribution` | Brinson 绩效归因与多因子收益归因 |
| `quant_core.market_rules` | 可选市场制度纯判定（涨跌停、停牌、整手取整、T+N 交割日） |

## 快速上手

```python
import numpy as np
import pandas as pd
from quant_core.evaluation import cross_sectional_ic, deflated_sharpe_ratio, sharpe_ratio
from quant_core.factors import cross_zscore, winsorize

rng = np.random.default_rng(42)
dates = pd.bdate_range("2022-01-03", periods=252)
symbols = [f"S{i:03d}" for i in range(50)]

raw_factor = pd.DataFrame(rng.standard_normal((252, 50)), index=dates, columns=symbols)
fwd_returns = pd.DataFrame(rng.normal(0.0005, 0.02, (252, 50)), index=dates, columns=symbols)

# 1. 显式去极值与截面标准化（绝不修改原输入）
clean_factor = cross_zscore(winsorize(raw_factor, method="mad", mad_n=3.0), ddof=1)

# 2. 向量化每日截面 Rank IC（强制指定最小有效样本数）
daily_ic = cross_sectional_ic(clean_factor, fwd_returns, method="rank", min_observations=10)

# 3. 显式年化绩效与防过拟合 DSR 检验
strat_returns = fwd_returns.mean(axis=1)
sr = sharpe_ratio(strat_returns, periods_per_year=252)
dsr = deflated_sharpe_ratio(strat_returns.to_numpy(), n_trials=20)
```

## 千万级大面板实测性能（5,000 股 × 10 年 = 1,250 万单元格）

纯 Python + NumPy/pandas 实测耗时（详见 [docs/benchmarks.md](docs/benchmarks.md)）：

| 算子 | 耗时 | 吞吐量 |
| :--- | :---: | :---: |
| `factors.cross_zscore` | 2.811 s | 4.45 M cells/s |
| `factors.winsorize(method="quantile")` | 3.779 s | 3.31 M cells/s |
| `evaluation.cross_sectional_ic(method="pearson")` | 6.689 s | 1.87 M cells/s |
| `backtest.backtest_weights(lag=1)` | 6.915 s | 1.81 M cells/s |
| `indicators.qlib_mean(window=20)` | 7.256 s | 1.72 M cells/s |
| `factors.winsorize(method="mad")` | 10.259 s | 1.22 M cells/s |

## 版本与数值语义承诺

`quant-core` 遵循面向**数值语义**的严格语义版本规范（见 [docs/versioning.md](docs/versioning.md)）：任何导致“相同输入产生不同输出”的变更均视为破坏性变更，由冻结 Golden 基线与 `docs/api-snapshot.txt` 门禁强制守护。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
