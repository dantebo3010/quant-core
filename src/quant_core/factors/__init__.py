"""quant_core.factors: cross-sectional operators on wide (date x symbol)
panels. See docs/domains/03-factors.md and
docs/migration/inventory.md section 3, B1.
"""

from __future__ import annotations

from quant_core.factors.combine import combine_factors, vec_avg, vec_max, vec_min, vec_sum
from quant_core.factors.construction import (
    amihud_illiquidity,
    momentum,
    realized_volatility,
    reversal,
    value_ratio,
)
from quant_core.factors.cross_section import (
    cross_rank,
    cross_zscore,
    demean,
    quantile_bucket,
    winsorize,
)
from quant_core.factors.fundamental import (
    cumulative_to_quarterly,
    trailing_twelve_months,
    year_over_year,
)
from quant_core.factors.group_ops import (
    group_mean,
    group_neutralize,
    group_rank,
    group_vector_neut,
    group_zscore,
    vector_neut,
)
from quant_core.factors.neutralize import neutralize
from quant_core.factors.transforms import (
    bucket,
    days_from_last_change,
    decay_linear,
    humpdecay,
    last_diff_value,
    normalize,
    pasteurize,
    quantile,
    ts_av_diff,
    ts_backfill,
    ts_ir,
    ts_kurtosis,
    ts_product,
    ts_regression,
    ts_skewness,
)

__all__ = [
    "amihud_illiquidity",
    "bucket",
    "combine_factors",
    "cross_rank",
    "cross_zscore",
    "cumulative_to_quarterly",
    "days_from_last_change",
    "decay_linear",
    "demean",
    "group_mean",
    "group_neutralize",
    "group_rank",
    "group_vector_neut",
    "group_zscore",
    "humpdecay",
    "last_diff_value",
    "momentum",
    "neutralize",
    "normalize",
    "pasteurize",
    "quantile",
    "quantile_bucket",
    "realized_volatility",
    "reversal",
    "trailing_twelve_months",
    "ts_av_diff",
    "ts_backfill",
    "ts_ir",
    "ts_kurtosis",
    "ts_product",
    "ts_regression",
    "ts_skewness",
    "value_ratio",
    "vec_avg",
    "vec_max",
    "vec_min",
    "vec_sum",
    "vector_neut",
    "winsorize",
    "year_over_year",
]
