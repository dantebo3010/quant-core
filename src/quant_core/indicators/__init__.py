"""quant_core.indicators: rolling operators and technical indicators.

Pure functions over pandas Series. No I/O, no lookback into external state.
See docs/domains/02-indicators.md.
"""

from __future__ import annotations

from quant_core.indicators.candle import (
    body_ratio,
    close_location_value,
    close_open_ratio,
    high_low_ratio,
    lower_shadow_ratio,
    upper_shadow_ratio,
)
from quant_core.indicators.channel import (
    boll,
    boll_width,
    breakout_strength,
    distance_to_high,
    distance_to_low,
    hhv,
    highest,
    llv,
    lowest,
    percentile_rank,
)
from quant_core.indicators.moving import ema, kama, ma, sma, wma
from quant_core.indicators.oscillator import cci, kdj, macd, rsi, wr
from quant_core.indicators.trend import (
    adx,
    bias,
    dmi,
    ma_multi_align,
    momentum,
    roc,
    sar,
)
from quant_core.indicators.volatility import (
    atr,
    atr_norm,
    garman_klass_volatility,
    parkinson_volatility,
    rogers_satchell_volatility,
    true_range,
)
from quant_core.indicators.volume import (
    cmf,
    force_index,
    mfi,
    obv,
    vol_ratio,
    vol_ratio_cross,
    vwma,
)

__all__ = [
    "adx",
    "atr",
    "atr_norm",
    "bias",
    "body_ratio",
    "boll",
    "boll_width",
    "breakout_strength",
    "cci",
    "close_location_value",
    "close_open_ratio",
    "cmf",
    "distance_to_high",
    "distance_to_low",
    "dmi",
    "ema",
    "force_index",
    "garman_klass_volatility",
    "hhv",
    "high_low_ratio",
    "highest",
    "kama",
    "kdj",
    "llv",
    "lower_shadow_ratio",
    "lowest",
    "ma",
    "ma_multi_align",
    "macd",
    "mfi",
    "momentum",
    "obv",
    "parkinson_volatility",
    "percentile_rank",
    "roc",
    "rogers_satchell_volatility",
    "rsi",
    "sar",
    "sma",
    "true_range",
    "upper_shadow_ratio",
    "vol_ratio",
    "vol_ratio_cross",
    "vwma",
    "wma",
    "wr",
]
