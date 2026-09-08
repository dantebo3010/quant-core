"""quant_core.attribution: decomposing portfolio return into interpretable
pieces -- allocation/selection/interaction (Brinson-Hood-Beebower) and
time-series factor-return attribution (OLS).

Both are Tier 1 under ADR-0006: deterministic formulas with an
independent oracle (analysis_v2/backtesting/attribution.py for the
decomposition identities; statsmodels' OLS for the regression), not
semantic conventions needing two real consumers.
"""

from __future__ import annotations

from quant_core.attribution.brinson import brinson_attribution
from quant_core.attribution.factor import factor_return_attribution

__all__ = [
    "brinson_attribution",
    "factor_return_attribution",
]
