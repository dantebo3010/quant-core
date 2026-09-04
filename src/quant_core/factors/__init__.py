"""quant_core.factors: cross-sectional operators on wide (date x symbol)
panels. See docs/domains/03-factors.md and
docs/migration/inventory.md section 3, B1.
"""

from __future__ import annotations

from quant_core.factors.cross_section import (
    cross_rank,
    cross_zscore,
    demean,
    quantile_bucket,
    winsorize,
)
from quant_core.factors.neutralize import neutralize

__all__ = [
    "cross_rank",
    "cross_zscore",
    "demean",
    "neutralize",
    "quantile_bucket",
    "winsorize",
]
