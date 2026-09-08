"""quant_core.risk: covariance estimation and risk decomposition.
See docs/migration/inventory.md section 3, B6.
"""

from __future__ import annotations

from quant_core.risk.contribution import risk_contribution
from quant_core.risk.covariance import (
    constant_correlation_shrinkage,
    effective_sample_size,
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    newey_west_adjust,
    project_psd,
)

__all__ = [
    "constant_correlation_shrinkage",
    "effective_sample_size",
    "eigenfactor_adjust",
    "estimate_factor_cov",
    "ewma_covariance",
    "ledoit_wolf_shrinkage",
    "newey_west_adjust",
    "project_psd",
    "risk_contribution",
]
