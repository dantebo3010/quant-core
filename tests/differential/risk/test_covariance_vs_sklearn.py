"""Independent scikit-learn oracle for covariance shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.risk.covariance import ledoit_wolf_shrinkage
from tests.differential._oracles import require


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_ledoit_wolf_shrinkage_matches_sklearn(seed):
    sklearn_covariance = require("sklearn.covariance")
    values = np.random.default_rng(seed).normal(size=(80, 6))
    actual_covariance, actual_shrinkage = ledoit_wolf_shrinkage(pd.DataFrame(values))
    expected_covariance, expected_shrinkage = sklearn_covariance.ledoit_wolf(values)
    np.testing.assert_allclose(actual_covariance, expected_covariance, rtol=1e-12, atol=1e-12)
    assert actual_shrinkage == pytest.approx(expected_shrinkage, rel=1e-12)
