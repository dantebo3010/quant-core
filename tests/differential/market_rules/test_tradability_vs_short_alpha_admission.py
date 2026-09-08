"""Differential test against
short-alpha-admission/execution/accounting.py::_exit_tradable, one of the
two implementations (of the three ADR-0005 names) actually available to
compare against -- see market_rules/tradability.py's module docstring for
why the third (jk2bt) could not be included.

``_exit_tradable(bar, side="long")`` answers "can we exit a long
position", i.e. sell -> matches :func:`is_sellable`. ``side="short"``
answers "can we exit a short position", i.e. buy to cover -> matches
:func:`is_buyable`. Both use the same multiplicative tolerance form
(``limit * (1 +/- tolerance)``) this module's default ``tolerance=0.001``
reproduces exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.market_rules.tradability import is_buyable, is_sellable
from tests.differential._oracles import require_module_from_env


@pytest.fixture
def accounting():
    return require_module_from_env(
        "SHORT_ALPHA_ADMISSION_PATH", "src/short_alpha_admission/execution/accounting.py"
    )


@pytest.mark.parametrize(
    "close,down_limit,volume",
    [
        (5.0, 5.0, 100.0),
        (5.02, 5.0, 100.0),
        (4.9, 5.0, 100.0),
        (5.0, 5.0, 0.0),
        (5.0049, 5.0, 100.0),
        (5.006, 5.0, 100.0),
    ],
)
def test_is_sellable_matches_exit_tradable_long(accounting, close, down_limit, volume):
    bar = pd.Series({"close": close, "down_limit": down_limit, "volume": volume})
    want = accounting._exit_tradable(bar, side="long")
    got = bool(is_sellable([close], down_limit=[down_limit], volume=[volume])[0])
    assert got == want


@pytest.mark.parametrize(
    "close,up_limit,volume",
    [
        (10.0, 10.0, 100.0),
        (9.98, 10.0, 100.0),
        (10.1, 10.0, 100.0),
        (10.0, 10.0, 0.0),
        (9.995, 10.0, 100.0),
    ],
)
def test_is_buyable_matches_exit_tradable_short(accounting, close, up_limit, volume):
    bar = pd.Series({"close": close, "up_limit": up_limit, "volume": volume})
    want = accounting._exit_tradable(bar, side="short")
    got = bool(is_buyable([close], up_limit=[up_limit], volume=[volume])[0])
    assert got == want


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_is_sellable_matches_exit_tradable_long_randomized(accounting, seed):
    rng = np.random.default_rng(seed)
    for _ in range(50):
        down_limit = float(rng.uniform(1.0, 20.0))
        close = float(down_limit * rng.uniform(0.99, 1.01))
        volume = float(rng.choice([0.0, rng.uniform(1.0, 1000.0)]))
        bar = pd.Series({"close": close, "down_limit": down_limit, "volume": volume})
        want = accounting._exit_tradable(bar, side="long")
        got = bool(is_sellable([close], down_limit=[down_limit], volume=[volume])[0])
        assert got == want, (close, down_limit, volume)
