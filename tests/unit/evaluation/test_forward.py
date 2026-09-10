import pandas as pd
import pytest

from quant_core.evaluation import forward_returns


def test_forward_returns_respects_entry_shift() -> None:
    prices = pd.Series([100.0, 110.0, 121.0, 133.1], index=pd.RangeIndex(4))
    result = forward_returns(prices, periods=1)
    assert result.iloc[0] == pytest.approx(0.1)
    assert result.iloc[1] == pytest.approx(0.1)
    assert pd.isna(result.iloc[-1])


def test_forward_returns_supports_wide_panels() -> None:
    prices = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [2.0, 2.0, 1.0]})
    result = forward_returns(prices, periods=1, entry_shift=0)
    assert result.loc[0, "a"] == pytest.approx(1.0)
    assert result.loc[0, "b"] == pytest.approx(0.0)


def test_forward_returns_rejects_invalid_horizon() -> None:
    with pytest.raises(ValueError):
        forward_returns(pd.Series([1.0, 2.0]), periods=0)


@pytest.mark.parametrize("periods", [-1, 1.5, float("nan")])
def test_forward_returns_rejects_non_positive_integer_periods(periods) -> None:
    with pytest.raises((ValueError, TypeError)):
        forward_returns(pd.Series([1.0, 2.0, 3.0]), periods=periods)
