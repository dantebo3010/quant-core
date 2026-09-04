"""Shared type aliases. Internal module; not part of the public API surface
beyond what individual domain modules choose to re-export.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np
import pandas as pd

ArrayLike: TypeAlias = "np.ndarray | pd.Series"
PanelLike: TypeAlias = "pd.DataFrame"
Labels: TypeAlias = "pd.Index | list[str]"

NanPolicy = Literal["propagate", "omit", "raise"]
ZeroVariancePolicy = Literal["nan", "zero", "raise"]
TiesMethod = Literal["average", "min", "max", "first"]
WinsorizeMethod = Literal["quantile", "mad"]
