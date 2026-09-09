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

# A single-symbol series, or a wide (date x symbol) panel of the same
# quantity. quant_core.indicators functions that accept ``Panel`` do so with
# column-independent semantics: f(panel)[col] == f(panel[col]) for every
# column (docs/migration/factor-core-plan.md, decision D1). Not every
# function in the package accepts both shapes -- only ones annotated with
# this alias do.
Panel: TypeAlias = "pd.Series | pd.DataFrame"

NanPolicy = Literal["propagate", "omit", "raise"]
ZeroVariancePolicy = Literal["nan", "zero", "raise"]
# Same three-way shape as ZeroVariancePolicy (nan/zero/raise), named for
# its own use site instead of overloading the variance-specific name onto
# an unrelated denominator-is-zero decision (quant_core.factors.construction
# .value_ratio).
ZeroDenominatorPolicy = Literal["nan", "zero", "raise"]
TiesMethod = Literal["average", "min", "max", "first"]
WinsorizeMethod = Literal["quantile", "mad"]
