"""quant_core: quantitative computing components and a thin runtime kernel.

Importing this package must not pull in optional oracle dependencies
(scipy, statsmodels, TA-Lib) -- see docs/versioning.md and
docs/migration/technical-spec.md section 2.

Stability note: every public function has an explicit convention and a
golden numerical anchor (docs/versioning.md), but four submodules --
:mod:`quant_core.signals`, :mod:`quant_core.accounting`,
:mod:`quant_core.market_rules`, and :mod:`quant_core.backtest` -- were
admitted as a documented exception to this project's usual two-real-
consumer bar for semantic conventions (see each module's own docstring,
docs/roadmap.md, and CHANGELOG.md's Batch 18 entry). Their tie-break/NaN/
conflict conventions are recorded but not yet cross-checked against a
second independent real consumer, so treat them as more likely to gain a
documented, versioned convention change than the rest of the package.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"
