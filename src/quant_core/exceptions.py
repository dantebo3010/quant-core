"""Shared exception types for quant_core.

Plain, explicit exceptions instead of returning empty/zero results that mask
errors. See docs/api-design.md section 4.
"""

from __future__ import annotations


class QuantCoreError(Exception):
    """Base class for all quant_core exceptions."""


class AlignmentError(QuantCoreError):
    """Axes or indices cannot be safely aligned."""


class InsufficientData(QuantCoreError):
    """Not enough valid samples to compute a result."""


class NumericalError(QuantCoreError):
    """A numerical routine failed to converge or produced non-finite values."""


class InfeasibleError(QuantCoreError):
    """Portfolio constraints admit no feasible solution."""
