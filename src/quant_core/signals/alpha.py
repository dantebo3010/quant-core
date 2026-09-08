"""Combining multiple :class:`~quant_core._results.AlphaOutput` predictions
(same symbol, same point in time) into one score.
"""

from __future__ import annotations

from quant_core._results import AlphaOutput


def combine_alpha_outputs(outputs: list[AlphaOutput]) -> float:
    """Confidence-weighted average of ``score * direction`` across
    ``outputs``: ``sum(confidence_i * score_i * direction_i) / sum(confidence_i)``.

    An output with ``confidence == 0`` contributes nothing (excluded from
    both the numerator and denominator, not just zero-weighted -- avoids
    it silently diluting the average toward zero). ``0.0`` if every
    output has zero confidence or ``outputs`` is empty.

    Raises
    ------
    ValueError
        If any ``confidence`` is outside ``[0, 1]``.
    """
    if not outputs:
        return 0.0
    for output in outputs:
        if not 0.0 <= output.confidence <= 1.0:
            raise ValueError(
                f"combine_alpha_outputs: confidence must be in [0, 1], got {output.confidence}"
            )

    weighted_sum = sum(o.confidence * o.score * o.direction for o in outputs if o.confidence > 0.0)
    total_confidence = sum(o.confidence for o in outputs if o.confidence > 0.0)
    if total_confidence == 0.0:
        return 0.0
    return weighted_sum / total_confidence
