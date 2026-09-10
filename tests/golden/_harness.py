"""Golden-value harness: freeze (input digest, output) pairs so numerical
drift is caught by CI rather than discovered months later.
See docs/versioning.md section 5 and docs/migration/technical-spec.md 4.3.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tests.golden import _coverage

_DATA_DIR = Path(__file__).parent / "data"


def _digest(obj: object) -> str:
    if isinstance(obj, (pd.Series, pd.DataFrame)):
        payload = obj.to_json(orient="split", date_format="iso")
    elif isinstance(obj, np.ndarray):
        payload = json.dumps(obj.tolist())
    else:
        payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _to_jsonable(value: object) -> object:
    if isinstance(value, pd.Series):
        return {
            "__type__": "series",
            "index": [str(i) for i in value.index],
            "values": [None if pd.isna(v) else float(v) for v in value.to_numpy()],
        }
    if isinstance(value, pd.DataFrame):
        return {
            "__type__": "dataframe",
            "index": [str(i) for i in value.index],
            "columns": [str(c) for c in value.columns],
            "values": [[None if pd.isna(v) else float(v) for v in row] for row in value.to_numpy()],
        }
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float):
        return None if np.isnan(value) else value
    return value


def _from_jsonable(value: object) -> object:
    if isinstance(value, dict) and value.get("__type__") == "series":
        return pd.Series(
            [np.nan if v is None else v for v in value["values"]], index=value["index"]
        )
    if isinstance(value, dict) and value.get("__type__") == "dataframe":
        return pd.DataFrame(
            [[np.nan if v is None else v for v in row] for row in value["values"]],
            index=value["index"],
            columns=value["columns"],
        )
    return value


def _golden_path(name: str) -> Path:
    return _DATA_DIR / f"{name.replace('.', '/')}.json"


def assert_golden(name: str, inputs: object, value: object, *, rtol: float, atol: float) -> None:
    """Compare ``value`` against the frozen golden result for ``name``.

    If the golden file does not exist, it is created only when
    ``QUANT_CORE_UPDATE_GOLDEN=1`` is set (never in CI). Otherwise a missing
    golden file is a failure -- golden anchors are not implicitly created.
    """
    _coverage.record_anchor(name)
    path = _golden_path(name)
    digest = _digest(inputs)
    update = os.environ.get("QUANT_CORE_UPDATE_GOLDEN") == "1"

    if not path.exists():
        if not update:
            raise AssertionError(
                f"no golden file for {name!r}; run with QUANT_CORE_UPDATE_GOLDEN=1 to create it"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"inputs_digest": digest, "value": _to_jsonable(value)}, indent=2, sort_keys=True
            )
        )
        return

    record = json.loads(path.read_text())
    if record["inputs_digest"] != digest:
        raise AssertionError(
            f"golden inputs for {name!r} have changed (digest {digest} != "
            f"{record['inputs_digest']}); regenerate with QUANT_CORE_UPDATE_GOLDEN=1 "
            "and record the change in CHANGELOG.md as a numerical-semantics change"
        )

    expected = _from_jsonable(record["value"])
    if update:
        path.write_text(
            json.dumps(
                {"inputs_digest": digest, "value": _to_jsonable(value)}, indent=2, sort_keys=True
            )
        )
        return

    # Golden anchors freeze *numerical values*, not index/dtype metadata --
    # JSON round-tripping loses e.g. DatetimeIndex dtype, and that loss is
    # not itself a numerical-semantics change worth failing CI over.
    if isinstance(value, pd.Series) and isinstance(expected, pd.Series):
        assert len(value) == len(expected), "golden length mismatch"
        np.testing.assert_allclose(
            value.to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    elif isinstance(value, pd.DataFrame) and isinstance(expected, pd.DataFrame):
        assert value.shape == expected.shape, "golden shape mismatch"
        np.testing.assert_allclose(
            value.to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    else:
        np.testing.assert_allclose(
            np.asarray(value, dtype=float),
            np.asarray(expected, dtype=float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
