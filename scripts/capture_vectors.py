"""
Capture the identity vectors the engine's Rust tests check against.

Each vector is an input and what dascore gives for it at the pinned commit:
the JSON text of a string, `hash_array` of an array, `H` of a payload, and
the scalar token of a number. Run it once per dascore pin:

    .venv/bin/python scripts/capture_vectors.py
"""

import json
from pathlib import Path

import numpy as np
from dascore.utils.array import hash_array
from dascore.utils.identity import H

OUT = Path(__file__).parents[1] / "crates/daso3-core/tests/vectors.json"

STRINGS = [
    "",
    "m",
    '"q"',
    "back\\slash",
    "\n\r\t\b\f",
    "\x00\x1f\x7f",
    "°C",
    "µm",
    "😀",
]

ARRAYS = [
    np.array(1.5),
    np.array([], dtype="<f8"),
    np.array([0.1, -2.5, np.nan, np.inf]),
    np.array([0.1, -2.5], dtype=">f8"),
    np.array([1.25, 3.0], dtype="<f4"),
    np.array([-3, 7], dtype="i1"),
    np.array([[1, 2, 3], [4, 5, 6]], dtype="<i2"),
    np.array([2**64 - 1, 0], dtype="<u8"),
    np.array([0, 5, -7], dtype="<M8[ns]"),
    np.array(["NaT", "2020-01-01"], dtype="<M8[s]"),
    np.array([3, 4], dtype="<m8[us]"),
    np.array([True, False]),
    np.array(["a", "bcd", "é"]),
    np.array([1, 2], dtype=">i4"),
]

SCALARS = [
    ("pyint", 1),
    ("pyint", -(2**40)),
    ("pyint", 2**63),
    ("pyfloat", 1.5),
    ("pyfloat", -0.0),
    ("int", np.int8(-3)),
    ("int", np.uint16(65535)),
    ("int", np.int64(2**62)),
    ("float", np.float32(1.1)),
    ("float", np.float64(0.1)),
    ("time", np.datetime64(5, "ns")),
    ("time", np.timedelta64(-2, "ms")),
]

PAYLOADS = [
    ("coord", ["dascore.core.coords.NumericCoord", None, [10], "int64", []]),
    ("coord", ["a", "m", [3, 2], "float64", [["grid", 0, 1, 1, 0, 10]]]),
    ("operation", [2**70, -1, "é", [[], [None]]]),
]


def scalar(kind, value):
    """A number as the Rust test reads it."""
    if kind in ("pyint", "pyfloat"):
        return {"kind": kind, "value": repr(value)}
    if kind == "time":
        unit = np.datetime_data(value.dtype)[0]
        delta = value.dtype.kind == "m"
        return {
            "kind": kind,
            "value": str(value.astype(np.int64)),
            "unit": unit,
            "delta": delta,
        }
    return {"kind": kind, "dtype": value.dtype.str, "value": repr(value.item())}


def main():
    """Write every vector."""
    vectors = {
        "json": [{"text": x, "dumped": json.dumps(x)} for x in STRINGS],
        "arrays": [
            {
                "descr": x.dtype.str,
                "shape": list(x.shape),
                "bytes": np.ascontiguousarray(x).view(np.uint8).tobytes().hex()
                if x.ndim
                else x.reshape(1).view(np.uint8).tobytes().hex(),
                "hash": hash_array(x),
            }
            for x in ARRAYS
        ],
        "scalars": [
            {**scalar(kind, x), "hash": hash_array(np.asarray([x]))}
            for kind, x in SCALARS
        ],
        "payloads": [
            {"domain": d, "payload": p, "id": H(d, p, encoded=True)}
            for d, p in PAYLOADS
        ],
    }
    OUT.write_text(json.dumps(vectors, indent=1) + "\n")


if __name__ == "__main__":
    main()
