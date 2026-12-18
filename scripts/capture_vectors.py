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
from dascore.core.coords import Grid
from dascore.utils.array import hash_array
from dascore.utils.identity import H

OUT = Path(__file__).parents[1] / "crates/dasrust-core/tests/vectors.json"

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


def number(value):
    """Any number as the Rust test reads it."""
    if isinstance(value, bool | np.bool_):
        raise TypeError("no boolean vectors")
    # numpy first: np.float64 is a Python float too
    if isinstance(value, np.datetime64 | np.timedelta64):
        return scalar("time", value)
    if isinstance(value, np.generic):
        return scalar("int" if isinstance(value, np.integer) else "float", value)
    return scalar("pyint" if isinstance(value, int) else "pyfloat", value)


def array(values):
    """An array as the Rust test reads it."""
    values = np.ascontiguousarray(values)
    return {"descr": values.dtype.str, "bytes": values.view(np.uint8).tobytes().hex()}


def grid(run):
    """A Grid's fields."""
    return {
        "origin": number(run.origin),
        "step_num": number(run.step_num),
        "step_den": run.step_den,
        "count": run.count,
        "k0": run.k0,
        "phase": run.phase,
        "parent_count": run.parent_count,
        "stride": run.stride,
    }


INDICES = np.array([-2, -1, 0, 1, 3, 5, 9, 10, 11], dtype=np.int64)
# (grid, labels dtype, slices to take as (first, stride, count) chains)
GRIDS = [
    (Grid(0.0, 0.1, 0, 11), "f8", [(3, 2, 4), (1, 1, 2)]),
    (Grid(0, np.float32(0.1), 0, 7), "f4", [(1, 3, 2)]),
    (Grid(np.float32(1.5), np.float32(0.3), 0, 9), "f4", [(2, 1, 5)]),
    (Grid(0, 1, 0, 10), "i8", [(1, 2, 4)]),
    (Grid(np.int8(3), np.float32(0.5), 0, 5), "f4", [(0, 2, 3)]),
    (Grid(np.datetime64(0, "s"), np.timedelta64(5, "ms"), 0, 3), "M8[ms]", [(1, 1, 2)]),
    (Grid(1e9, 1e-3, 0, 1001), "f8", [(500, 3, 100)]),
    (Grid(0.0, 0.0, 0, 5), "f8", [(1, 1, 3)]),
    (Grid(0.1, 0.1, 0, 100), "f8", [(3, 7, 10), (2, 2, 3)]),
    (Grid(0.0, 0.5, 0, 100), "f8", [(10, 2, 5)]),
    (Grid(-3.25, -0.75, 0, 12), "f8", [(11, -1, 12)]),
    (Grid(0, 1953125, 2, 11, phase=1), "i8", [(1, 3, 3)]),
    (Grid(1_600_000_000_000_000_000, 1953125, 2, 11, phase=1), "M8[ns]", [(4, 2, 3)]),
    (Grid(0, 1500, 1, 12), "M8[us]", [(1, 1, 5)]),
    (Grid(100, -7, 3, 8, phase=2), "i8", [(7, -1, 8)]),
    (Grid(5, 3, 1, 6), "i4", [(2, 1, 2)]),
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


def slices(run, chain):
    """Each slice of a chain of slices, applied in turn."""
    out = []
    for first, stride, count in chain:
        run = run.sliced(first, stride, count)
        out.append({"args": [first, stride, count], "grid": grid(run)})
    return out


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
        "grids": [
            {
                "grid": grid(run),
                "dtype": np.dtype(dtype).str,
                "indices": INDICES.tolist(),
                "labels": array(run.labels(INDICES, np.dtype(dtype))),
                "step": number(run.step(np.dtype(dtype))),
                "resized": grid(run.resized(4, np.dtype(dtype))),
                "slices": slices(run, chain),
            }
            for run, dtype, chain in GRIDS
        ],
        "payloads": [
            {"domain": d, "payload": p, "id": H(d, p, encoded=True)}
            for d, p in PAYLOADS
        ],
    }
    OUT.write_text(json.dumps(vectors, indent=1) + "\n")


if __name__ == "__main__":
    main()
