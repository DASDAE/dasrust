"""The ledger's rows: each times one call against dascore and against daso3."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


def _nothing(dc):
    """No setup."""


@dataclass(frozen=True)
class Row:
    """One measured call: `setup(dc)` builds its input, `call(dc, input)` is timed."""

    name: str
    call: Callable[[Any, Any], Any]
    setup: Callable[[Any], Any] = _nothing


def _grid(dc):
    """One million float64 labels on a grid."""
    return np.arange(1_000_000) * 0.25


def _labels(dc):
    """One million sorted labels on no grid."""
    rng = np.random.default_rng(0)
    return np.cumsum(rng.random(1_000_000) + 0.5)


def _float32_labels(dc):
    """One million sorted float32 labels on no grid."""
    rng = np.random.default_rng(0)
    return np.cumsum(rng.random(1_000_000) + 0.5).astype(np.float32)


def _grid_coord(dc):
    return dc.core.get_coord(start=0.0, stop=250_000.0, step=0.25)


def _grid_pair(dc):
    """Two exact grids of 10^7 samples, half overlapping."""
    one = dc.core.get_coord(start=0, stop=10_000_000, step=1)
    return one, dc.core.get_coord(start=5_000_000, stop=15_000_000, step=1)


ROWS = (
    Row("get_example_patch", call=lambda dc, _: dc.get_example_patch()),
    Row(
        "get_coord(data=1e6 float64 grid)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_grid,
    ),
    Row(
        "get_coord(data=1e6 labels)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_labels,
    ),
    Row(
        "get_coord(data=1e6 float32 labels)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_float32_labels,
    ),
    Row(
        "select on a 1e6 grid",
        call=lambda dc, coord: coord.select((1000.0, 200_000.0)),
        setup=_grid_coord,
    ),
    Row(
        "align_to of two 1e7 exact grids",
        call=lambda dc, pair: pair[0].align_to(pair[1]),
        setup=_grid_pair,
    ),
    Row(
        "1e6 grid values",
        call=lambda dc, coord: coord.update(min=1.0).values,
        setup=_grid_coord,
    ),
)
