"""
The dascore view of daso3 coordinates, and conversion from dascore's.

dascore's processing reads coordinates through their runs, sources and
dump, so a daso3 coordinate states them in dascore's own classes.
"""

import dataclasses
from collections.abc import Mapping

import dascore.core.coords as dcc
import numpy as np

from daso3 import _engine
from daso3.core import _edge

_TAGS = {dcc.Grid: "grid", dcc.Labels: "labels", dcc.Blank: "blank"}
_CLASSES = {tag: cls for cls, tag in _TAGS.items()}


def runs(coord) -> tuple:
    """The runs as dascore's Grid, Labels and Blank."""
    return tuple(_CLASSES[tag](*fields) for tag, *fields in coord._e.runs())


def run_tuples(given) -> list:
    """Runs (dascore's, their dumps, or arrays to store) as engine tuples."""
    out = []
    for run in [given] if isinstance(given, np.ndarray | Mapping) else given:
        if isinstance(run, np.ndarray):
            out.append(("array", run))
            continue
        if isinstance(run, Mapping):
            kind = (
                dcc.Labels if "id" in run else dcc.Blank if "shape" in run else dcc.Grid
            )
            run = kind(**run)
        out.append((_TAGS[type(run)], *dataclasses.astuple(run)))
    return out


def to_dascore(coord):
    """The dascore coordinate holding the same runs, sources trusted."""
    e = coord._e
    return dcc.NumericCoord(
        runs=runs(coord),
        sources=e.sources(),
        dtype=e.dtype,
        units=e.unit_str,
        step=e.step,
    )


def from_dascore(coord):
    """The daso3 coordinate of a dascore one, its labels borrowed."""
    out = _engine.coord_new(
        run_tuples(coord.runs),
        dict(coord.sources),
        coord.dtype,
        coord.unit_str,
        coord.step,
    )
    return _edge.wrap(out)


def state(coord) -> tuple:
    """What a coordinate is rebuilt from: its runs, sources, dtype, units and step."""
    e = coord._e
    return e.runs(), e.sources(), e.dtype, e.unit_str, e.step


def rebuild(runs, sources, dtype, units, step):
    """A coordinate from its state, exactly as it was."""
    return _edge.wrap(_engine.coord_new(runs, sources, dtype, units, step))
