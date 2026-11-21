"""daso3's coordinates, with dascore's API."""

import math
from collections.abc import Sized

import dascore.core.coords as dcc
import numpy as np
from dascore.exceptions import CoordError
from dascore.utils.display import RichRepr

from daso3 import _engine
from daso3.core import _edge, _view


class NumericCoord(RichRepr):
    """dascore's NumericCoord, held by the engine."""

    __slots__ = ("_e",)

    @classmethod
    def from_labels(cls, values, units=None):
        """Build a coordinate holding these labels exactly, as one stored run."""
        values = np.asarray(values)
        return _edge.wrap(_engine.coord_from_labels(values, _edge.units(units)))

    @property
    def values(self):
        """Return the labels of the coordinate as an array."""
        return self._e.values

    @property
    def data(self):
        """The coordinate's values; an alias of `values`."""
        return self._e.values

    @property
    def units(self):
        """The units, as a quantity."""
        return _edge.quantity(self._e.unit_str)

    @property
    def unit_str(self):
        """Return a unit string, or None for a coord carrying no units."""
        return self._e.unit_str

    @property
    def step(self):
        """The step of one grid, or a blank's stated step."""
        return self._e.step

    @property
    def dtype(self):
        """The labels' dtype."""
        return self._e.dtype

    @property
    def shape(self):
        """The labels' shape."""
        return self._e.shape

    @property
    def ndim(self):
        """Return the number of dimensions."""
        return len(self._e.shape)

    @property
    def size(self):
        """Return the size of the coordinate data."""
        return math.prod(self._e.shape)

    @property
    def evenly_sampled(self):
        """Whether the coordinate is one grid."""
        return self._e.evenly_sampled

    @property
    def sorted(self):
        """Returns True if the labels ascend."""
        return self._e.sorted

    @property
    def reverse_sorted(self):
        """Returns True if the labels descend."""
        return self._e.reverse_sorted

    @property
    def degenerate(self):
        """Return True if the coord is degenerate."""
        return self._e.degenerate

    @property
    def step_exact(self):
        """The exact spacing in coordinate units (seconds for time), or None."""
        return self._e.step_exact

    @property
    def runs_count(self):
        """How many runs the coordinate holds."""
        return self._e.runs_count

    @property
    def segments(self):
        """Each run as a coordinate of its own, in order."""
        return tuple(_edge.wrap(x) for x in self._e.segments())

    @property
    def data_id(self):
        """Return the id of the values this coordinate holds."""
        return self._e.data_id

    def min(self):
        """Return min value."""
        return self._e.min()

    def max(self):
        """Return max value."""
        return self._e.max()

    def change_length(self, length):
        """Adjust the length of the coordinate by changing the end value."""
        return _edge.public(self._e.change_length(length), self)

    def __getitem__(self, item):
        return _edge.public(self._e.getitem(item), self)

    def index(self, indexer, axis=None):
        """Index the coordinate; a slice keeps the runs, as ``coord[slice]`` does."""
        if isinstance(indexer, slice) and not axis:
            return self[indexer]
        if axis:
            assert self.ndim >= axis + 1
            fill = slice(None, None)
            indexer = tuple(fill if i != axis else indexer for i in range(self.ndim))
        out = self[indexer]
        if isinstance(out, NumericCoord):
            if out.ndim:
                return out
            out = out.values[()]
        return get_coord(data=out, units=self.units)

    def select(self, args, relative=False, samples=False):
        """Apply select, return selected coords and index for selecting data."""
        out, indexer = self._e.select(args, relative, samples)
        return _edge.public(out, self), indexer

    def order(self, array, relative=False, samples=False):
        """Order coordinate according to array values or samples."""
        out, indexer = self._e.order(array, relative, samples)
        return _edge.public(out, self), indexer

    def empty(self, axes=None):
        """Empty out the coordinate."""
        axes = None if axes is None else list(np.atleast_1d(axes))
        return _edge.wrap(self._e.empty(axes))

    def _get_index_values(self, indices):
        return self._e.index_values(np.atleast_1d(indices).tolist())

    def __len__(self):
        return len(self._e)

    def __array__(self, dtype=None, copy=None):
        return self.values

    def __hash__(self):
        msg = "Coordinates are not hashable; use `data_id` for stable IDs."
        raise TypeError(msg)

    def __rich__(self):
        return _view.to_dascore(self).__rich__()

    def __reduce__(self):
        return _view.rebuild, _view.state(self)

    # the dascore view, which dascore's processing reads

    @property
    def runs(self):
        """The runs, as dascore's Grid, Labels and Blank."""
        return _view.runs(self)

    @property
    def sources(self):
        """The arrays the stored runs window, keyed by id."""
        return self._e.sources()

    @property
    def _grid(self):
        return _view.runs(self)[0] if self._e.evenly_sampled else None

    @property
    def _partial(self):
        return self._e.partial

    def _with_runs(self, runs, dtype=None):
        tuples = _view.run_tuples(runs)
        return _edge.wrap(self._e.with_runs(tuples, self._e.sources(), dtype))

    def _identity(self):
        return "coord", self._e.data_id

    def model_dump(self, **kwargs):
        """The coordinate's fields, in dascore's layout."""
        return _view.to_dascore(self).model_dump(**kwargs)


def get_coord(
    *,
    data=None,
    values=None,
    start=None,
    min=None,
    stop=None,
    max=None,
    step=None,
    units=None,
    shape=None,
    dtype=None,
    segments=None,
    runs=None,
    sources=None,
    snap=None,
):
    """Return a coordinate from provided inputs."""
    if runs is not None:
        tuples, given = _view.run_tuples(runs), dict(sources or {})
        out = _engine.coord_from_runs(
            tuples, given, _edge.dtype(dtype), _edge.units(units), step
        )
        return _edge.wrap(out)
    if data is not None and values is not None:
        raise CoordError("Cannot specify both data and values. Use only data.")
    data = values if data is None else data
    if shape is not None and not isinstance(shape, Sized):
        shape = (shape,)
    if data is None and shape is not None:
        out = _engine.coord_from_shape(
            shape, start, stop, step, _edge.units(units), _edge.dtype(dtype)
        )
        return _edge.wrap(out)
    start = min if start is None else start
    stop = max if stop is None else stop
    if data is None:
        if start is None or stop is None or step is None:
            msg = "When data is not defined, start, stop, and step must be."
            raise CoordError(msg)
        return _edge.wrap(
            _engine.coord_from_range(start, stop, step, _edge.units(units))
        )
    return _edge.from_data(data, start, stop, step, units, dtype, snap)


_edge.adopt_docs(NumericCoord, dcc.NumericCoord)
get_coord.__doc__ = dcc.get_coord.__doc__
