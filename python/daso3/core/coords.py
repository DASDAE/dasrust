"""daso3's coordinates, with dascore's API."""

import math
import re
from collections.abc import Mapping, Sized
from fractions import Fraction

import dascore.core.coords as dcc
import numpy as np
from dascore.constants import _AGG_FUNCS
from dascore.exceptions import CoordError, ParameterError
from dascore.units import get_factor_and_unit, units_match
from dascore.utils.display import RichRepr
from dascore.utils.misc import all_close
from dascore.utils.time import dtype_time_like, is_timedelta64, to_timedelta64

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
        return _edge.taken(self, self._e.getitem(item, _edge.max_index_runs()), item)

    def index(self, indexer, axis=None):
        """Index the coordinate; a slice keeps the runs, as ``coord[slice]`` does."""
        if isinstance(indexer, slice) and not axis:
            return self[indexer]
        if axis:
            assert self.ndim >= axis + 1
            fill = slice(None, None)
            indexer = tuple(fill if i != axis else indexer for i in range(self.ndim))
        out = self[indexer]
        if isinstance(out, NumericCoord | CoordString):
            if out.ndim:
                return out
            out = out.values[()]
        return get_coord(data=out, units=self.units)

    def select(self, args, relative=False, samples=False):
        """Apply select, return selected coords and index for selecting data."""
        query = _edge.selection(self, args, relative, samples)
        limit = _edge.max_index_runs()
        out, indexer = self._e.select(query, relative, samples, limit)
        return _edge.taken(self, out, indexer), indexer

    def order(self, array, relative=False, samples=False):
        """Order coordinate according to array values or samples."""
        array = _edge.order_values(self, array, relative, samples)
        limit = _edge.max_index_runs()
        out, indexer = self._e.order(array, relative, samples, limit)
        return _edge.taken(self, out, indexer), indexer

    def empty(self, axes=None):
        """Empty out the coordinate."""
        axes = None if axes is None else list(np.atleast_1d(axes))
        return _edge.wrap(self._e.empty(axes))

    def update(self, **kwargs):
        """Update parts of the coordinate."""
        if self._partial:
            return self.new(**kwargs)
        info = {"units": self.unit_str, "step": self.step, "shape": self.shape}
        fields = {k: v for k, v in kwargs.items() if not all_close(v, info.get(k))}
        units = fields.pop("units", None)
        fields.pop("dtype", None)
        out = self
        if fields:
            values = fields.pop("values", None)
            out = out.update_limits(**fields)
            if values is not None:
                out = get_coord(
                    data=values, units=self.units if units is None else units
                )
        return out if units is None else out.convert_units(units)

    def update_limits(self, min=None, max=None, step=None, **kwargs):
        """Update the limits or sampling of the coordinates."""
        if self._partial:
            return self.new(**({} if step is None else {"step": step}), **kwargs)
        min, max = (_edge.compatible(self, x) for x in (min, max))
        if step is not None and dtype_time_like(self.dtype):
            step = step if isinstance(step, Fraction | tuple) else to_timedelta64(step)
        out = _edge.public(self._e.update_limits(min, max, step), self)
        return out.new(**kwargs) if kwargs else out

    def new(self, **kwargs):
        """Update coordinate; the runs are kept unless the labels change."""
        units = kwargs.get("units", self.units)
        if "data" in kwargs or "values" in kwargs:
            data = kwargs.get("data", kwargs.get("values"))
            return get_coord(data=data, units=units, step=kwargs.get("step"))
        if "segments" in kwargs:
            return get_coord(segments=kwargs["segments"], units=units)
        if kwargs.get("dtype") is not None and np.dtype(kwargs["dtype"]) == self.dtype:
            kwargs = {k: v for k, v in kwargs.items() if k != "dtype"}
        if not kwargs:
            return self
        if set(kwargs) <= {"units"}:
            return self.set_units(kwargs["units"])
        info = {"units": self.units}
        if self._partial:
            _, _, start, stop = self._e.runs()[0]
            info.update(shape=self.shape, dtype=self.dtype, start=start, stop=stop)
            return get_coord(**{**info, "step": self.step, **kwargs})
        if not self.evenly_sampled:
            return get_coord(**{**info, "data": self.values, **kwargs})
        info["start"], info["stop"] = self._e.grid_ends()
        info["step"] = self.step
        if "stop" not in kwargs and "step" not in kwargs:
            info["shape"] = self.shape
        terms = self._e.grid_terms()
        if terms is None or "step" in kwargs:
            return get_coord(**{**info, **kwargs})
        spec = {**info, **kwargs}
        spec.pop("dtype", None)
        kind = self.dtype if dtype_time_like(self.dtype) else None
        return _edge.grid_coord(terms, kind, **spec)

    def _shifted(self, delta):
        return _edge.public(self._e.shifted(delta), self)

    def snap(self, step=None, max_shift=None, warn=False):
        """Snap the coordinates to evenly sampled grid points."""
        if (
            step is not None
            and dtype_time_like(self.dtype)
            and not is_timedelta64(step)
        ):
            step = to_timedelta64(step)
        return _edge.public(self._e.snap(step, max_shift, warn), self)

    def sort(self, reverse=False):
        """Sort the contents of the coord. Return new coord and slice for sorting."""
        if self._partial:
            return self, slice(None)
        if direction := self._e.direction:
            if (direction < 0) == reverse:
                return self, slice(None)
            return self[::-1], slice(None, None, -1)
        argsort = np.argsort(self.values)[:: -1 if reverse else 1]
        return get_coord(data=self.values[argsort], units=self.units), argsort

    def align_to(self, other):
        """Align the coordinate to another coordinate."""
        if self == other:
            return self, other, slice(None), slice(None)
        if self.ndim != 1:
            raise CoordError("can only align 1D coords.")
        if self._partial or other._partial:
            if not ({len(self), len(other)} & {1} or len(self) == len(other)):
                msg = (
                    "Non coordinates must be the same length as coordinate "
                    "or length 1 for broadcasting to work."
                )
                raise CoordError(msg)
            return self, other, slice(None), slice(None)
        common = self._e.intersect(_edge.engine_of(other))
        (one, first), (two, second) = self.order(common), other.order(common)
        return one, two, first, second

    def reduce_coord(self, dim_reduce="empty"):
        """Get a reduced coordinate."""
        if dim_reduce == "empty":
            if len(self) == 1:
                return self
            return get_coord(shape=(1,), units=self.units, dtype=self.dtype)
        if dim_reduce == "squeeze":
            return None
        func = dim_reduce if callable(dim_reduce) else _AGG_FUNCS.get(dim_reduce)
        if func is None:
            raise ParameterError(
                "dim_reduce must be 'empty', 'squeeze' or valid aggregator."
            )
        data = self.values
        if dtype_time_like(data):
            result = dcc._reduce_time_like(func, data)
        else:
            result = func(data)
        return self.update(values=np.atleast_1d(result))

    def set_units(self, units):
        """Set new units on coordinates."""
        if units_match(self.units, units):
            return self
        return _edge.wrap(self._e.with_units(_edge.units(units)))

    def convert_units(self, units):
        """Convert from one unit to another. Set units if None are set."""
        if units_match(self.units, units) or dtype_time_like(self.dtype):
            return self
        if self.units is None:
            return self.set_units(units)
        pieces = [
            _edge.converted(piece, units, self.units) for piece in self._e.unit_plan()
        ]
        step = (
            None
            if self.step is None
            else _edge.converted_step(self.step, units, self.units)
        )
        return _edge.wrap(self._e.unit_rebuild(pieces, _edge.units(units), step))

    def simplify_units(self):
        """Simplify the coordinate units."""
        _, unit = get_factor_and_unit(self.units, simplify=True)
        return self.convert_units(unit)

    def coord_range(self, extend=True):
        """Return a scalar value for the coordinate range."""
        return self._e.coord_range(extend)

    def get_sample_count(self, value, samples=False, enforce_lt_coord=False):
        """Return the number of samples represented by a value."""
        given = value if samples else _edge.bound(self, value, True)
        return self._e.sample_count(given, value, samples, enforce_lt_coord)

    def get_next_index(
        self, value, samples=False, allow_out_of_bounds=False, relative=False
    ):
        """Get the index a value would have in a coordinate."""
        query = _edge.next_values(self, value, samples, relative)
        out = self._e.next_index(query, samples, allow_out_of_bounds, relative)
        return out if isinstance(value, Sized) else out[0]

    def approx_equal(self, other):
        """Return True if the coordinates are approximately equal."""
        return self is other or self._e.approx_equal(_edge.engine_of(other))

    def get_discontinuities(self, kind="all", tolerance=None):
        """Return a dataframe describing discontinuities in the coordinate."""
        if kind not in ("all", "gaps"):
            raise ParameterError(f"kind must be 'all' or 'gaps', got {kind!r}")
        tolerance = dcc.BaseCoord._gap_tolerance(self, tolerance)
        return dcc._discontinuity_frame(self._e.seams(), kind, tolerance)

    def to_summary(self, dims=()):
        """Get the summary info about the coord."""
        return _edge.summary(self, dims)

    def __eq__(self, other):
        if isinstance(other, NumericCoord | dcc.NumericCoord):
            return self._e.equals(_edge.engine_of(other))
        if isinstance(other, Mapping | dcc.BaseCoord):
            return False
        return NotImplemented

    def __hash__(self):
        msg = "Coordinates are not hashable; use `data_id` for stable IDs."
        raise TypeError(msg)

    def _get_index_values(self, indices):
        return self._e.index_values(np.atleast_1d(indices).tolist())

    def __len__(self):
        return len(self._e)

    def __array__(self, dtype=None, copy=None):
        return self.values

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


def _refuse(operation):
    """The error string coordinates raise for numeric operations."""
    raise CoordError(f"String coordinates do not support {operation}.")


class CoordString(RichRepr):
    """dascore's CoordString, held by the engine."""

    __slots__ = ("_e",)
    units = unit_str = step = step_exact = _grid = None
    evenly_sampled = _partial = False

    values = property(lambda self: self._e.values, doc="The labels.")
    data = values
    shape = property(lambda self: self._e.shape, doc="The labels' shape.")
    dtype = property(lambda self: self._e.dtype, doc="The labels' dtype.")
    ndim = property(lambda self: len(self._e.shape), doc="The number of dimensions.")
    size = property(lambda self: math.prod(self._e.shape), doc="The number of labels.")
    data_id = property(lambda self: self._e.data_id, doc="The id of the labels.")
    sorted = property(lambda self: self._e.sorted, doc="Labels nondecreasing.")
    reverse_sorted = property(lambda self: self._e.reverse_sorted, doc="Nonincreasing.")
    degenerate = property(
        lambda self: not self.shape or np.prod(self.shape) == 0, doc="Empty or 0-d."
    )

    # dascore's generic paths, which read only this public surface
    order = dcc.BaseCoord.order
    _order_by_value_array = dcc.BaseCoord._order_by_value_array
    _order_by_sample_array = dcc.BaseCoord._order_by_sample_array
    _get_value_index = dcc.BaseCoord._get_value_index
    _select_by_array = dcc.BaseCoord._select_by_array
    _select_by_samples = dcc.BaseCoord._select_by_samples
    _select_by_sample_array = dcc.BaseCoord._select_by_sample_array
    get_sample_count = dcc.BaseCoord.get_sample_count
    get_next_index = dcc.BaseCoord.get_next_index
    get_discontinuities = dcc.BaseCoord.get_discontinuities
    _gap_tolerance = dcc.BaseCoord._gap_tolerance
    approx_equal = dcc.BaseCoord.approx_equal
    to_summary = dcc.BaseCoord.to_summary
    _summary_fields = dcc.BaseCoord._summary_fields
    _summary_update = dcc.BaseCoord._summary_update
    _get_compatible_value = dcc.CoordString._get_compatible_value
    index = NumericCoord.index
    reduce_coord = NumericCoord.reduce_coord
    align_to = dcc.BaseCoord.align_to

    def min(self):
        """Return lexicographic minimum."""
        return self._e.min()

    def max(self):
        """Return lexicographic maximum."""
        return self._e.max()

    def __len__(self):
        return self._e.shape[0]

    def __getitem__(self, item):
        out = self.values[item]
        if np.ndim(out) == 0:
            return out
        return _edge.wrap_text(np.asarray(out, dtype=self.dtype))

    def _select_by_value_array(self, array):
        mask = self._e.isin([str(x) for x in np.asarray(array).ravel()])
        return self[mask], mask

    def _seams(self):
        return []

    def _get_index(self, value, forward=True):
        raise CoordError("CoordString does not support indexing by value.")

    def select(self, args, relative=False, samples=False):
        """Select by exact values, wildcard patterns, regexes, samples, or masks."""
        if relative:
            _refuse("relative selection")
        if args is None:
            return self, slice(None)
        if isinstance(args, np.ndarray):
            return self._select_by_array(args, samples=samples)
        if samples:
            return self._select_by_samples(args)
        if isinstance(args, slice | tuple):
            _refuse("range selection")
        if isinstance(args, re.Pattern):
            mask = np.array([bool(args.search(value)) for value in self.values])
            return self._select_by_value_array(self.values[mask])
        if isinstance(args, str) and any(char in args for char in "*?["):
            # a list of bools, as dascore builds it: no labels make a float array
            mask = np.array(self._e.glob(args).tolist())
            return self._select_by_value_array(self.values[mask])
        return self._select_by_value_array(np.asarray([args]))

    def sort(self, reverse=False):
        """Sort values lexicographically."""
        inds = np.argsort(self.values)
        inds = inds[::-1] if reverse else inds
        return self[inds], inds

    def coord_range(self, extend=True):
        """String coordinates do not support range calculations."""
        _refuse("range operations")

    def update_limits(self, min=None, max=None, step=None, **kwargs):
        """Reject numeric limit updates on string coords."""
        if any(x is not None for x in (min, max, step)) or set(kwargs) - {"data"}:
            _refuse("limit updates")
        return self

    def convert_units(self, units):
        """String coordinates cannot be converted between units."""
        if units_match(None, units):
            return self
        _refuse("unit conversion")

    set_units = convert_units

    def simplify_units(self):
        """Simplify the coordinate units."""
        return self.convert_units(get_factor_and_unit(None, simplify=True)[1])

    def snap(self, step=None, max_shift=None, warn=False):
        """String coordinates have no grid to snap to."""
        return self

    def change_length(self, length):
        """Not implemented for string coordinates."""
        msg = "Coordinate type <class 'dascore.core.coords.CoordString'> does not "
        raise NotImplementedError(msg + "implement change_length")

    def update(self, **kwargs):
        """Update parts of the coordinate."""
        info = {"shape": self.shape, "dtype": self.dtype, "values": self.values}
        fields = {k: v for k, v in kwargs.items() if not all_close(v, info.get(k))}
        units = fields.pop("units", None)
        fields.pop("dtype", None)
        out = self
        if fields:
            values = fields.pop("values", None)
            out = out.update_limits(**fields)
            if values is not None:
                out = get_coord(data=values, units=None)
        return out if units is None else out.convert_units(units)

    def new(self, **kwargs):
        """Update coordinate."""
        info = {"shape": self.shape, "dtype": self.dtype, "values": self.values}
        if "values" in kwargs:
            info.pop("shape")
        return get_coord(**{**info, **kwargs})

    def empty(self, axes=None):
        """Empty out the coordinate."""
        return get_coord(data=np.empty(_edge.emptied(self, axes), dtype=self.dtype))

    def __eq__(self, other):
        if not isinstance(other, CoordString | dcc.CoordString):
            return (
                False if isinstance(other, NumericCoord | Mapping) else NotImplemented
            )
        return self.dtype == other.dtype and np.array_equal(self.values, other.values)

    def __hash__(self):
        msg = "Coordinates are not hashable; use `data_id` for stable IDs."
        raise TypeError(msg)

    def __array__(self, dtype=None, copy=None):
        return self.values

    def __rich__(self):
        return dcc.CoordString(values=self.values).__rich__()

    def __reduce__(self):
        return _edge.wrap_text, (self.values,)

    def _identity(self):
        return "coord", self._e.data_id

    def model_dump(self, **kwargs):
        """The coordinate's fields, in dascore's layout."""
        return dcc.CoordString(values=self.values).model_dump(**kwargs)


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
    if segments is not None:
        if any(x is not None for x in (data, values, start, min, stop, max)):
            msg = "segments cannot be combined with other coordinate value inputs."
            raise CoordError(msg)
        out = concat_coords(*segments, units=units)
        steps = {abs(x.step) for x in out.segments if not dcc._is_null(x.step)}
        if step is not None and not dcc._is_null(step) and steps - {abs(step)}:
            raise CoordError(f"step {step} contradicts the segments' steps {steps}.")
        return out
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


def concat_coords(*coords, units=None):
    """Concatenate monotonic coordinates into a single coordinate."""
    flat = []
    for coord in coords:
        if isinstance(coord, Mapping):
            coord = get_coord(**coord)
        if not isinstance(coord, NumericCoord | CoordString | dcc.BaseCoord):
            raise CoordError(f"concat_coords requires coordinates, got {type(coord)}.")
        if coord.degenerate:
            continue
        if not isinstance(coord, NumericCoord | dcc.NumericCoord):
            msg = (
                "concat_coords only supports numeric, monotonic coordinates, "
                f"got {_edge.dascore_type(coord)}."
            )
            raise CoordError(msg)
        coord = get_coord(data=coord)
        flat.append(coord.set_units(units) if units is not None else coord)
    return _edge.wrap(_engine.concat_coords([x._e for x in flat]))


class CoordSummary(dcc.CoordSummary):
    """dascore's CoordSummary, rebuilding daso3 coordinates."""

    def to_coord(self):
        """Convert to an evenly sampled coord, if possible."""
        if not self.is_range_like:
            msg = "Cannot convert summary which is not evenly sampled to coord."
            raise CoordError(msg)
        step = self.step
        if (num := self.step_numerator) is not None:
            if self.len is None:
                msg = "An exact grid summary needs its length to rebuild a coord."
                raise CoordError(msg)
            terms = (num, self.step_denominator or 1, self.origin_offset or 0)
            start = self.min if num >= 0 else self.max
            spec = {"start": start, "shape": (self.len,), "units": self.units}
            return _edge.grid_coord(terms, None, **spec)
        start, stop = self.min, self.max + step
        if np.sign(step) == -1:
            start, stop = self.max, self.min + step
        if self.dtype and (dtype := np.dtype(self.dtype)).kind in "mM":
            start, stop = (np.asarray(x).astype(dtype)[()] for x in (start, stop))
            unit, count = np.datetime_data(dtype.str)
            step = np.asarray(step).astype(f"m8[{count}{unit}]")[()]
        return get_coord(start=start, stop=stop, step=step, units=self.units)


for _cls, _source in (
    (NumericCoord, dcc.NumericCoord),
    (CoordSummary, dcc.CoordSummary),
):
    _edge.adopt_docs(_cls, _source)
get_coord.__doc__ = dcc.get_coord.__doc__
concat_coords.__doc__ = dcc.concat_coords.__doc__
