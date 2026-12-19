"""
Corners of the engine's kernels and lazy arrays: eager and chained
kernels, casts and refusals, each compared with dascore at the pin.
"""

import dataclasses

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import RecipeTable, concat
from dascore.exceptions import ParameterError
from dascore.extensions import ArraySource, Recipe
from dascore.extensions import LazyArray as DascoreLazyArray

import dasrust
from boundary import both
from dasrust.lazy.array import LazyArray

S = {"samples": True}
# dascore's lazy array is private since its API freeze: each library's class.
LAZY = {dascore: DascoreLazyArray, dasrust: LazyArray}
POWER = {"spectral_format": "power"}
NAN_AT_3 = np.arange(64) == 3


def _computed():
    """How many steps the engine has computed."""
    return dasrust._engine.kernel_counts()["computed"]


def _record(dc, rows=8, length=64, dtype="f8"):
    """Random samples, distance by time at 100 Hz."""
    data = np.random.default_rng(1).standard_normal((rows, length)).astype(dtype)
    coords = {"distance": np.arange(rows) * 1.0, "time": np.arange(length) * 0.01}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


def _with(dc, data):
    """A record holding `data`."""
    return _record(dc, *np.shape(data)).new(data=np.asarray(data, dtype="f8"))


def _engine(dc, patch):
    """DASRust's patch on the dasrust backend; dascore's as it is."""
    return patch.set_backend("dasrust") if dc is dasrust else patch


def _counted(dc):
    """Small integers, whose rolling means and their ratios are exact."""
    data = (np.arange(5 * 64).reshape(5, 64) % 7 + 1).astype("f8")
    return _with(dc, data).set_units("10 m/s")


def _velocity(dc, dtype="f8", rows=5, length=64):
    """A record of velocities along metres of fibre."""
    patch = _record(dc, rows, length, dtype)
    patch = patch.update_attrs(data_type="velocity", data_units="m/s")
    return patch.set_units(distance="m")


def _cube(dc):
    """Random samples over three axes, time last."""
    data = np.random.default_rng(2).standard_normal((4, 5, 30))
    coords = {"a": np.arange(4.0), "distance": np.arange(5.0)}
    coords["time"] = np.arange(30) * 0.01
    return dc.Patch(data=data, coords=coords, dims=("a", "distance", "time"))


def _spectrum(dc, data):
    """Powers along frequency, one lane a distance."""
    data = np.asarray(data)
    rows, bins = data.shape
    coords = {"distance": np.arange(rows) * 1.0, "ft_time": np.arange(bins) * 1.0}
    return dc.Patch(data=data, coords=coords, dims=("distance", "ft_time"))


# a lane of no power, and one of its power in one bin or spread with gaps
FLAT = [[0.0] * 6, [0.0, 0.0, 5.0, 0.0, 0.0, 0.0]]
GAPPED = [[0.0] * 6, [0.0, 1.0, 0.0, 2.0, 0.0, 3.0]]
# each a call of dc, and whether the engine computes it
EAGER = {
    "savgol with uneven weights along time": (
        lambda dc: _engine(dc, _record(dc)).savgol_filter(
            polyorder=4, time=7, mode="mirror", **S
        ),
        True,
    ),
    "savgol with uneven weights along distance": (
        lambda dc: _engine(dc, _record(dc)).savgol_filter(
            polyorder=4, distance=7, mode="mirror", **S
        ),
        True,
    ),
    "gaussian of an unknown mode": (
        lambda dc: _engine(dc, _record(dc)).gaussian_filter(time=3, mode="bogus", **S),
        False,
    ),
    "stalta of scaled units": (
        lambda dc: _engine(dc, _counted(dc)).stalta(time=(2, 4), **S),
        True,
    ),
    "recursive kurtosis of silence": (
        lambda dc: _engine(dc, _with(dc, np.zeros((5, 64)))).kurtosis(time=8, **S),
        True,
    ),
    "windowed kurtosis of a constant": (
        lambda dc: _engine(dc, _with(dc, np.ones((5, 64)))).kurtosis(
            time=8, recursive=False, **S
        ),
        True,
    ),
    "kurtosis of NaN": (
        lambda dc: _engine(
            dc, _record(dc).new(data=np.where(NAN_AT_3, np.nan, _record(dc).data))
        ).kurtosis(time=8, **S),
        False,
    ),
    "centroid without power": (
        lambda dc: _engine(dc, _spectrum(dc, FLAT)).spectral_centroid(**POWER),
        True,
    ),
    "median frequency without power": (
        lambda dc: _engine(dc, _spectrum(dc, FLAT)).median_frequency(**POWER),
        True,
    ),
    "spectral kurtosis of one bin": (
        lambda dc: _engine(dc, _spectrum(dc, FLAT)).spectral_kurtosis(**POWER),
        True,
    ),
    "flatness of gaps": (
        lambda dc: _engine(dc, _spectrum(dc, GAPPED)).spectral_flatness(**POWER),
        True,
    ),
    "entropy of gaps": (
        lambda dc: _engine(dc, _spectrum(dc, GAPPED)).spectral_entropy(**POWER),
        True,
    ),
    "entropy not normalized": (
        lambda dc: _engine(dc, _spectrum(dc, GAPPED)).spectral_entropy(
            normalize=False, **POWER
        ),
        True,
    ),
    "entropy of one bin": (
        lambda dc: _engine(dc, _spectrum(dc, [[2.0], [0.0]])).spectral_entropy(**POWER),
        True,
    ),
    "centroid of NaN": (
        lambda dc: _engine(
            dc, _spectrum(dc, [[1.0, np.nan, 2.0, 3.0]])
        ).spectral_centroid(**POWER),
        False,
    ),
    "spectral kurtosis of complex NaN": (
        lambda dc: _engine(
            dc, _spectrum(dc, np.array([[1 + 1j, np.nan, 2, 3]], dtype="c16"))
        ).spectral_kurtosis(),
        False,
    ),
    "phase-weighted stack squeezed": (
        lambda dc: _engine(dc, _with(dc, np.zeros((5, 64)))).phase_weighted_stack(
            "distance", dim_reduce="squeeze"
        ),
        True,
    ),
    "phase-weighted stack of NaN": (
        lambda dc: _engine(
            dc, _record(dc).new(data=np.where(NAN_AT_3, np.nan, _record(dc).data))
        ).phase_weighted_stack("distance"),
        False,
    ),
    "a normalized correlation of silence": (
        lambda dc: _engine(dc, _with(dc, np.zeros((5, 64)))).correlate(
            distance=[0, 1], normalize=True, **S
        ),
        True,
    ),
    "hampel of a float64 threshold": (
        lambda dc: _engine(dc, _record(dc)).hampel_filter(
            time=5, threshold=np.float64(1.5), **S
        ),
        True,
    ),
    "hampel of NaN": (
        lambda dc: _engine(
            dc, _record(dc).new(data=np.where(NAN_AT_3, np.nan, _record(dc).data))
        ).hampel_filter(time=5, **S),
        False,
    ),
    "hampel across many channels": (
        lambda dc: _engine(dc, _record(dc, rows=64, length=256)).hampel_filter(
            distance=5, **S
        ),
        True,
    ),
    "hampel across three axes": (
        lambda dc: _engine(dc, _cube(dc)).hampel_filter(a=3, distance=3, **S),
        True,
    ),
    "a demean of no channels": (
        lambda dc: _engine(dc, _record(dc).select(distance=(100, 200))).demean("time"),
        False,
    ),
    "a derivative across channels past the float": (
        lambda dc: _engine(
            dc, _with(dc, np.tile([[1e308], [-1e308]], (4, 64)))
        ).differentiate("distance"),
        False,
    ),
    "strain rate of float32": (
        lambda dc: _engine(dc, _velocity(dc, "f4")).velocity_to_strain_rate_edgeless(),
        True,
    ),
    "strain rate of many samples": (
        lambda dc: _engine(
            dc, _velocity(dc, rows=40, length=2000)
        ).velocity_to_strain_rate_edgeless(),
        True,
    ),
}


class TestEagerKernels:
    """Steps on values made: the engine's where it takes them, numpy's else."""

    @pytest.mark.parametrize("case", EAGER)
    def test_matches(self, case):
        """The patch or error dascore gives, the engine running the step as stated."""
        call, runs = EAGER[case]
        before = _computed()
        both(call)
        assert (_computed() > before) == runs


def _transposed_spectrum(dc):
    """Powers along frequency, frequency first."""
    data = np.abs(np.random.default_rng(3).standard_normal((8, 3)))
    coords = {"ft_time": np.arange(8) * 1.0, "distance": np.arange(3) * 1.0}
    return dc.Patch(data=data, coords=coords, dims=("ft_time", "distance"))


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """DASDAE files of a record, a cube, a silent cube and a spectrum, by name."""
    folder = tmp_path_factory.mktemp("cm1_kernels")
    out = {}
    for name, make in (
        ("record", _record),
        ("cube", _cube),
        ("silence", lambda dc: _cube(dc).new(data=np.zeros((4, 5, 30)))),
        ("spectrum", _transposed_spectrum),
    ):
        out[name] = folder / f"{name}.h5"
        make(dascore).io.write(out[name], "dasdae")
    return out


# each a file, and a call on its patch; a spool's patches on dasrust chain
# their steps onto the unread data
CHAINED = {
    "sobel across three axes": ("cube", lambda p: p.sobel_filter("distance")),
    "hampel of whole windows, then a mean": (
        "record",
        lambda p: p.hampel_filter(time=5, approximate=False, **S).mean("distance"),
    ),
    "notch, then a mean": (
        "record",
        lambda p: p.notch_filter(time=20, q=10).mean("distance"),
    ),
    "a squeezed stack, then a mean": (
        "silence",
        lambda p: p.phase_weighted_stack(
            "a", transform_dim="time", dim_reduce="squeeze"
        ).mean("distance"),
    ),
    "a squeezed deviation": (
        "record",
        lambda p: p.std("distance", dim_reduce="squeeze"),
    ),
    "a demean and a derivative across channels": (
        "record",
        lambda p: p.demean("distance").differentiate("distance"),
    ),
    "a descriptor along the first axis": (
        "spectrum",
        lambda p: p.spectral_centroid(**POWER),
    ),
}


class TestChainedKernels:
    """Steps chained onto a spool patch's unread data are dascore's."""

    @pytest.mark.parametrize("case", CHAINED)
    def test_matches(self, case, stored):
        """The patch dascore gives, the engine running each step."""
        name, call = CHAINED[case]
        before = _computed()
        out = both(lambda dc: call(dc.spool(stored[name])[0]))
        assert out.error is None and _computed() > before


def _stored_source(folder, dtype):
    """A window of a DASDAE file of `dtype`, as dascore's source."""
    patch = dascore.get_example_patch().select(
        time=(0, 6), distance=(0, 4), samples=True
    )
    path = folder / f"{dtype}.h5"
    dascore.write(patch.update(data=(patch.data * 1000).astype(dtype)), path, "DASDAE")
    return dascore.read(path)[0]._source


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """Sources of DASDAE files, by dtype."""
    folder = tmp_path_factory.mktemp("cm1_sources")
    dtypes = ("i1", "u2", "u4", "u8", "c8", "c16")
    return {dtype: _stored_source(folder, dtype) for dtype in dtypes}


def _described(array):
    """What a lazy array says of itself, and its values."""
    return array.shape, array.dtype, array.data_id, np.asarray(array)


def _full(value, dtype=None, shape=(2, 3)):
    """A recipe of a constant."""
    return Recipe.from_source(ArraySource.full(shape, value, dtype))


def _cast(source, dtype, via=None):
    """A recipe of one source cast to `dtype`, through `via` where given."""
    return Recipe.from_sources([source], dtype=dtype, cast_via=via and [via])


# each a recipe of the sources
RECIPES = {
    **{
        f"{dtype} as {to}": lambda s, d=dtype, t=to: _cast(s[d], t)
        for dtype in ("i1", "u2", "u4", "u8")
        for to in ("f8", "i8")
    },
    **{f"i1 as {to}": lambda s, t=to: _cast(s["i1"], t) for to in ("u2", "u4", "u8")},
    "u2 through u4 as u8": lambda s: _cast(s["u2"], "u8", via="u4"),
    "complex64 beside complex128": lambda s: Recipe.from_sources(
        [s["c8"], s["c16"]], axis=1, dtype="c16"
    ),
    "a boolean float": lambda s: _full(True, "f8"),
    "a boolean made float": lambda s: Recipe.from_sources(
        [ArraySource.full((2, 3), True, "?")], dtype="f8"
    ),
    "an integer float32": lambda s: _full(3, "f4"),
    "an integer float32 made float64": lambda s: Recipe.from_sources(
        [ArraySource.full((2, 3), 3, "f4")], dtype="f8"
    ),
    "infinities of both signs": lambda s: concat(
        [_full(np.inf), _full(-np.inf, shape=(1, 3))]
    ),
}


class TestLazyArrays:
    """Lazy arrays read, cast and named as dascore's."""

    @pytest.mark.parametrize("case", RECIPES)
    def test_read(self, case, sources):
        """Shape, dtype, id and values are dascore's."""
        recipe = RECIPES[case](sources)
        both(lambda dc: _described(LAZY[dc](recipe)))

    def test_squeezed_ids_name_the_array(self):
        """A squeezed array's id is its own, however its members were cut."""
        whole = dasrust.lazy.array.LazyArray(_full(1.0, shape=(1, 4)))
        halves = concat([_full(1.0, shape=(1, 2)), _full(1.0, shape=(1, 2))], axis=1)
        cut = dasrust.lazy.array.LazyArray(halves)
        squeezed = whole.squeeze()
        assert squeezed.shape == (4,)
        assert squeezed.data_id == cut.squeeze().data_id != whole.data_id


def _edited(recipe, **edits):
    """
    The recipe with its table's placement fields edited (`shapes` the
    output's shape), claiming no axis its members are stacked along.
    """
    table = RecipeTable.from_arrays([recipe])
    fields = {name: np.array(values) for name, values in table.axes.items()}
    fields["shapes"] = np.array(table.shapes)
    for name, edit in edits.items():
        fields[name] = edit(fields[name])
    shapes = fields.pop("shapes")
    unclaimed = np.full_like(table.concat_axes, -1)
    kept = {"axes": fields, "shapes": shapes, "concat_axes": unclaimed, "_ids": {}}
    return dataclasses.replace(table, **kept)[0]


def _first(values, value):
    """`values` with the first member's first axis made `value`."""
    return np.where(np.arange(len(values)) == 0, value, values)


TWO = concat([_full(1.0, shape=(3, 4)), _full(2.0, shape=(2, 4))])
DIMS = 17
# two constants on a diagonal, which cuts every axis
DIAGONAL = _edited(
    concat([_full(1.0, shape=(1,) * DIMS)] * 2),
    shapes=lambda s: np.full_like(s, 2),
    out_start=lambda a: np.repeat([0, 1], DIMS),
    out_stop=lambda a: np.repeat([1, 2], DIMS),
)
REFUSED = {
    "a stored axis past the source's": lambda dc: np.asarray(
        LAZY[dc](_edited(TWO, src_axis=lambda a: _first(a, 5)))
    ),
    "one stored axis read twice": lambda dc: np.asarray(
        LAZY[dc](_edited(TWO, src_axis=np.zeros_like))
    ),
    "stored axes not leading": lambda dc: np.asarray(
        LAZY[dc](
            _edited(
                TWO,
                src_axis=lambda a: _first(a, -1),
                src_extent=lambda e: _first(e, 0),
            )
        )
    ),
    "an id cut on too many axes": lambda dc: LAZY[dc](DIAGONAL).data_id,
}


class TestLazyRefusals:
    """Broken recipes are refused in dascore's words."""

    @pytest.mark.parametrize("case", REFUSED)
    def test_refused(self, case):
        """The call fails with dascore's class and message."""
        assert both(REFUSED[case]).error is not None

    def test_negative_shapes(self):
        """
        Negative shapes: Python's slice refuses them inside dascore's recipe;
        dasrust refuses them in the words of dascore's own validation.
        """
        recipe = _edited(TWO, shapes=np.negative)
        with pytest.raises(ValueError, match="length should not be negative"):
            np.asarray(DascoreLazyArray(recipe))
        with pytest.raises(ParameterError, match=r"cannot have shape \(-5, -4\)"):
            np.asarray(dasrust.lazy.array.LazyArray(recipe))
