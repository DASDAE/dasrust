"""
The Rust API's `Spool::concatenate` (`crates/dasrust/src/merge/concat.rs`)
against `dasrust.spool(patches).concatenate(<dim>=None)`, which the boundary
suite keeps equal to dascore's, through `_engine._rust_api`'s spool hook, and
what it declines (`docs/deviations.md`, "The Rust API").
"""

import warnings

import numpy as np
import pytest
from dascore.exceptions import DASCoreError

import dasrust
from dasrust import _engine
from rust_api.merge_cases import merge_case
from rust_api.test_merge import (
    _along,
    _assert_same,
    _channels,
    _irregular,
    _outcome,
    _seed,
    _trace,
)
from rust_api.test_patch import _assert_words

RUST = _engine._rust_api
QUIET = pytest.mark.filterwarnings(
    "ignore:Concatenating patches whose histories differ",
    "ignore:Concatenating along .* gave labels out of order",
)


def _assert_joined(patches, dim, *steps, **options):
    """Rust joins the patches along `dim` as Python does, each output or the
    refusal its read gives, or the refusal of the call; `steps` of merges and
    selections come first, each `(kind, argument, options)`.
    """
    count = options.pop("count", None)
    after = [
        (kind, arg, {("length" if k == arg else k): v for k, v in given.items()})
        for kind, arg, given in steps
    ]
    after.append(("concatenate", dim, options | {"count": count}))

    def python():
        spool = dasrust.spool(patches)
        for kind, arg, given in steps:
            if kind == "merge":
                spool = spool.chunk(**{arg: None} | given)
            elif kind == "concatenate":
                spool = spool.concatenate(**{arg: given.get("count")})
            else:
                spool = spool.select(**arg)
        spool = spool.concatenate(**{dim: count}, **options)
        return spool, len(spool)

    made, refused = _outcome(python)
    rust, declined = _outcome(
        lambda: RUST.spool(patches, [], members="each", after=after)
    )
    if refused is not None or declined is not None:
        assert type(declined) is type(refused), (refused, declined)
        _assert_words(declined, refused)
        return []
    (spool, length), (held, outputs, _) = made, rust
    assert held == length
    for k, got in enumerate(outputs):
        patch, error = _outcome(lambda k=k: spool[k])
        if error is not None:
            assert type(got) is type(error)
            _assert_words(got, error)
            continue
        _assert_same(got, patch)
    return outputs


def _network(hours=2, gap="IU.S2.00.BHZ", **attrs):
    """Traces of three stations of 100 Hz samples, one of them with a gap."""
    codes = ("IU.S3.00.BHZ", "IU.S1.00.BHZ", "IU.S2.00.BHZ")
    out = []
    for code in codes:
        spans = [(0, 100 * hours)] if code != gap else [(0, 150), (170, 30)]
        out += [_seed(code, *span, **attrs) for span in spans]
    return out


class TestAsPython:
    """Each output is Python's: data, coordinates, attrs and ids."""

    def test_stations_of_windows(self):
        """The channels of each window in one patch, in the spool's order."""
        merge = ("merge", "time", {"time": 1.0})
        outputs = _assert_joined(_network(), "seed_id", merge)
        labels = [list(got["coords"]["seed_id"]["values"]) for got in outputs]
        assert labels[0] == ["IU.S3.00.BHZ", "IU.S1.00.BHZ", "IU.S2.00.BHZ"]
        assert outputs[0]["data"].shape == (3, 100)
        assert outputs[0]["attrs"]["history"][-1] == "concatenate"

    def test_nothing_is_read(self):
        """Outputs are made without their samples."""
        after = [("concatenate", "seed_id")]
        patches = [patch.new() for patch in _network(gap=None)]
        _, _, lazy = RUST.spool(patches, [], after=after, members="get")
        assert lazy

    @QUIET
    @pytest.mark.parametrize("starts", [(0, 10, 20), (0, 50, 200), (0, 5, 9)])
    @pytest.mark.parametrize("given", [(0, 1, 2), (2, 0, 1)])
    def test_along_time(self, starts, given):
        """Members apart, touching and overlapping, in any order given."""
        patches = [_trace(starts[k], 10) for k in given]
        assert _assert_joined(patches, "time")

    @QUIET
    def test_labels_of_no_step(self):
        """Labels that no range holds are joined as they are."""
        patches = [_irregular(0, 30), _trace(60, 100), _irregular(2000, 25)]
        assert _assert_joined(patches, "time")

    @pytest.mark.parametrize("count", [1, 2, 3, 7, 0])
    def test_so_many_to_an_output(self, count):
        """Outputs of at most a count, at least one."""
        patches = [_channels(3 * k, 3) for k in range(5)]
        _assert_joined(patches, "channel", count=count)

    @pytest.mark.parametrize(
        "dtypes", [("f4", "f8"), ("i4", "f4"), ("i2", "i4"), ("i4", "f8"), ("u2", "i2")]
    )
    def test_dtypes_are_promoted(self, dtypes):
        """Stations of several dtypes are one array of what holds them all."""
        codes = ("IU.S1.00.BHZ", "IU.S2.00.BHZ")
        patches = [
            _seed(code, 0, 10).new(data=np.arange(10)[None].astype(dtype))
            for code, dtype in zip(codes, dtypes, strict=True)
        ]
        (out,) = _assert_joined(patches, "seed_id")
        assert out["data"].shape == (2, 10)

    @pytest.mark.parametrize("conflict", ["raise", "drop", "keep_first"])
    def test_conflicts(self, conflict):
        """Attrs that differ are settled as Python settles them."""
        patches = [_channels(3 * k, 3).update_attrs(gain=k) for k in range(2)]
        _assert_joined(patches, "channel", conflict=conflict)

    def test_groups(self):
        """An attr named parts members, one that is none is refused."""
        patches = [_channels(3 * k, 3).update_attrs(run=k % 2) for k in range(4)]
        assert len(_assert_joined(patches, "channel", group="run")) == 2
        _assert_joined(patches, "channel", group="missing")

    def test_coordinates(self):
        """Those held alike are carried, whoever holds them; a value held
        otherwise, or along the dimension by some alone, is refused.
        """
        a, b = _channels(0, 3), _channels(3, 3)
        carried = a.update_coords(well=(None, np.array([4.5])))
        for patches in ([carried, b], [b, carried]):
            assert _assert_joined(patches, "channel")
        other = b.update_coords(well=(None, np.array([5.5])))
        _assert_joined([carried, other], "channel")
        lone = a.update_coords(depth=("channel", np.arange(3.0)))
        _assert_joined([lone, b], "channel")
        riding = [
            patch.update_coords(rank=("time", np.arange(10) * by))
            for patch, by in ((a, 1), (b, 2))
        ]
        _assert_joined(riding, "channel")

    def test_transposed_members_are_other_outputs(self):
        """Members of other dimension orders, or of other times."""
        patches = [_channels(3 * k, 3) for k in range(3)]
        patches[1] = patches[1].transpose("time", "channel")
        patches.append(_channels(9, 3, samples=11))
        assert len(_assert_joined(patches, "channel")) == 3

    def test_after_a_selection(self):
        """Members are joined as selected."""
        patches = _network()
        times = patches[0].get_array("time")
        select = ("select", {"time": (times[20], times[120])}, {})
        assert _assert_joined(patches, "seed_id", select)
        merge = ("merge", "time", {"time": 1.0})
        assert _assert_joined(patches, "seed_id", merge, select)

    @QUIET
    def test_joined_twice(self):
        """A concatenation of windows, and of concatenations."""
        patches = [_trace(0, 40), _trace(60, 40), _trace(100, 40)]
        windows = ("merge", "time", {"time": 0.2})
        pairs = ("concatenate", "time", {"count": 2})
        assert len(_assert_joined(patches, "time", windows)) == 1
        assert len(_assert_joined(patches, "time", pairs)) == 1
        spool = dasrust.spool(patches).concatenate(time=None).chunk(time=None)
        after = [("concatenate", "time"), ("merge", "time")]
        outputs = RUST.spool(patches, [], after=after)[1]
        for got, patch in zip(outputs, spool, strict=True):
            _assert_same(got, patch)

    @QUIET
    @pytest.mark.parametrize("case", range(60))
    def test_seeded(self, case):
        """Members of every family of labels, along either dimension."""
        patches, dim, _ = merge_case(case)
        count = [None, 2, 5][case % 3]
        _assert_joined(patches, dim, count=count)
        others = {name for patch in patches for name in patch.dims} - {dim}
        for other in sorted(others):
            _assert_joined(patches, other, count=count)

    @pytest.mark.parametrize("units", ["m", "s"])
    def test_private_labels_along_the_dimension(self, units):
        """Are left out, of the same units or not, as in Python, whose history
        alone says so (docs/deviations.md).
        """
        patches = []
        for start, held in ((0, "m"), (5, units)):
            quality = dasrust.get_coord(data=np.arange(5.0) + start, units=held)
            patch = _along(start, 5, "m")
            patches.append(patch.update_coords(_quality=("distance", quality)))
        python = dasrust.spool(patches).concatenate(distance=None)[0]
        (rust,) = RUST.spool(patches, [], after=[("concatenate", "distance")])[1]
        assert set(rust["coords"]) == set(python.coords.coord_map) == {"distance"}
        np.testing.assert_array_equal(rust["data"], python.data)
        history = [step for step in python.attrs.history if "private" not in step]
        assert list(rust["attrs"]["history"]) == history


class TestDeviations:
    """What the Rust API declines, or does without saying so."""

    def _declined(self, patches, dim, why, **options):
        assert dasrust.spool(patches).concatenate(**{dim: None}, **options)[0].size
        with pytest.raises(ValueError, match=why):
            RUST.spool(patches, [], after=[("concatenate", dim, options)])

    def test_a_new_dimension(self):
        """Is made by dascore alone."""
        self._declined([_channels(0, 3)] * 2, "shot", "new dimension")

    def test_units_needing_conversion(self):
        """Data of several units are declined, which dascore converts under a
        policy that does not raise.
        """
        units = ("m/s", "mm/s")
        patches = [_channels(3 * k, 3).set_units(unit) for k, unit in enumerate(units)]
        _assert_joined(patches, "channel")
        for conflict in ("drop", "keep_first"):
            self._declined(patches, "channel", "unlike data units", conflict=conflict)

    def test_labels_needing_conversion(self):
        """The dimension's own labels in several units are declined too."""
        patches = [_along(0, 5, "m"), _along(50, 5, "ft")]
        self._declined(patches, "distance", "several units")

    def test_no_warnings(self):
        """Differing histories, and labels out of order, join unsaid."""
        patches = [_trace(5 * k, 10, history=(str(k),)) for k in range(2)]
        with pytest.warns(UserWarning) as said:
            list(dasrust.spool(patches).concatenate(time=None))
        assert len(said) == 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            RUST.spool(patches, [], after=[("concatenate", "time")])

    def test_a_coordinate_of_other_units(self):
        """Labels along the dimension in several units are refused, which
        dascore converts.
        """
        patches = [
            _channels(3 * k, 3)
            .update_coords(depth=("channel", np.arange(3.0)))
            .set_units(depth=unit)
            for k, unit in enumerate(("m", "ft"))
        ]
        assert dasrust.spool(patches).concatenate(channel=None)[0].size
        with pytest.raises(DASCoreError, match="don't all share the same units"):
            RUST.spool(patches, [], after=[("concatenate", "channel")])
