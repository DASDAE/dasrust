"""Tests for the boundary comparator, built from dascore objects."""

import warnings

import dascore
import numpy as np
import pandas as pd
import pytest
from dascore.core.coords import get_coord

from boundary import Outcome, assert_same, both, run


def assert_differs(expected: Outcome, actual: Outcome, path: str):
    """assert_same fails, naming path as the first difference."""
    with pytest.raises(AssertionError) as info:
        assert_same(expected, actual)
    assert str(info.value).startswith(f"{path}: "), str(info.value)


def values_differ(expected, actual, path: str):
    """Two values differ first at path."""
    assert_differs(Outcome(expected), Outcome(actual), path)


def warn(*messages, category=UserWarning):
    """Issue each message as a warning, in order."""
    for message in messages:
        warnings.warn(message, category, stacklevel=2)


def fail(exc: Exception):
    """Raise exc."""
    raise exc


@pytest.fixture()
def patch():
    """The example patch from dascore."""
    return dascore.get_example_patch()


@pytest.fixture()
def frame():
    """The contents of dascore's example spool."""
    return dascore.get_example_spool().get_contents()


@pytest.fixture()
def file_spool(tmp_path, patch):
    """A spool of the example patch written to a DASDAE file."""
    path = tmp_path / "patch.h5"
    patch.io.write(path, "DASDAE")
    return dascore.spool(path)


class TestSame:
    """Equal outcomes pass."""

    @pytest.mark.parametrize(
        "make",
        [
            dascore.get_example_patch,
            dascore.get_example_spool,
            lambda: dascore.get_example_patch().coords,
            lambda: get_coord(start=0, stop=10, step=1),
            lambda: get_coord(data=np.array(["a", "b"])),
            lambda: get_coord(data=5),
            lambda: dascore.get_example_spool().get_contents(),
            lambda: np.array([np.nan, 1.0]),
            lambda: np.array(["NaT", "2020-01-01"], dtype="datetime64[ns]"),
            lambda: dascore.get_quantity("2 m/s"),
            lambda: {"a": [1, (2.0, np.nan)], "b": None},
        ],
    )
    def test_equal_objects(self, make):
        """Two independent constructions of one object are the same."""
        assert_same(run(make), run(make))

    def test_same_error_and_warnings(self):
        """Equal exceptions and warnings are the same."""

        def call():
            warn("a", "b")
            fail(ValueError("bad"))

        assert_same(run(call), run(call))

    def test_lazy_data_by_value(self, file_spool):
        """Lazy data compare by value with the same data in memory."""
        lazy = file_spool.set_backend("lazy")[0]
        assert type(lazy.data).__name__ == "LazyArray"
        assert_same(Outcome(file_spool[0]), Outcome(lazy))

    def test_both_while_forwarding(self):
        """both() passes while daso3 forwards to dascore."""
        outcome = both(lambda dc: dc.get_example_patch().select(distance=(10, 20)))
        assert outcome.value.shape[0] == 11


class TestPatchDiffers:
    """Each difference in a patch fails at its path."""

    def test_data(self, patch):
        """One changed sample."""
        data = patch.data.copy()
        data[1, 2] += 1
        values_differ(patch, patch.update(data=data), "patch.data[1, 2]")

    def test_nan_position(self, patch):
        """A NaN in a different place."""
        first, second = patch.data.copy(), patch.data.copy()
        first[0, 0], second[0, 1] = np.nan, np.nan
        values_differ(
            patch.update(data=first), patch.update(data=second), "patch.data[0, 0]"
        )

    def test_dtype(self, patch):
        """Equal values in another dtype."""
        other = patch.update(data=patch.data.astype(np.float32))
        values_differ(patch, other, "patch.data")

    def test_lazy_data(self, file_spool, patch):
        """Lazy data differ from other data in memory."""
        lazy = file_spool.set_backend("lazy")[0]
        data = patch.data.copy()
        data[-1, -1] = 0
        values_differ(lazy, patch.update(data=data), "patch.data[299, 1999]")

    def test_units(self, patch):
        """A coordinate in other units."""
        other = patch.set_units(distance="ft")
        values_differ(patch, other, "patch.coords['distance'].units")

    def test_attrs(self, patch):
        """Another attribute value."""
        values_differ(patch, patch.update_attrs(tag="x"), "patch.attrs['tag']")


class TestCoordDiffers:
    """Each difference in coordinates fails at its path."""

    def test_step(self):
        """The same length and start, another step."""
        values_differ(
            get_coord(start=0, stop=10, step=1),
            get_coord(start=0, stop=20, step=2),
            "coord.step",
        )

    def test_values(self):
        """Uneven coordinates with one other label."""
        values_differ(
            get_coord(data=[0, 1, 3]), get_coord(data=[0, 1, 4]), "coord.values[2]"
        )

    def test_dtype(self):
        """Equal labels in another dtype."""
        values_differ(
            get_coord(data=[0, 1, 3]), get_coord(data=[0.0, 1.0, 3.0]), "coord.dtype"
        )

    def test_length(self):
        """One more sample."""
        values_differ(
            get_coord(start=0, stop=10, step=1),
            get_coord(start=0, stop=11, step=1),
            "coord.shape[0]",
        )

    def test_evenly_sampled(self):
        """An evenly sampled coordinate against an uneven one."""
        values_differ(
            get_coord(data=[0, 1, 2, 3]),
            get_coord(data=[0, 1, 2, 4]),
            "coord.evenly_sampled",
        )

    def test_class(self):
        """A numeric coordinate against a string one."""
        values_differ(
            get_coord(data=[0, 1]), get_coord(data=np.array(["a", "b"])), "coord"
        )

    def test_coord_manager(self, patch):
        """A coordinate manager with a renamed dimension."""
        other = patch.rename_coords(time="t").coords
        values_differ(patch.coords, other, "coords.dims[1]")


class TestFrameDiffers:
    """Each difference in a frame fails at its path."""

    def test_column_name(self, frame):
        """A renamed column."""
        index = list(frame.columns).index("tag")
        other = frame.rename(columns={"tag": "label"})
        values_differ(frame, other, f"df.columns[{index}]")

    def test_column_dtype(self, frame):
        """A column of another dtype."""
        other = frame.astype({"data_size": "float64"})
        values_differ(frame, other, "df['data_size'].dtype")

    def test_column_value(self, frame):
        """One changed value."""
        other = frame.copy()
        other.loc[1, "tag"] = "other"
        values_differ(frame, other, "df['tag'].iloc[1]")


class TestSpoolDiffers:
    """Differences in a spool fail at their path."""

    def test_patch_order(self):
        """The same patches in another order."""
        spool = dascore.get_example_spool()
        other = dascore.spool([spool[1], spool[0], spool[2]])
        values_differ(spool, other, "spool.get_contents()['time_min'].iloc[0]")

    def test_patch_data(self, patch):
        """Equal contents over different data."""
        data = patch.data.copy()
        data[0, 0] += 1
        spools = [
            dascore.spool([dascore.Patch(data=x, coords=patch.coords, dims=patch.dims)])
            for x in (patch.data, data)
        ]
        values_differ(*spools, "spool[0].data[0, 0]")


class TestOutcomeDiffers:
    """Differences in errors, warnings and ids fail at their path."""

    def test_exception_message(self):
        """The same exception class with another message."""
        assert_differs(run(fail, ValueError("a")), run(fail, ValueError("b")), "raised")

    def test_exception_class(self):
        """The same message from another exception class."""
        assert_differs(run(fail, ValueError("a")), run(fail, TypeError("a")), "raised")

    def test_raised_and_returned(self):
        """One side raises and the other returns."""
        assert_differs(run(fail, ValueError("a")), run(lambda: 1), "raised")

    def test_warning_order(self):
        """The same warnings in another order."""
        assert_differs(run(warn, "a", "b"), run(warn, "b", "a"), "warnings[0]")

    def test_warning_category(self):
        """The same message in another warning category."""
        other = run(warn, "a", category=DeprecationWarning)
        assert_differs(run(warn, "a"), other, "warnings[0]")

    def test_ids_pair_consistently(self, patch):
        """An id must pair with one id throughout."""
        other = dascore.get_example_patch()
        values_differ((patch, patch), (patch, other), "result[1].attrs['origin_id']")

    def test_ids_stay_distinct(self, patch):
        """Two ids may not pair with the same id."""
        other = dascore.get_example_patch()
        values_differ((patch, other), (patch, patch), "result[1].attrs['origin_id']")

    def test_memory_path_only_pairs_as_a_source(self):
        """A memorypatch:// string outside source_path compares as a string."""
        first, second = {"tag": "memorypatch://a"}, {"tag": "memorypatch://b"}
        values_differ(first, second, "result['tag']")

    def test_nullable_integers(self, frame):
        """Nullable integers too large for a float stay distinct."""
        first, second = frame.copy(), frame.copy()
        first["big"] = second["big"] = pd.array([2**53, None, 0], dtype="Int64")
        second.loc[0, "big"] = 2**53 + 1
        values_differ(first, second, "df['big'].iloc[0]")

    def test_complex_nan_part(self):
        """A complex NaN with another real part."""
        first, second = complex(1, np.nan), complex(2, np.nan)
        values_differ(np.array([first]), np.array([second]), "array.real[0]")
        values_differ(first, second, "result.real")

    def test_scalar_time_unit(self):
        """An equal time in another unit."""
        one, other = np.timedelta64(1, "s"), np.timedelta64(1000, "ms")
        values_differ(one, other, "result")

    def test_scalar_type(self):
        """Equal numbers of different types."""
        values_differ(np.float64(1.0), 1.0, "result")

    def test_quantity(self):
        """Quantities in other units."""
        values_differ(
            dascore.get_quantity("1 m"), dascore.get_quantity("1 ft"), "result"
        )

    def test_mapping_keys(self):
        """A mapping with another key."""
        values_differ({"a": 1}, {"b": 1}, "result")

    def test_both_catches_a_difference(self):
        """both() fails when the two libraries disagree."""
        with pytest.raises(AssertionError, match="result: 1 != 2"):
            both(lambda dc: 1 if dc is dascore else 2)
