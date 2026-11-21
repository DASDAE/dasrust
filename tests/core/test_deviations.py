"""The deliberate differences from dascore listed in docs/deviations.md."""

from fractions import Fraction

import dascore
import numpy as np
import pytest
from pydantic_core import ValidationError

import daso3
from boundary import both, run, take_ledger


class TestEmpty:
    """empty() of a 0-d coordinate."""

    def test_scalar_coord_empties_to_a_blank(self):
        """A 0-d blank, where dascore keeps an uninitialized label."""
        coord = daso3.core.get_coord(data=np.array(5.0))
        out = coord.empty()
        assert out._partial and out.shape == () and out.dtype == np.float64


class TestManager:
    """Coordinate managers."""

    def test_blank_keeps_its_fraction_step(self):
        """Where dascore's step reads back as text, daso3's stays a Fraction."""

        def step(dc):
            blank = dc.core.get_coord(step=Fraction(1, 1024), shape=(101,))
            return dc.get_coord_manager({"time": blank}, dims=("time",))["time"].step

        assert step(dascore) == "1/1024"
        assert step(daso3) == Fraction(1, 1024)

    def test_unknown_private_says_so(self):
        """A private name the manager lacks is named a dascore private."""
        cm = daso3.get_coord_manager({"x": np.arange(3)}, dims=("x",))
        with pytest.raises(AttributeError, match="dascore private `_nope` is not"):
            cm._nope
        held = cm.update(_extra=("x", np.ones(3)))
        assert held._extra is held.coord_map["_extra"]


def _snap_by_time(dc):
    """An int coordinate snapped by a time step, which numpy refuses."""
    coord = dc.core.get_coord(data=np.array([0, 1, 3]))
    return coord.snap(step=np.timedelta64(1, "s"))


def _int8_overflow(dc):
    """An int8 grid running past int8, which dascore's validator refuses."""
    return dc.core.get_coord(start=np.int8(100), step=np.int8(100), shape=(3,))


class TestIncidental:
    """Incidental exceptions match by class of failure."""

    def test_numpy_refusal_is_a_builtin_type_error(self):
        """Where dascore raises numpy's TypeError subclass, daso3 raises TypeError."""
        with pytest.raises(TypeError) as info:
            _snap_by_time(daso3)
        assert type(info.value) is TypeError
        both(_snap_by_time)

    def test_no_numpy_warnings_or_validator_input(self):
        """Where dascore warns of overflow and shows its input, daso3 does neither."""
        made = run(_int8_overflow, daso3)
        assert isinstance(made.error, ValidationError) and not made.warnings
        assert "exceeds the int8 range" in str(made.error)
        take_ledger()
        both(_int8_overflow)
        assert take_ledger() == {"RuntimeWarning": 1, "ValidationError input": 1}
