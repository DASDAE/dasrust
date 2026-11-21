"""The deliberate differences from dascore listed in docs/deviations.md."""

import gc
import os
import warnings
from fractions import Fraction
from types import SimpleNamespace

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


def _report(path, on_error="warn"):
    """
    What an update of a directory says, through each library: the class of
    its error, its result, and its warnings but the ResourceWarnings of the
    listings dascore's walk leaves open when it raises.
    """
    out = {}
    for dc in (dascore, daso3):
        made = run(lambda d: len(d.spool(path).update(on_error=on_error)), dc)
        said = tuple(w for w in made.warnings if w[0] is not ResourceWarning)
        error = made.error and (type(made.error), str(made.error))
        out[dc.__name__] = SimpleNamespace(error=error, value=made.value, warnings=said)
        (path / ".dascore_index.sqlite3").unlink()
        # the listings an error held close here, not in a later test's capture
        del made
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc.collect()
    return out


@pytest.fixture
def walked(tmp_path):
    """A directory of one fiber file."""
    dascore.write(dascore.get_example_patch(), tmp_path / "sub" / "a.h5", "DASDAE")
    return tmp_path


class TestWalk:
    """The walk reports what dascore's raises on."""

    def test_symlink_loop(self, walked):
        """A link to an ancestor is reported, where dascore raises ELOOP."""
        (walked / "sub" / "up").symlink_to(walked / "sub")
        out = _report(walked)
        assert issubclass(out["dascore"].error[0], OSError)
        assert out["daso3"].value == 1
        assert out["daso3"].warnings[0][1].startswith("Symlink loop; skipping ")

    def test_link_to_itself(self, walked):
        """A link resolving to itself is reported too, or raised on asking."""
        (walked / "sub" / "me").symlink_to(walked / "sub" / "me")
        out = _report(walked, on_error="raise")
        assert out["daso3"].error[0] is dascore.exceptions.ScanError
        assert "Symlink loop" in out["daso3"].error[1]

    def test_name_not_utf8(self, walked):
        """A name an index cannot store is reported, not written and failed."""
        name = os.fsencode(walked / "sub") + b"/bad\xff.h5"
        with open(name, "wb") as file:
            file.write(b"x")
        out = _report(walked)
        assert out["dascore"].error[0] is UnicodeEncodeError
        assert out["daso3"].value == 1
        assert (
            out["daso3"].warnings[0][1].startswith("Name is not valid UTF-8; skipping ")
        )

    def test_folder_without_search_permission(self, walked):
        """Its files are reported, where dascore raises PermissionError."""
        locked = walked / "locked"
        locked.mkdir()
        (locked / "f.h5").write_bytes(b"x")
        locked.chmod(0o444)
        try:
            out = _report(walked)
        finally:
            locked.chmod(0o755)
        assert out["dascore"].error[0] is PermissionError
        assert out["daso3"].value == 1
        assert out["daso3"].warnings[0][1].startswith("Permission denied; skipping ")

    def test_link_through_a_file(self, walked):
        """A link through a file is a dangling link; the folder's files stay."""
        (walked / "sub" / "through.h5").symlink_to(walked / "sub" / "a.h5" / "x")
        out = _report(walked)
        assert out["daso3"].value == 1 and not out["daso3"].warnings
        assert out["dascore"].value <= 1
