"""
dascore's tests of its interfaces, run on dasrust's classes.

Each class subclasses one of `dascore.testing`'s and builds dasrust's
objects; dascore's tests compare each call with what dascore's own class
gives. A test dasrust means to differ on is replaced here by one of what
dasrust does, logged in `docs/deviations.md`.
"""

import pytest
from dascore import testing

import dasrust


class TestNumericCoord(testing.BaseNumericCoordTests):
    """dasrust's numeric coordinates."""

    @pytest.fixture
    def make_coord(self):
        """DASRust's get_coord."""
        return dasrust.get_coord


class TestStringCoord(testing.BaseStringCoordTests):
    """dasrust's coordinates of text."""

    @pytest.fixture
    def make_coord(self):
        """DASRust's get_coord."""
        return dasrust.get_coord


class TestCoordManager(testing.BaseCoordManagerTests):
    """dasrust's coordinate manager."""

    @pytest.fixture
    def make_manager(self):
        """DASRust's get_coord_manager."""
        return dasrust.get_coord_manager


class TestLazyArray(testing.BaseLazyArrayTests):
    """dasrust's lazy array."""

    @pytest.fixture
    def make_lazy_array(self):
        """DASRust's lazy array of an array in memory."""
        return dasrust.lazy.LazyArray


class TestSpool(testing.BaseSpoolTests):
    """dasrust's spools, of patches in memory and of a directory."""

    @pytest.fixture
    def make_spool(self):
        """DASRust's spool."""
        return dasrust.spool

    def test_call(self, spools, call):
        """A call gives what it gives on dascore's spool, one of files set to
        lazy[dasrust], dasrust's default for files (docs/deviations.md).
        """
        theirs, ours = spools
        if ours.spool_path is not None:
            ours = ours.set_backend("lazy[dasrust]")
        super().test_call((theirs, ours), call)
