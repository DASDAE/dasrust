"""
dascore's tests of its interfaces, run on daso3's classes.

Each class subclasses one of `dascore.testing`'s and builds daso3's
objects; dascore's tests compare each call with what dascore's own class
gives. A test daso3 means to differ on is replaced here by one of what
daso3 does, logged in `docs/deviations.md`.
"""

import pytest
from dascore import testing

import daso3


class TestNumericCoord(testing.BaseNumericCoordTests):
    """daso3's numeric coordinates."""

    @pytest.fixture
    def make_coord(self):
        """daso3's get_coord."""
        return daso3.get_coord


class TestStringCoord(testing.BaseStringCoordTests):
    """daso3's coordinates of text."""

    @pytest.fixture
    def make_coord(self):
        """daso3's get_coord."""
        return daso3.get_coord


class TestCoordManager(testing.BaseCoordManagerTests):
    """daso3's coordinate manager."""

    @pytest.fixture
    def make_manager(self):
        """daso3's get_coord_manager."""
        return daso3.get_coord_manager


class TestLazyArray(testing.BaseLazyArrayTests):
    """daso3's lazy array."""

    @pytest.fixture
    def make_lazy_array(self):
        """daso3's lazy array of an array in memory."""
        return daso3.lazy.LazyArray


class TestSpool(testing.BaseSpoolTests):
    """daso3's spools, of patches in memory and of a directory."""

    @pytest.fixture
    def make_spool(self):
        """daso3's spool."""
        return daso3.spool

    def test_call(self, spools, call):
        """A call gives what it gives on dascore's spool, one of files set to
        lazy[daso3], daso3's default for files (docs/deviations.md).
        """
        theirs, ours = spools
        if ours.spool_path is not None:
            ours = ours.set_backend("lazy[daso3]")
        super().test_call((theirs, ours), call)
