"""dascore's examples through dasrust give dasrust patches."""

import dascore
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import both


class TestExamples:
    """dasrust.examples is dascore's, its patches converted."""

    def test_named_example(self):
        """An example function gives a dasrust patch equal to dascore's."""
        both(lambda dc: dc.examples.ricker_moveout(velocity=0))

    def test_example_in_a_tuple(self):
        """A patch an example returns beside something else is converted too."""
        both(lambda dc: dc.examples.inventory_patch_pair()[0])

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc: dc.examples.diverse_spool(),
            lambda dc: dc.examples.random_spool(length=2, time_gap=1),
            lambda dc: dc.examples.sparse_dss_spool(),
        ],
    )
    def test_spool_example(self, make):
        """An example function's memory spool is dasrust's, its patches too."""
        spool = both(make).value
        assert isinstance(spool, dasrust.Spool)
        assert all(isinstance(p, dasrust.Patch) for p in spool)

    def test_directory_example(self, tmp_path):
        """random_directory_spool's files are indexed by dasrust."""
        made = iter(range(10))

        def make(dc):
            # a directory each run: the comparer reruns dascore for random ids
            path = tmp_path / str(next(made))
            return dc.examples.random_directory_spool(path, length=2)

        assert isinstance(both(make).value, dasrust.Spool)

    def test_directory_example_arguments(self, tmp_path):
        """A path given twice is refused before anything is written."""
        made = (tmp_path / "a", tmp_path / "b")
        both(lambda dc: dc.examples.random_directory_spool(made[0], path=made[1]))
        assert not any(x.exists() for x in made)

    def test_other_names(self):
        """What is not a function is dascore's own."""
        assert dasrust.examples.EXAMPLE_PATCHES is dascore.examples.EXAMPLE_PATCHES


class TestExampleSpool:
    """get_example_spool gives dasrust's spool, equal to dascore's."""

    @pytest.mark.parametrize("name", ["random_das", "diverse_das", "sparse_dss"])
    def test_memory(self, name):
        """A memory example's patches, converted."""
        spool = both(lambda dc: dc.get_example_spool(name)).value
        assert isinstance(spool, dasrust.Spool)
        assert all(isinstance(p, dasrust.Patch) for p in spool)

    def test_default_and_kwargs(self):
        """The default example, and kwargs passed to it."""
        both(lambda dc: dc.get_example_spool())
        both(lambda dc: dc.get_example_spool("random_das", length=2, time_gap=1))

    def test_directory(self, tmp_path):
        """A directory example, written and then indexed by dasrust alone."""
        made = iter(range(10))

        def spooled(dc):
            # a directory each run: the comparer reruns dascore for random ids
            path = tmp_path / str(next(made))
            path.mkdir()
            spool = dc.get_example_spool("random_directory_das", path=path, length=2)
            return len(spool), spool.get_contents(), list(spool)

        both(spooled)
        assert isinstance(
            dasrust.get_example_spool("random_directory_das"), dasrust.Spool
        )

    @pytest.mark.parametrize(
        "name", ["terra15_das_1_trimmed.hdf5", "example_dasdae_event_1.h5"]
    )
    def test_registry(self, name):
        """A registry file is spooled; a DASDAE one read first, pickles allowed."""
        spool = both(lambda dc: list(dc.get_example_spool(name))).value
        assert spool and all(isinstance(p, dasrust.Patch) for p in spool)

    def test_path_and_unknown(self, tmp_path):
        """Any other existing path is spooled; an unknown name is refused."""
        path = fetch("terra15_das_1_trimmed.hdf5")
        both(lambda dc: list(dc.get_example_spool(str(path))))
        assert isinstance(dasrust.get_example_spool(str(path)), dasrust.Spool)
        both(lambda dc: dc.get_example_spool("no_such_example"))

    def test_none_given(self):
        """A name given as None is not the default: dascore's error."""
        both(lambda dc: dc.get_example_spool(None, length=1))

    def test_examples_module(self):
        """The examples module gives the same function."""
        assert dasrust.examples.get_example_spool is dasrust.get_example_spool
