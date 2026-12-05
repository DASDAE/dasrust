"""
The spool area reviews' findings (`.scratch/review-astra-2/spool-*.md`,
R3a), each a case that failed before its fix.
"""

import re
import threading
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore._lazy.recipe import Recipe
from dascore.core.source import ArraySource

from boundary import both

# a bound past an i64, which a slice clips to the coordinate
FAR = (0, 2**63), (-(2**63) - 1, None), (0, 2**64), (2**64, None), (None, -(2**70))


def _line(dc, n=5):
    return dc.Patch(data=np.arange(n), coords={"x": np.arange(n)}, dims=("x",))


class TestChunk:
    """spool-chunk.md."""

    def test_mixed_dask_members_merge_lazily(self):
        """Members of several dtypes a stream merges are cast where they are."""
        dask = pytest.importorskip("dask")
        da = pytest.importorskip("dask.array")

        def merged(dc):
            hits = []

            def make(dtype):
                hits.append(dtype)
                return np.arange(3, dtype=dtype)

            patches = [
                dc.Patch(
                    data=da.from_delayed(dask.delayed(make)(d), shape=(3,), dtype=d),
                    coords={"time": np.arange(3) + 3 * i},
                    dims=("time",),
                )
                for i, d in enumerate(("int32", "float32"))
            ]
            out = dc.spool(patches).chunk(time=None)[0]
            read = list(hits)
            return type(out._data).__module__, read, np.asarray(out.data).tolist()

        assert both(merged).value[1] == []

    def test_concurrent_first_splits(self):
        """A second caller while the first starts the split is refused, as a
        generator already executing refuses it.
        """

        def split(dc):
            entered, release = threading.Event(), threading.Event()

            class Size(int):
                def __float__(self):
                    if threading.current_thread().name == "first":
                        entered.set()
                        assert release.wait(5)
                    return 1.0

            patches = [_line(dc, 1).update_attrs(tag=str(i)) for i in range(3)]
            iterator = dc.spool(patches).split(size=Size(1))
            results = []

            def take(label):
                try:
                    results.append((label, len(next(iterator))))
                except ValueError as e:
                    results.append((label, str(e)))

            first = threading.Thread(target=take, args=("first",), name="first")
            first.start()
            assert entered.wait(5)
            take("second")
            release.set()
            first.join(5)
            return results

        assert both(split).value[0] == ("second", "generator already executing")

    def test_overlap_truth_error(self):
        """An overlap without one truth value raises its own error."""
        both(
            lambda dc: dc.spool([_line(dc, 10)]).chunk(x=None, overlap=np.array([0, 1]))
        )


class TestSelect:
    """spool-select.md."""

    def test_a_regex_sees_an_update(self, tmp_path):
        """A view selected by a pattern matches the texts an update adds."""

        def updated(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            first = _line(dascore).update_attrs(station="AA")
            dascore.write(first, folder / "a.h5", "DASDAE")
            root = dc.spool(folder).update()
            view = root.select(station=re.compile("^A"))
            assert len(view) == 1
            later = _line(dascore).update_attrs(station="AB")
            dascore.write(later, folder / "b.h5", "DASDAE")
            root.update()
            return sorted(view.get_contents()["station"])

        assert both(updated).value == ["AA", "AB"]

    @pytest.mark.parametrize("ends", FAR, ids=str)
    def test_samples_past_an_i64(self, ends):
        """Sample bounds past an i64 clip to the patch."""
        both(lambda dc: dc.spool([_line(dc)]).select(x=ends, samples=True))


class TestCore:
    """spool-core.md."""

    def test_a_file_uri(self, tmp_path):
        """A file URI reads as its path, and a missing one is named as given."""
        path = Path(dascore.utils.downloader.fetch("example_dasdae_event_1.h5"))
        both(lambda dc: dc.spool(path.as_uri()))
        both(lambda dc: dc.spool((tmp_path / "missing.h5").as_uri()))

    @pytest.mark.parametrize("shape", [(1 << 32, 1 << 31), (1 << 32, 1 << 32)])
    def test_a_data_size_past_an_index(self, shape):
        """A size an index cannot store is refused, as dascore's index
        refuses it, not wrapped.
        """

        def contents(dc):
            recipe = Recipe.from_source(ArraySource.full(shape, 0, dtype="uint8"))
            coords = {d: dc.get_coord(shape=n) for d, n in zip(("x", "y"), shape)}
            patch = dc.Patch(data=recipe, coords=coords, dims=("x", "y"))
            return dc.spool([patch]).get_contents()

        both(contents)

    def test_a_subclass_keeps_its_attributes(self):
        """A sorted view of a subclass keeps what its constructor set."""

        def sorted_view(dc):
            class Named(dc.Spool):
                def __init__(self, data=None):
                    super().__init__(data)
                    self.label = "survey"

            return Named([_line(dc)]).sort("x").label

        assert both(sorted_view).value == "survey"

    @pytest.mark.parametrize("name", ["get_gaps", "get_coverage"])
    def test_on_missing_dim_of_none(self, name):
        """An explicit None is refused."""

        def report(dc):
            spool = dc.spool([_line(dc)])
            return getattr(spool, name)("x", on_missing_dim=None)

        both(report)

    @pytest.mark.parametrize("key", [2**63, -(2**63) - 1, 2**100])
    def test_a_position_past_an_i64(self, key):
        """A position past an i64 is out of bounds."""
        both(lambda dc: dc.spool([_line(dc)])[key])
