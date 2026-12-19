"""
The engine's HDF5 layer reads every registry file as h5py does.

Each attribute's value equals h5py's, or is one the engine declines
(h5py's `Empty`, compound and reference values); each group lists h5py's
members in h5py's order; each numeric dataset states h5py's dtype, chunks
and dascore's `stored_byte_layout`, and windows of it read h5py's values.
"""

import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch, fetcher
from dascore.utils.hdf5 import MAX_LAYOUT_CHUNKS, stored_byte_layout

from dasrust import _engine

SIGNATURE = b"\x89HDF\r\n\x1a\n"
# What a window read may cost a test: datasets larger read only a corner.
WHOLE_BYTES = 8_000_000


def _registry_h5():
    """The registry files that start with the HDF5 signature."""
    out = []
    for name in sorted(fetcher.registry):
        with open(fetch(name), "rb") as f:
            if f.read(8) == SIGNATURE:
                out.append(name)
    return out


FILES = _registry_h5()


def _declined_kind(value) -> bool:
    """Whether h5py's value is of a kind the engine leaves to h5py."""
    if isinstance(value, h5py.Empty):
        return True
    dtype = getattr(value, "dtype", None)
    return dtype is not None and (dtype.names is not None or dtype.hasobject)


def _same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype.hasobject:
            return a.tolist() == b.tolist()
        return bool(((a == b) | ((a != a) & (b != b))).all())
    if isinstance(a, np.generic):
        return a.dtype == b.dtype and bool(a == b or (a != a and b != b))
    return a == b


@pytest.fixture(scope="module", params=FILES)
def opened(request):
    """A registry file, through the engine and through h5py."""
    path = fetch(request.param)
    dump = _engine.h5_dump(path)
    assert isinstance(dump, dict), dump
    with h5py.File(path, "r") as h5:
        yield path, dump, h5


class TestValues:
    """Attributes and members are h5py's."""

    def test_attrs(self, opened):
        """Each attribute is h5py's value, or one of a kind declined."""
        _, dump, h5 = opened
        for at, entry in dump.items():
            assert "declined" not in entry, (at, entry)
            stored = h5[at].attrs
            assert sorted(entry["attrs"]) == sorted(stored.keys()), at
            for name, ours in entry["attrs"].items():
                theirs = stored[name]
                if ours is None:
                    assert _declined_kind(theirs), (at, name, theirs)
                else:
                    assert _same(theirs, ours), (at, name, theirs, ours)

    def test_members(self, opened):
        """Each group lists h5py's members, in h5py's order unless it tracks
        creation order, which the engine flags.
        """
        _, dump, h5 = opened
        for at, entry in dump.items():
            if entry["kind"] != "group":
                continue
            names = list(h5[at].keys())
            if entry["ordered"]:
                assert sorted(entry["members"]) == sorted(names), at
            else:
                assert entry["members"] == names, at


class TestLayouts:
    """Every numeric dataset's dtype, chunks and layout are h5py's."""

    def test_layouts(self, opened):
        """Layouts and chunks equal h5py's and `stored_byte_layout`'s."""
        _, dump, h5 = opened
        for at, entry in dump.items():
            if entry["kind"] != "dataset":
                continue
            dataset = h5[at]
            assert entry["shape"] == dataset.shape, at
            if dataset.dtype.kind not in "biuf":
                assert entry["layout"] is None, at
                continue
            assert entry["dtype"] == dataset.dtype.str, at
            expected = (stored_byte_layout(dataset), dataset.chunks)
            assert (entry["layout"], entry["chunks"]) == expected, at

    def test_max_chunks(self):
        """The plain layout's chunk limit is dascore's."""
        assert MAX_LAYOUT_CHUNKS == 1024


def _windows(shape, rng):
    """Whole, interior and empty windows of a shape."""
    whole = [(0, n) for n in shape]
    inner = []
    for n in shape:
        a = int(rng.integers(0, n)) if n else 0
        inner.append((a, int(rng.integers(a, n + 1)) if n else 0))
    return [whole, inner, [(0, 0), *whole[1:]]]


class TestReads:
    """Windows of every numeric dataset read h5py's values."""

    def test_windows(self, opened):
        """Whole, interior and empty windows equal h5py's slices."""
        path, dump, h5 = opened
        rng = np.random.default_rng(len(dump))
        for at, entry in dump.items():
            if entry["kind"] != "dataset" or not entry["numeric"]:
                continue
            dataset = h5[at]
            if not dataset.shape:
                continue
            if dataset.size * dataset.dtype.itemsize > WHOLE_BYTES:
                corner = [(0, min(n, 64)) for n in dataset.shape]
                cases = [corner]
            else:
                cases = _windows(dataset.shape, rng)
            for windows in cases:
                ours = _engine.h5_window(path, at, windows)
                theirs = dataset[tuple(slice(a, z) for a, z in windows)]
                assert not isinstance(ours, str), (at, ours)
                assert ours.dtype == theirs.dtype.newbyteorder("="), at
                assert ours.shape == theirs.shape, at
                assert np.array_equal(ours, theirs, equal_nan=True), (at, windows)
