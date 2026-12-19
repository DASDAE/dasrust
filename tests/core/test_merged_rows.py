"""
A chunk's outputs of indexed files merged from their members' rows, as
dascore merges them, no member read as a patch; and the members loaded
instead under each condition dascore loads them under.
"""

import os
import tempfile
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore.utils.patch_assembly import PatchAssembler

import dasrust
from boundary import assert_same, both, run

STEP = np.timedelta64(10, "ms")
START = np.datetime64("2024-01-01T00:00:00", "ns")


def _patch(
    k: int, samples: int = 20, distance=None, unit="ns", **attrs
) -> dascore.Patch:
    """The k-th of consecutive patches along time."""
    time = START + np.arange(samples) * STEP + k * samples * STEP
    time = time.astype(f"datetime64[{unit}]")
    distance = np.arange(3.0) if distance is None else distance
    return dascore.Patch(
        data=np.arange(3 * samples, dtype=np.float32).reshape(3, samples) + 100 * k,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"station": "S1", **attrs},
    )


def _written(dc, root, patches) -> Path:
    """The patches written as DASDAE files in a folder of their own."""
    folder = Path(tempfile.mkdtemp(dir=root, prefix=dc.__name__))
    for k, patch in enumerate(patches):
        dascore.write(patch, folder / f"p{k}.h5", "DASDAE")
    return folder


def _indexed(dc, root, patches) -> "dascore.Spool":
    """The patches written as DASDAE files, indexed."""
    return dc.spool(_written(dc, root, patches)).update(progress=None)


def _outputs(dc, chunked, decoded: list) -> list:
    """A chunk's outputs, and for dasrust, how many files it decoded making them."""
    before = dasrust._engine.native_counts()[0]
    outputs = list(chunked)
    if dc is dasrust:
        decoded.append(dasrust._engine.native_counts()[0] - before)
    return outputs


def _union(dc, root):
    """Two indexed spools added together, chunked."""
    first, second = (
        _indexed(dc, root, [_patch(k) for k in ks]) for ks in ((0, 1), (2, 3))
    )
    return (first + second).chunk(time=None)


def _unions(dc, root):
    """Three indexed spools added together, a union of a union, chunked."""
    first, second, third = (
        _indexed(dc, root, [_patch(k) for k in ks]) for ks in ((0, 1), (2,), (3, 4))
    )
    return (first + second + third).chunk(time=None)


def _promoted(dc, root):
    """Members of three dtypes, promoted a member at a time as dascore does."""
    dtypes = ("int16", "uint16", "float32")
    patches = [
        _patch(k).new(data=_patch(k).data.astype(d)) for k, d in enumerate(dtypes)
    ]
    return _indexed(dc, root, patches).chunk(time=None)


def _one_file(dc, root):
    """A spool of one file holding every patch, chunked."""
    path = Path(tempfile.mkdtemp(dir=root, prefix=dc.__name__)) / "all.h5"
    dascore.write(dascore.spool([_patch(k) for k in range(3)]), path, "DASDAE")
    return dc.spool(path).chunk(time=None)


def _dtypes(dc, root):
    """Members of two dtypes, merged in the one both cast to."""
    patches = [_patch(k) for k in range(3)]
    patches[1] = patches[1].new(data=patches[1].data.astype(np.float64))
    return _indexed(dc, root, patches).chunk(time=None)


def _big_endian(dtype):
    """Members stored big-endian, merged in native byte order, as numpy joins
    them.
    """

    def chunked(dc, root):
        patches = [_patch(k) for k in range(3)]
        patches = [p.new(data=p.data.astype(dtype)) for p in patches]
        return _indexed(dc, root, patches).chunk(time=None)

    return chunked


def _hive(dc, root):
    """Files under a hive folder naming their station."""
    folder = Path(tempfile.mkdtemp(dir=root, prefix=dc.__name__)) / "station=S9"
    folder.mkdir()
    for k in range(3):
        dascore.write(_patch(k), folder / f"p{k}.h5", "DASDAE")
    return dc.spool(folder.parent).update(progress=None).chunk(time=None)


def _texts(dc, root):
    """Members holding text, read from their rows into memory; the files
    state histories, which a merge from rows keeps none of.
    """
    patches = [_patch(k, history=[f"made {k}"]) for k in range(3)]
    patches = [p.new(data=p.data.astype(str)) for p in patches]
    return _indexed(dc, root, patches).chunk(time=None)


def _stores(dc, root, touched=False):
    """Stores of a directory format, each a folder, indexed; their histories
    tell the routes apart.
    """
    folder = Path(tempfile.mkdtemp(dir=root, prefix=dc.__name__))
    for k in range(3):
        patch = _patch(k, history=[f"made {k}"])
        dascore.write(patch, folder / f"p{k}.zarr", "ZARR")
    spool = dc.spool(folder).update(progress=None)
    if touched:
        path = folder / "p1.zarr" / "zarr.json"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    return spool


def _no_ids(dc, root):
    """A merge with patch provenance off."""
    with dascore.config_context(patch_provenance="disabled"):
        return list(_indexed(dc, root, [_patch(k) for k in range(3)]).chunk(time=None))


# Each a chunk of indexed files the rows state, however they are held.
FROM_ROWS = {
    "a union of spools": _union,
    "a union of unions": _unions,
    "members promoted in order": _promoted,
    "one file of several patches": _one_file,
    "members of two dtypes": _dtypes,
    "big-endian members": _big_endian(">f8"),
    "big-endian complex members": _big_endian(">c16"),
    "hive attrs": _hive,
    "ids off": _no_ids,
    "text": _texts,
    "a directory format": lambda dc, root: _stores(dc, root).chunk(time=None),
}


class TestFromRows:
    """Members the rows state merge with no member loaded."""

    @pytest.mark.parametrize(
        "kwargs",
        [{"time": None}, {"time": 0.25}, {"time": 0.3, "overlap": 0.05}],
    )
    def test_outputs(self, tmp_path, kwargs):
        """Merged outputs, and outputs of one member beside them, as dascore's."""

        def run(dc):
            return list(
                _indexed(dc, tmp_path, [_patch(k) for k in range(3)]).chunk(**kwargs)
            )

        both(run)

    @pytest.mark.parametrize("kwargs", [{"time": None}, {"time": 0.25}])
    def test_times_in_another_unit(self, tmp_path, kwargs):
        """Files counting time in microseconds merge in microseconds."""
        decoded = []

        def run(dc):
            patches = [_patch(k, unit="us") for k in range(3)]
            return _outputs(
                dc, _indexed(dc, tmp_path, patches).chunk(**kwargs), decoded
            )

        both(run)
        assert decoded == [0] or kwargs["time"] is not None

    @pytest.mark.parametrize("why", list(FROM_ROWS))
    def test_sources(self, tmp_path, why):
        """Indexed files merge from their rows however the spool holds them."""
        decoded = []
        both(lambda dc: _outputs(dc, FROM_ROWS[why](dc, tmp_path), decoded))
        assert decoded == [0]

    def test_no_member_read(self, tmp_path):
        """Merging reads no member's metadata from its file."""
        spool = _indexed(dasrust, tmp_path, [_patch(k) for k in range(3)])
        before = dasrust._engine.native_counts()[0]
        (merged,) = spool.chunk(time=None)
        assert dasrust._engine.native_counts()[0] == before
        assert merged.data.shape == (3, 60)

    @pytest.mark.parametrize("kwargs", [{"time": None}, {"time": 0.25}])
    def test_same_as_loaded_members(self, tmp_path, monkeypatch, kwargs):
        """Where dascore's merges of the rows and of the loaded members
        agree, the rows' merge gives what the loaded members give.
        """
        plain = [_patch(k, distance=np.arange(3)) for k in range(3)]

        def chunked(dc):
            return list(_indexed(dc, tmp_path, plain).chunk(**kwargs))

        rows = run(chunked, dascore)
        monkeypatch.setattr(PatchAssembler, "_member_meta_from_index", lambda *_: None)
        loaded = run(chunked, dascore)
        assert_same(rows, loaded, provenance=False)
        assert_same(loaded, run(chunked, dasrust))


def _renamed(dc, root):
    """A spool whose second file moved after indexing, its ids cleared."""
    folder = _written(dc, root, [_patch(k) for k in range(3)])
    spool = dc.spool(folder).update(progress=None)
    os.rename(folder / "p1.h5", folder / "q1.h5")
    return spool.update(progress=None)


def _touched(dc, root):
    """A spool whose second file changed its time after indexing."""
    folder = _written(dc, root, [_patch(k) for k in range(3)])
    spool = dc.spool(folder).update(progress=None)
    path = folder / "p1.h5"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    return spool


def _with(dc, root, **changes):
    """A spool whose second patch is changed by `changes`' functions."""
    patches = [_patch(k) for k in range(3)]
    for name, change in changes.items():
        patches[1] = change(patches[1])
    return _indexed(dc, root, patches)


def _selected_part(dc, root, start):
    """A union of two indexed spools, the first selected from `start` on."""
    first, second = (
        _indexed(dc, root, [_patch(k) for k in ks]) for ks in ((0, 1), (2, 3))
    )
    return first.select(time=(START + start * STEP, None)) + second


def _every(dc, root, change):
    """A spool of the patches, each changed by `change`."""
    return _indexed(dc, root, [change(_patch(k)) for k in range(3)])


# Each a spool and what to chunk it by, under which dascore loads the members.
LOADED = {
    "attrs the index cannot hold": (
        lambda dc, root: _every(dc, root, lambda p: p.update_attrs(big=2**60 + 1)),
        {"time": None},
    ),
    "a moved file's cleared ids": (_renamed, {"time": None}),
    "a file changed since it was indexed": (_touched, {"time": None}),
    "a coordinate on another dimension": (
        lambda dc, root: _every(
            dc, root, lambda p: p.update_coords(latitude=("distance", np.arange(3.0)))
        ),
        {"time": None},
    ),
    "a selection on another dimension": (
        lambda dc, root: _indexed(dc, root, [_patch(k) for k in range(3)]).select(
            distance=(0.0, 1.0)
        ),
        {"time": None},
    ),
    "a cut under a selection on another dimension": (
        lambda dc, root: _indexed(dc, root, [_patch(k) for k in range(3)]).select(
            distance=(0.0, 1.0)
        ),
        {"time": 0.25},
    ),
    "a selection by samples": (
        lambda dc, root: _indexed(dc, root, [_patch(k) for k in range(3)]).select(
            time=(1, 19), samples=True
        ),
        {"time": None},
    ),
    "other data units": (
        lambda dc, root: _with(
            dc,
            root,
            units=lambda p: p.update_attrs(data_units="mm"),
        ),
        {"time": None, "conflict": "drop"},
    ),
    "axes in another order": (
        lambda dc, root: _with(
            dc, root, axes=lambda p: p.transpose("time", "distance")
        ),
        {"time": None},
    ),
    "a plan's outputs": (
        lambda dc, root: _indexed(dc, root, [_patch(k) for k in range(3)]).chunk(
            time=0.1
        ),
        {"distance": None},
    ),
    "patches in memory": (
        lambda dc, root: dc.spool([_patch(k) for k in range(3)]),
        {"time": None},
    ),
    "a union's part selected, its files whole": (
        lambda dc, root: _selected_part(dc, root, 0),
        {"time": None},
    ),
    "a union's part selected, its files cut": (
        lambda dc, root: _selected_part(dc, root, 5),
        {"time": None},
    ),
    "a store changed since it was indexed": (
        lambda dc, root: _stores(dc, root, touched=True),
        {"time": None},
    ),
}

# Conditions whose members decode no file natively: in memory, or in a
# format dascore's reader reads.
UNDECODED = {"patches in memory", "a store changed since it was indexed"}


class TestLoadedInstead:
    """Where a row cannot state its member, the members load as patches, as
    dascore loads them.
    """

    @pytest.mark.parametrize("why", list(LOADED))
    def test_condition(self, tmp_path, why):
        """Each condition sends the merge down the loading path."""
        make, kwargs = LOADED[why]
        decoded = []
        both(lambda dc: _outputs(dc, make(dc, tmp_path).chunk(**kwargs), decoded))
        assert decoded and (decoded[0] > 0 or why in UNDECODED)


def _mixed(k: int, dtype: str, labels=None) -> dascore.Patch:
    """The k-th patch with its data as dtype, on labels of time if given."""
    if labels is None:
        patch = _patch(k)
    else:
        patch = _patch(k, samples=len(labels))
        patch = patch.update_coords(time=START + np.asarray(labels) * STEP)
    return patch.new(data=patch.data.astype(dtype))


DTYPES = ("int16", "uint16", "float32")


class TestPromotedLoaded:
    """Members loaded as patches promote a member at a time where dascore
    streams them into one buffer, and together where it joins them whole.
    """

    def test_in_memory(self):
        """Patches in memory, streamed."""
        patches = [_mixed(k, d) for k, d in enumerate(DTYPES)]
        both(lambda dc: list(dc.spool(patches).chunk(time=None)))

    def test_files_loaded(self, tmp_path):
        """Files a selection by samples loads as patches, streamed."""

        def merged(dc):
            patches = [_mixed(k, d) for k, d in enumerate(DTYPES)]
            spool = _indexed(dc, tmp_path, patches).select(time=(0, 20), samples=True)
            return list(spool.chunk(time=None))

        both(merged)

    def test_no_step(self):
        """Overlapping members stating no step, whose merged size no row
        states, joined whole.
        """
        labels = ([0, 1, 3, 4], [4, 5, 7, 8], [8, 9, 11, 12])
        patches = [_mixed(0, d, x) for d, x in zip(DTYPES, labels, strict=True)]
        both(lambda dc: list(dc.spool(patches).chunk(time=None)))


class TestUnread:
    """A merged output reads no sample until its data are asked for."""

    @pytest.mark.parametrize("route", ["rows", "patches"])
    def test_until_its_data(self, tmp_path, route):
        """Merged from rows, or from members loaded under a sample selection."""
        spool = _indexed(dasrust, tmp_path, [_patch(k) for k in range(3)])
        spool = spool.set_backend(None)
        if route == "patches":
            spool = spool.select(time=(0, 20), samples=True)
        before = dasrust._engine.lazy_reads()
        (merged,) = spool.chunk(time=None)
        assert dasrust._engine.lazy_reads() == before
        assert merged.data.shape == (3, 60)
        assert dasrust._engine.lazy_reads() > before
