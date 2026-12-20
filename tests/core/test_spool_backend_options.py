"""
Boundary tests for the spool verbs completing the MVP slice (MV1): each
compares dasrust with dascore at the pin.
"""

import functools
import pickle
import shutil

import dascore
import numpy as np
import pytest
from dascore.backends import _BACKENDS, ArrayAPIBackend
from dascore.utils.namespace import SpoolNameSpace, _MethodNameSpace

import dasrust
from boundary import both
from core.spool_cases import _read_now


def _fresh(root):
    """A directory of one patch, a text file and a damaged file, made anew."""
    path = root / "work"
    shutil.rmtree(path, ignore_errors=True)
    (path / "sub").mkdir(parents=True)
    dascore.get_example_patch().io.write(path / "patch.h5", "dasdae")
    (path / "README.txt").write_text("not fiber data")
    (path / "sub" / "bad.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + b"0" * 30)
    return path


class TestNamespaces:
    """A spool namespace registered with dascore is the class's."""

    @pytest.fixture
    def registered(self):
        """A namespace counting the spool's patches, removed after."""

        class Count(SpoolNameSpace):
            name = "mv1_count"

            def patches(self):
                return len(self)

        yield Count
        with _MethodNameSpace._registry_lock:
            del _MethodNameSpace._registry[Count.entry_point_group][Count.name]

    def test_registry(self, registered):
        """The class lists what dascore's registry holds for spools."""
        both(lambda dc: dict(dc.Spool.get_registered_namespaces()))
        assert registered.name in dascore.Spool.get_registered_namespaces()

    def test_on_a_spool(self, registered):
        """A spool's namespace runs on it."""
        both(lambda dc: dc.spool([dc.get_example_patch()]).mv1_count.patches())


class TestUnreadSources:
    """The files a directory's walk got no patches from."""

    @pytest.mark.parametrize(
        "how",
        [
            lambda s: s,
            lambda s: s.update(progress=None),
            lambda s: s.select(tag="nothing"),
            lambda s: s[0:0],
            lambda s: s.chunk(time=None),
            lambda s: s + s,
        ],
    )
    def test_directory(self, tmp_path, how):
        """A directory spool and its views list them; plans and unions none."""
        both(lambda dc: how(dc.spool(_fresh(tmp_path))).get_unread_sources())

    def test_others(self, tmp_path):
        """A spool of a file or of patches lists none."""
        path = _fresh(tmp_path) / "patch.h5"
        both(lambda dc: dc.spool(path).get_unread_sources())
        both(lambda dc: dc.spool([dc.get_example_patch()]).get_unread_sources())


def _halves(dc, second_on=None):
    """The example patch in two halves along time, the second's data made
    by `second_on` where given.
    """
    patch = dc.get_example_patch()
    time = patch.get_coord("time")
    first = patch.select(time=(None, time[50]))
    second = patch.select(time=(time[51], None))
    if second_on is not None:
        second = second.update(data=second_on(np.asarray(second.data)))
    return first, second


def _directory(dc, root):
    """A spool of the example spool's files, copied afresh from the same
    files for each library, so paths, stats and ids are alike. An index the
    other library's result still holds open stays there on Windows.
    """
    pristine, work = root / "pristine", root / "work"
    if not pristine.exists():
        spool = dascore.get_example_spool()
        dascore.examples.spool_to_directory(spool, pristine)
        (pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work, dirs_exist_ok=True)
    return dc.spool(work).update(progress=None)


@pytest.fixture
def dask_backend():
    """A backend of dask arrays, registered for the test alone."""
    dask = pytest.importorskip("dask.array")

    class Dask(ArrayAPIBackend):
        name = "mv1_dask"
        array_type = "dask.array.Array"
        module = "dask.array"

    yield Dask, dask
    _BACKENDS.pop(Dask.name)


VIEWS = {
    "select": lambda s: s.select(time=(None, "2020-01-03T00:00:05")),
    "sort": lambda s: s.sort("time"),
    "slice": lambda s: s[1:],
    "chunk": lambda s: s.chunk(time=3),
    "concatenate": lambda s: s.concatenate(time=None),
    "split": lambda s: next(iter(s.split(size=1))),
}


class TestSetBackend:
    """A spool set to a backend hands its patches out on it (#1737)."""

    @pytest.mark.parametrize("backend", ["numpy", "lazy", None])
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_handed_out(self, tmp_path, backend, where):
        """Each patch, by position or iteration, is on the backend."""

        def run(dc):
            spool = dc.get_example_spool()
            if where == "directory":
                spool = _directory(dc, tmp_path)
            out = spool.set_backend(backend)
            return out.backend, out, out[0].backend, out[-1].load()

        both(run)

    @pytest.mark.parametrize("name", sorted(VIEWS))
    def test_views_keep_it(self, tmp_path, name):
        """Every view and plan of the spool keeps its backend."""

        def run(dc):
            out = VIEWS[name](_directory(dc, tmp_path).set_backend("numpy"))
            return out.backend, out

        both(run)

    def test_refused(self):
        """A name nothing registered is refused at once."""
        both(lambda dc: dc.get_example_spool().set_backend("dask"))
        both(lambda dc: dc.get_example_spool().set_backend("lazy[lazy]"))

    def test_load(self, tmp_path):
        """A lazy spool loads onto the backend it computes on."""
        both(lambda dc: _directory(dc, tmp_path).set_backend("lazy").load())

    def test_equality_and_pickle(self, tmp_path):
        """Spools on different backends differ; a pickle keeps it."""

        def run(dc):
            spool = _directory(dc, tmp_path)
            numpy = spool.set_backend("numpy")
            again = pickle.loads(pickle.dumps(numpy))
            return spool == numpy, numpy == numpy.set_backend("numpy"), again.backend

        both(run)

    def test_members_put_on_it_first(self, dask_backend):
        """Members of other libraries are put on the spool's before joining."""
        _, dask = dask_backend

        def run(dc):
            spool = dc.spool(_halves(dc, dask.from_array))
            return spool.set_backend("numpy").chunk(time=None)[0]

        both(run)

    def test_union(self, dask_backend):
        """A union is on its operands' first backend; mixed libraries raise."""
        kind, _ = dask_backend

        def spools(dc):
            one, two = (dc.spool([x]) for x in _halves(dc))
            return one, one.set_backend("numpy"), two.set_backend(kind())

        def first(dc):
            one, numpy, _ = spools(dc)
            return (one + numpy).backend, (numpy + one.set_backend("lazy")).backend

        both(first)
        out = both(lambda dc: (spools(dc)[1] + spools(dc)[2]).backend)
        assert out.error is not None


@functools.cache
def _wacky_patches():
    """Patches with uneven, descending or even labels, drawn once."""
    wacky = dascore.get_example_patch("wacky_dim_coords_patch")  # random labels
    return wacky, wacky.flip("time"), dascore.get_example_patch()


def _wacky_dir(root):
    """The uneven patches' files, copied afresh, with no index."""
    pristine, work = root / "wacky", root / "wacky_work"
    if not pristine.exists():
        for k, patch in enumerate(_wacky_patches()):
            path = pristine / f"{k}.h5"
            dascore.write(patch.update_attrs(tag=str(k)), path, "DASDAE")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work, dirs_exist_ok=True)
    return work


def _wacky(dc, where, root):
    """A spool of the patches of uneven, descending or even labels."""
    if where == "memory":
        own = dasrust._engine.from_dascore if dc is dasrust else lambda x: x
        return dc.spool([own(x) for x in _wacky_patches()])
    return dc.spool(_wacky_dir(root)).update(progress=None)


SNAPS = {
    "time": lambda s: s.snap_coords("time"),
    "all": lambda s: s.snap_coords(),
    "reverse": lambda s: s.snap_coords("time", reverse=True),
    "step": lambda s: s.snap_coords("distance", step=2),
    "shift": lambda s: s.snap_coords("time", max_shift=0.01),
    "unknown": lambda s: s.snap_coords("nothing"),
    "selected": lambda s: s.select(time=(None, "2020-01-03T00:00:05")).snap_coords(),
    "chunked": lambda s: s.snap_coords("time").chunk(time=None),
    "then_selected": lambda s: s.snap_coords("time").select(distance=(10, 100)),
}


class TestSnapCoords:
    """Each patch snapped alone as it loads, its row stating the snap."""

    @pytest.mark.parametrize("name", sorted(SNAPS))
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_snapped(self, tmp_path, where, name):
        """The snapped spool's contents and patches."""
        both(lambda dc: SNAPS[name](_wacky(dc, where, tmp_path)))

    def test_equality_and_pickle(self, tmp_path):
        """A snapped spool differs from its source; a pickle snaps too."""

        def run(dc):
            spool = _wacky(dc, "directory", tmp_path)
            snapped = spool.snap_coords("time")
            again = pickle.loads(pickle.dumps(snapped))
            return snapped == spool, snapped == again, again

        both(run)


def _options_area(root):
    """The example spool's files and an empty side folder, made anew, so
    each library starts from the same files.
    """
    pristine, work, side = root / "pristine", root / "work", root / "side"
    if not pristine.exists():
        dascore.examples.spool_to_directory(dascore.get_example_spool(), pristine)
        (pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
    for folder in (work, side):
        shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(pristine, work)
    side.mkdir()
    return work, side


def _file(work):
    return sorted(work.rglob("*.hdf5"))[0]


def _read_only(dc, work, **kwargs):
    """The directory's index built, then opened read-only."""
    index = work / ".read_only.sqlite3"
    dc.spool(work, index=index).update(progress=None)
    return dc.spool(index=index, **kwargs)


OPTIONS = {
    "snap_false": lambda dc, w, s: _read_now(dc.spool(w, snap=False)),
    "snap_time": lambda dc, w, s: _read_now(dc.spool(w, snap="time")),
    "snap_changed": lambda dc, w, s: (
        len(dc.spool(w, snap="time")),
        _read_now(dc.spool(w)),
    ),
    "dir_unknown": lambda dc, w, s: dc.spool(w, file_format="DASDAE"),
    "index": lambda dc, w, s: (
        _read_now(dc.spool(w, index=s / "index.sqlite3")),
        sorted(x.name for x in s.iterdir()),
        (w / f".{dc.__name__}_index.sqlite3").exists(),
    ),
    "index_path": lambda dc, w, s: _read_now(dc.spool(w, index_path=s / "i.sqlite3")),
    "index_and_path": lambda dc, w, s: dc.spool(w, index=s / "a", index_path=s / "b"),
    "read_only": lambda dc, w, s: _read_now(_read_only(dc, w)),
    "read_only_unread": lambda dc, w, s: _read_only(dc, w).get_unread_sources(),
    "read_only_update": lambda dc, w, s: _read_only(dc, w).update(),
    "read_only_snap": lambda dc, w, s: _read_only(dc, w, snap="time"),
    "read_only_missing": lambda dc, w, s: dc.spool(index=s / "none.sqlite3"),
    "index_of_patch": lambda dc, w, s: dc.spool(dc.get_example_patch(), index=s / "i"),
    "index_of_file": lambda dc, w, s: dc.spool(_file(w), index=s / "i"),
    "index_unknown": lambda dc, w, s: dc.spool(w, index=s / "i", bogus=1),
    "file_format": lambda dc, w, s: _read_now(
        dc.spool(_file(w), file_format="DASDAE", file_version="1")
    ),
    "file_wrong": lambda dc, w, s: dc.spool(_file(w), file_format="TDMS"),
    "file_snap": lambda dc, w, s: _read_now(dc.spool(_file(w), snap=False)),
    "file_update": lambda dc, w, s: _read_now(dc.spool(_file(w), snap=False).update()),
    "patch": lambda dc, w, s: dc.spool(dc.get_example_patch(), snap=False),
    "patches": lambda dc, w, s: dc.spool([dc.get_example_patch()], snap=False),
    "paths": lambda dc, w, s: _read_now(dc.spool([_file(w)], file_format="DASDAE")),
    "nothing": lambda dc, w, s: dc.spool(None, snap=False),
}


class TestSpoolOptions:
    """dc.spool's index and options, as dascore's dispatch passes them on."""

    @pytest.mark.parametrize("name", sorted(OPTIONS))
    def test_option(self, tmp_path, name):
        """Each option, or its refusal."""

        def run(dc):
            work, side = _options_area(tmp_path)
            with dascore.config_context(directory_index_map_dir=side / "map"):
                return OPTIONS[name](dc, work, side)

        both(run)

    @pytest.mark.parametrize("how", ["snap", "read_only"])
    def test_pickle(self, tmp_path, how):
        """A pickle reopens the directory as it was opened."""

        def run(dc):
            work, _ = _options_area(tmp_path)
            spool = dc.spool(work, snap=False).update(progress=None)
            if how == "read_only":
                spool = dc.spool(
                    index=work / f".{dc.__name__}_index.sqlite3", snap=False
                )
            again = [pickle.loads(pickle.dumps(x)) for x in (spool, spool[1:])]
            return [_read_now(x) for x in again]

        both(run)

    @pytest.mark.parametrize("snap", [None, "time", False])
    def test_uneven_files_under_a_snap(self, tmp_path, snap):
        """Files of uneven labels are scanned and read under the snap given."""
        both(lambda dc: _read_now(dc.spool(_wacky_dir(tmp_path), snap=snap)))


def _uneven(dc):
    """A spool of one patch whose distance labels are off a step."""
    patch = dc.get_example_patch().select(distance=(0, 2), samples=True)
    return dc.spool([patch.update_coords(distance=[0.0, 1.1, 2.0])])


class TestReviewMv1:
    """The counterpart review's accepted findings, each against dascore."""

    def test_snap_of_a_snap(self):
        """A second snap reads the coordinates the first one states."""
        both(
            lambda dc: (
                _uneven(dc)
                .snap_coords("distance", step=1)
                .snap_coords("distance", step=1, max_shift=0)
            )
        )

    def test_snaps_compare_as_they_load(self):
        """Spools snapped differently are not equal; alike, they are."""

        def run(dc):
            spool = dc.spool([dc.get_example_patch()])
            one, two = spool.snap_coords("distance"), spool.snap_coords("distance")
            return one == spool.snap_coords("distance", reverse=True), one == two

        both(run)

    def test_computed_spools_refuse_updates(self, tmp_path):
        """A snapped, chunked or added spool is no root to update."""

        def run(dc):
            spool = _directory(dc, tmp_path)
            made = [spool.snap_coords("time"), spool.chunk(time=None), spool + spool]
            return [run_it(x.update) for x in made]

        def run_it(call):
            try:
                call()
            except Exception as exc:
                return type(exc).__name__, str(exc)
            return "updated"

        both(run)

    def test_paths(self, tmp_path):
        """Snapped and restated views keep the spool's path; read-only has none."""

        def run(dc):
            spool = _directory(dc, tmp_path)
            restated = spool.select(time=(None, "2020-01-03T00:00:05")).load_coords(
                "time"
            )
            read_only = dc.spool(
                index=spool.spool_path / f".{dc.__name__}_index.sqlite3"
            )
            return (
                spool.snap_coords("time").spool_path,
                restated.spool_path,
                read_only.spool_path,
            )

        both(run)

    def test_pickle_keeps_a_custom_index(self, tmp_path):
        """A directory indexed elsewhere reopens from that index."""

        def run(dc):
            work, side = _options_area(tmp_path)
            with dascore.config_context(directory_index_map_dir=side / "map"):
                first = sorted(work.rglob("*.hdf5"))[0]
                dc.spool(work).update(progress=None)
                shutil.copy2(first, work / "extra.hdf5")
                spool = dc.spool(work, index=side / "custom.sqlite3").update(
                    progress=None
                )
                return len(pickle.loads(pickle.dumps(spool)))

        both(run)

    def test_pickle_keeps_max_shift(self, tmp_path):
        """A read-only spool opened under another max_shift reopens under it."""

        def run(dc):
            work, _ = _options_area(tmp_path)
            with dascore.config_context(max_shift=0.1):
                dc.spool(work).update(progress=None)
                spool = dc.spool(index=work / f".{dc.__name__}_index.sqlite3")
                dumped = pickle.dumps(spool)
            return _read_now(pickle.loads(dumped))

        both(run)
