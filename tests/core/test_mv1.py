"""
Boundary tests for the spool verbs completing the MVP slice (MV1): each
compares daso3 with dascore at the pin.
"""

import functools
import pickle
import shutil

import dascore
import numpy as np
import pytest
from dascore.backends import _BACKENDS, ArrayAPIBackend
from dascore.utils.namespace import SpoolNameSpace, _MethodNameSpace

import daso3
from boundary import both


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
    files for each library, so paths, stats and ids are alike.
    """
    pristine, work = root / "pristine", root / "work"
    if not pristine.exists():
        spool = dascore.get_example_spool()
        dascore.examples.spool_to_directory(spool, pristine)
        (pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work)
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

        def run(dc):
            one, two = (dc.spool([x]) for x in _halves(dc))
            numpy, dask = one.set_backend("numpy"), two.set_backend(kind())
            first = (one + numpy).backend, (numpy + one.set_backend("lazy")).backend
            return first, (numpy + dask).backend

        both(run)


@functools.cache
def _wacky_patches():
    """Patches with uneven, descending or even labels, drawn once."""
    wacky = dascore.get_example_patch("wacky_dim_coords_patch")  # random labels
    return wacky, wacky.flip("time"), dascore.get_example_patch()


def _wacky(dc, where, root):
    """A spool of the patches of uneven, descending or even labels."""
    patches = _wacky_patches()
    if where == "memory":
        own = daso3._engine.from_dascore if dc is daso3 else lambda x: x
        return dc.spool([own(x) for x in patches])
    pristine, work = root / "wacky", root / "wacky_work"
    if not pristine.exists():
        for k, patch in enumerate(patches):
            path = pristine / f"{k}.h5"
            dascore.write(patch.update_attrs(tag=str(k)), path, "DASDAE")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work)
    return dc.spool(work).update(progress=None)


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
