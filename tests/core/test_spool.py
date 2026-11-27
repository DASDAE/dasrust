"""daso3's Spool: dascore's index opened by the engine, and the surface."""

import copy
import hashlib
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import dascore
import numpy as np
import pytest

import daso3
from boundary import both
from core.spool_cases import _read_now


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    """A directory of dascore's example spool, indexed by dascore, a copy each."""
    root = tmp_path_factory.mktemp("indexed")
    source = dascore.examples.spool_to_directory(
        dascore.get_example_spool("diverse_das"), root / "dascore"
    )
    dascore.spool(source).update(progress=None)
    shutil.copytree(source, root / "daso3")
    return {"dascore": source, "daso3": root / "daso3"}


class TestOpen:
    """daso3 opens an index dascore built, rescanning nothing."""

    def test_unchanged(self, indexed):
        """Opening, selecting and reading leave the index file as it was."""
        index = indexed["daso3"] / ".dascore_index.sqlite3"
        before = (_digest(index), index.stat().st_mtime_ns)
        spool = daso3.spool(indexed["daso3"])
        spool.select(time=(None, "2020-01-03T00:00:10")).get_contents()
        list(spool[:2])
        assert (_digest(index), index.stat().st_mtime_ns) == before

    def test_same_contents(self, indexed):
        """The spool shows what dascore's does: rows, frame and patches."""
        both(lambda dc: dc.spool(indexed[dc.__name__]))

    @pytest.mark.parametrize(
        "query",
        [
            {"tag": "some*"},
            {"station": ["wayout", "nowhere"]},
            {"time": ("2020-01-03T00:00:01", "2020-01-03T00:00:20")},
            {"distance": (100, 200)},
        ],
    )
    def test_select(self, indexed, query):
        """A selection on the index, as dascore's."""
        both(lambda dc: dc.spool(indexed[dc.__name__]).select(**query))


def _master(path):
    """The schema a file states, rowpages aside."""
    with closing(sqlite3.connect(path)) as con:
        rows = con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master")
        return sorted(rows.fetchall())


class TestSchema:
    """daso3 makes the schema dascore makes, triggers included."""

    def test_sqlite_master(self, tmp_path):
        """A new index of each library states the same tables and triggers."""
        theirs = tmp_path / "dascore.sqlite3"
        code = (
            "from dascore.io.index.backend import get_backend;"
            f"get_backend({str(theirs)!r}).close()"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
        (tmp_path / "data").mkdir()
        assert len(daso3.spool(tmp_path / "data")) == 0
        ours = tmp_path / "data" / ".dascore_index.sqlite3"
        assert _master(ours) == _master(theirs)


class TestSurface:
    """The class is a spool by dascore's interface, with daso3's verbs alone."""

    def test_interface(self):
        """The interface accepts the spool; dascore's concrete class does not."""
        spool = daso3.spool([daso3.get_example_patch()])
        assert isinstance(spool, dascore.BaseSpool) and isinstance(spool, daso3.Spool)
        assert not isinstance(spool, dascore.Spool)
        assert dascore.spool(spool) is spool

    def test_no_dascore_verb_inherited(self):
        """A verb daso3 does not make is missing, not dascore's."""
        assert dascore.Spool not in daso3.Spool.__mro__
        spool = daso3.spool(daso3.get_example_patch())
        verbs = {x for x in dir(dascore.Spool) if not x.startswith("_")}
        for name in verbs - set(dir(daso3.Spool)):
            assert not hasattr(spool, name), name


# a value no attr kind holds, the same object for both libraries' messages
_ODD = object()


def _patches(dc):
    return [
        dc.Patch(
            data=np.zeros((2, 3)),
            coords={"distance": [0.0, 1.0], "time": np.arange(3) + 10 * i},
            dims=("distance", "time"),
        ).update_attrs(tag=tag)
        for i, tag in enumerate(["a", "b", "a"])
    ]


class TestMemory:
    """A spool of patches in memory, against dascore's."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: s,
            lambda s: s.select(tag="a"),
            lambda s: s.select(time=(1, 12)),
            lambda s: s.select(time=(1, 2), samples=True),
            lambda s: s.select(time=(1, None), relative=True),
            lambda s: s.unselect(tag="a"),
            lambda s: s.sort("tag"),
            lambda s: s[1],
            lambda s: s[-1],
            lambda s: s[1:],
            lambda s: s[np.array([True, False, True])],
            lambda s: s[[2, 0]],
        ],
    )
    def test_operation(self, call):
        """Each operation, as dascore's."""
        both(lambda dc: call(dc.spool(_patches(dc))))

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: s.select(nothing=1),
            lambda s: s.select(tag=_ODD).get_contents(),
            lambda s: s.select(tag="a", samples=True),
            lambda s: s.select(time=(3, 1)).get_contents(),
            lambda s: s.sort("nothing"),
            lambda s: s[10],
            lambda s: s[np.array([True])],
            lambda s: s.unselect(time=(1, 2)),
            lambda s: s.unselect(),
        ],
    )
    def test_refusals(self, call):
        """What dascore refuses, daso3 refuses alike."""
        both(lambda dc: call(dc.spool(_patches(dc))))

    def test_reads_before_and_after_its_rows(self):
        """Length, reads by position and iteration give the patches as
        given, each instance once, before the rows are built and after.
        """

        def reads(dc):
            patches = _patches(dc)
            spool = dc.spool([patches[2], patches[0], patches[2], patches[1]])
            cold = [len(spool), spool[0], spool[-1], list(spool)]
            spool.get_contents()
            return [*cold, len(spool), spool[0], spool[-1], list(spool)]

        both(reads)
        patches = _patches(daso3)
        spool = daso3.spool(patches[::-1])
        assert spool[0] is patches[-1]
        assert all(x is y for x, y in zip(spool, patches[::-1], strict=True))

    def test_spool_refusals(self):
        """spool() refuses what dascore's refuses, a non-patch after patches
        too.
        """
        both(lambda dc: dc.spool())
        both(lambda dc: dc.spool([1, 2]))
        both(lambda dc: dc.spool([*_patches(dc), dascore.get_example_patch(), 1]))
        # refused before a patch daso3 cannot hold is converted
        coords = {"x": np.arange(3, dtype=np.longdouble)}
        held = dascore.Patch(data=np.zeros(3), coords=coords, dims=("x",))
        both(lambda dc: dc.spool([held, 1]))

    def test_copies_of_an_instance(self):
        """Copies sharing an instance's id are one patch, the last given
        standing for it in the first's place.
        """

        def given(dc):
            first, other = _patches(dc)[:2]
            copied = copy.deepcopy(first).update_attrs(tag="c")
            copied._instance_id = first._instance_id
            spool = dc.spool([first, other, copied])
            return len(spool), spool[0] is copied, spool.get_contents(), list(spool)

        both(given)

    def test_dascore_patches_keep_their_identity(self):
        """Patches of dascore's given twice are one patch in a union, and the
        contents name each as dascore's spool names it.
        """
        patches = list(dascore.get_example_spool("random_das"))

        def given(dc):
            spool = dc.spool(patches)
            return len(spool + dc.spool(patches[:1])), spool.get_contents()

        both(given)


class TestMemoryUnits:
    """Memory attrs whose units do not convert stay out of their column."""

    def test_memory_attr_units(self):
        """As an index of the patches holds them, with dascore's warning."""

        def run(dc):
            q = dascore.get_quantity
            patches = [
                dc.get_example_patch().update_attrs(resolution=q(f"2 {u}"))
                for u in ["m", "s", "km"]
            ]
            spool = dc.spool(patches)
            return spool.get_contents(), spool.select(resolution=(0, 3)).get_contents()

        both(run)


def _one(dc, coords, dims, **attrs):
    shape = tuple(len(coords[d]) for d in dims)
    patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=dims)
    return patch.update_attrs(**attrs) if attrs else patch


class TestReview:
    """Differences the D3a review found, each against dascore."""

    def test_samples_keep_nanoseconds(self):
        """A sample range counts nanosecond grids exactly."""
        time = np.datetime64("2024-01-02", "ns") + np.arange(10)
        both(
            lambda dc: dc.spool([_one(dc, {"time": time}, ("time",))]).select(
                time=(-2, None), samples=True
            )
        )

    def test_samples_on_a_fractional_grid(self):
        """An open-ended sample range ends on a fractional grid's last sample."""
        from fractions import Fraction  # noqa: PLC0415

        def run(dc):
            start = np.datetime64(0, "ns")
            time = dc.get_coord(start=start, shape=(2,), step=Fraction(1, 1024))
            patch = dc.Patch(data=np.zeros(2), coords={"time": time}, dims=("time",))
            spool = dc.spool([patch])
            return [spool.select(time=x, samples=True) for x in [(0, None), (-1, None)]]

        both(run)

    def test_repeated_dascore_patch(self):
        """One dascore patch given twice is one patch of the spool."""
        patch = dascore.get_example_patch()
        assert len(daso3.spool([patch, patch])) == len(dascore.spool([patch, patch]))

    def test_boolean_bounds(self):
        """Boolean range bounds fail when read, as dascore's do."""
        coords = {"x": np.arange(3.0)}
        both(
            lambda dc: (
                dc.spool([_one(dc, coords, ("x",))])
                .select(x=(False, True))
                .get_contents()
            )
        )

    def test_collision_warning_reenters(self):
        """A warning handler reading the spool again does not hang."""
        code = (
            "import warnings, numpy as np, daso3\n"
            "c = {'x': np.arange(3)}\n"
            "p = daso3.Patch(data=np.zeros(3), coords=c, dims=('x',))\n"
            "s = daso3.spool([p.update_attrs(x_min=99.0)])\n"
            "def show(*a, **k):\n"
            "    s.select(x=(0, 5)).get_contents()\n"
            "warnings.showwarning = show\n"
            "s.get_contents()\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


class Area:
    """
    One directory both libraries run in, in turn: each run starts it again
    from the same files, so paths, stats and ids are the same for both.
    """

    def __init__(self, root: Path):
        self.root = root
        self.pristine = dascore.examples.spool_to_directory(
            dascore.get_example_spool("diverse_das"), root / "pristine"
        )
        (self.pristine / ".dascore_index.sqlite3").unlink(missing_ok=True)
        self.files = root / "files"
        for name in ("a", "b", "c"):
            _write_one(self.files / f"{name}.h5")

    def reset(self) -> Path:
        """The directory, as the pristine files."""
        work = self.root / "work"
        shutil.rmtree(work, ignore_errors=True)
        return Path(shutil.copytree(self.pristine, work))

    def add(self, name: str, to: Path) -> Path:
        """Copy one of the prepared files to a path, its stats kept."""
        to.parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy2(self.files / f"{name}.h5", to))


def _write_one(path, **attrs):
    """One small DASDAE file of the example patch."""
    patch = dascore.get_example_patch()
    patch = patch.update_attrs(**attrs) if attrs else patch
    path.parent.mkdir(parents=True, exist_ok=True)
    dascore.write(patch, path, "DASDAE")
    return path


@pytest.fixture
def area(tmp_path):
    """A directory for both libraries to run in, in turn."""
    return Area(tmp_path)


class TestIndexing:
    """daso3 indexes a directory and keeps it current, as dascore does."""

    def test_fresh_directory(self, area):
        """A directory no index covers is indexed when first read."""
        both(lambda dc: _read_now(dc.spool(area.reset())))

    def test_update_after_edits(self, area):
        """Added, removed and renamed files, then an update."""

        def run(dc):
            path = area.reset()
            spool = dc.spool(path)
            len(spool)
            files = sorted(path.rglob("*.hdf5"))
            files[0].unlink()
            files[1].rename(files[1].with_name("renamed.hdf5"))
            area.add("a", path / "station=new" / "added.h5")
            return _read_now(spool.update(progress=None))

        both(run)

    def test_scoped_update(self, area):
        """An update of one folder sees only what is under it."""

        def run(dc):
            path = area.reset()
            spool = dc.spool(path).update(progress=None)
            area.add("a", path / "in" / "a.h5")
            area.add("b", path / "out" / "b.h5")
            return _read_now(spool.update(paths=[path / "in"], progress=None))

        both(run)

    def test_first_update_of_scopes(self, area):
        """A new index may be built one folder at a time."""

        def run(dc):
            path = area.reset()
            area.add("a", path / "in" / "a.h5")
            return _read_now(dc.spool(path).update(paths="in", progress=None))

        both(run)

    @pytest.mark.parametrize("paths", ["../elsewhere", ".hidden", "station=x/a.h5/b"])
    def test_scope_refusals(self, area, paths):
        """Scopes outside the directory, hidden, or inside a source."""

        def run(dc):
            path = area.reset()
            area.add("a", path / "station=x" / "a.h5")
            spool = dc.spool(path).update(progress=None)
            return spool.update(paths=[paths], progress=None)

        both(run)

    def test_rebuilt_index_ignores_paths(self, area):
        """An index rescanned under another decode walks everything."""

        def run(dc):
            path = area.reset()
            len(dc.spool(path))
            with dascore.config_context(max_shift=0.25):
                spool = dc.spool(path)
                return _read_now(spool.update(paths=["nothing"], progress=None))

        both(run)

    def test_unreadable_files(self, area):
        """A file no reader reads is kept as a source, and retried on asking."""

        def run(dc):
            path = area.reset()
            (path / "junk.txt").write_text("not fiber data")
            spool = dc.spool(path).update(progress=None)
            again = dc.spool(path).update(retry_unreadable=True, progress=None)
            return len(spool), _read_now(again)

        both(run)

    @pytest.mark.parametrize("on_error", ["warn", "raise", "ignore"])
    def test_damaged_file(self, area, on_error):
        """A damaged fiber file: warned of, raised, or skipped quietly."""

        def run(dc):
            path = area.reset()
            file = sorted(path.rglob("*.hdf5"))[0]
            file.write_bytes(file.read_bytes()[:3000])
            return _read_now(dc.spool(path).update(on_error=on_error, progress=None))

        both(run)

    def test_view_refuses(self, area):
        """Only a root spool updates."""
        both(lambda dc: dc.spool(area.reset()).select(station="wayout").update())

    def test_memory_spool_is_current(self):
        """A spool of patches is its own update."""
        spool = daso3.spool([daso3.get_example_patch()])
        assert spool.update() is spool

    @pytest.mark.parametrize("kwargs", [{"on_error": "loud"}, {"progress": "fancy"}])
    def test_bad_arguments(self, area, kwargs):
        """Progress and on_error are checked as dascore checks them."""
        both(lambda dc: dc.spool(area.reset()).update(**kwargs))

    def test_hive_moves(self, area):
        """Folder renames: a new key, a changed value, a key dropped."""

        def run(dc):
            path = area.reset()
            for i, name in enumerate("abc"):
                area.add(name, path / f"station=s{i}" / f"f{i}.h5")
            spool = dc.spool(path).update(progress=None)
            (path / "station=s0").rename(path / "station=s0__site=x")
            (path / "station=s1").rename(path / "station=t1")
            (path / "station=s2").rename(path / "plain")
            return _read_now(spool.update(progress=None))

        both(run)

    def test_hive_notes(self, area):
        """Keys a path may not state are left out with dascore's warnings."""

        def run(dc):
            path = area.reset()
            area.add("a", path / "a" / "f.h5")
            spool = dc.spool(path).update(progress=None)
            (path / "a").rename(path / "data_id=x__time_min=3__acquisition_key=bad key")
            return _read_now(spool.update(progress=None))

        both(run)

    def test_attr_units(self, tmp_path):
        """An attr in units of another dimension stays out of its column."""
        source = tmp_path / "source"
        for i, units in enumerate(["m", "s", "km"]):
            patch = dascore.get_example_patch().update_attrs(
                resolution=dascore.get_quantity(f"2 {units}")
            )
            dascore.write(patch, source / f"f{i}.h5", "DASDAE")

        def run(dc):
            path = tmp_path / "work"
            shutil.rmtree(path, ignore_errors=True)
            shutil.copytree(source, path)
            spool = dc.spool(path)
            return _read_now(spool), spool.select(resolution=(0, 3)).get_contents()

        both(run)

    def test_legacy_index_warns(self, area):
        """An old index file left in the directory is named."""

        def run(dc):
            path = area.reset()
            (path / ".dascore_index.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(16))
            return _read_now(dc.spool(path).update(progress=None))

        both(run)


class TestFileSpool:
    """A spool of one file."""

    def test_contents(self, area):
        """Its rows and patches, as dascore's."""
        both(lambda dc: _read_now(dc.spool(area.add("a", area.root / "one.h5"))))

    def test_select(self, area):
        """Selections on it."""
        both(
            lambda dc: _read_now(
                dc.spool(area.add("a", area.root / "one.h5")).select(
                    time=(None, "2017-09-18T00:00:04")
                )
            )
        )

    def test_update_rescans(self, area):
        """Its update reads the file again."""

        def run(dc):
            path = area.add("a", area.root / "one.h5")
            spool = dc.spool(path)
            first = _read_now(spool)
            area.add("b", path)
            return first, _read_now(spool.update())

        both(run)

    def test_missing(self, tmp_path):
        """A path that is not there."""
        both(lambda dc: dc.spool(tmp_path / "nothing.h5"))


def _folders(area) -> list[Path]:
    """Two folders of files and one file, as made the first time."""
    work = area.root / "paths"
    shutil.rmtree(work, ignore_errors=True)
    first = Path(shutil.copytree(area.pristine, work / "first"))
    for name in ("a", "b"):
        area.add(name, work / "second" / f"{name}.h5")
    return [first, work / "second", area.add("c", work / "c.h5")]


class TestPaths:
    """A sequence of paths, each opened as a path is, then combined."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda s: s,
            lambda s: s.select(time=(None, "2020-01-03T00:00:04")),
            lambda s: s.select(tag="wayout"),
            lambda s: s.chunk(time=4),
            lambda s: s.chunk(time=None),
        ],
    )
    def test_directories(self, area, call):
        """Two directories: the rows, selections and chunks of both."""
        both(lambda dc: _read_now(call(dc.spool(_folders(area)[:2]))))

    @pytest.mark.parametrize(
        "given",
        [lambda x: tuple(map(str, x)), lambda x: x[:1], lambda x: x[2:]],
    )
    def test_kinds_of_path(self, area, given):
        """Directories and a file, as text in a tuple; one of either alone."""
        both(lambda dc: _read_now(dc.spool(given(_folders(area)))))

    def test_refusals(self, area, tmp_path):
        """A path that is not there, and paths beside a patch."""
        both(lambda dc: dc.spool([*_folders(area), tmp_path / "nothing"]))
        both(lambda dc: dc.spool([_folders(area)[0], dc.get_example_patch()]))


def _one(area):
    return area.add("a", area.root / "one.h5")


# Each kind of spool, and a plan of each, made from an area's files.
_KINDS = {
    "memory": lambda dc, area: dc.get_example_spool("diverse_das"),
    "memory plan": lambda dc, area: dc.get_example_spool().chunk(time=None),
    "directory": lambda dc, area: dc.spool(area.reset()),
    "directory selection": lambda dc, area: dc.spool(area.reset()).select(tag="wayout"),
    "directory plan": lambda dc, area: dc.spool(area.reset()).chunk(time=4),
    "file": lambda dc, area: dc.spool(_one(area)),
    "file plan": lambda dc, area: dc.spool(_one(area)).chunk(time=2),
    "union": lambda dc, area: dc.spool(_one(area)) + dc.get_example_spool(),
    "empty": lambda dc, area: dc.spool([]),
}


class TestText:
    """A spool prints as dascore's does, whichever kind it is."""

    @staticmethod
    def _shown(spool):
        return str(spool), repr(spool), spool._repr_html_(), spool.spool_path

    @pytest.mark.parametrize("kind", _KINDS)
    def test_kind(self, area, kind):
        """Its text, its panel and the path it names."""
        both(lambda dc: self._shown(_KINDS[kind](dc, area)))

    def test_not_summarized(self, area):
        """Past `display_max_patches`, the count and path alone."""
        with dascore.config.config_context(display_max_patches=2):
            both(lambda dc: self._shown(dc.spool(area.reset())))


class TestTimeIndex:
    """
    Time selections and time order read the index's start times, bounded by
    its longest span, as dascore's do: one long patch among short ones, two
    patches starting together.
    """

    _START = np.datetime64("2024-01-01T00:00:00")

    @pytest.fixture
    def spans(self, tmp_path):
        """Six consecutive 100 s files and one of 2000 s starting with the third."""
        pristine = tmp_path / "pristine"
        for name, at, length in [
            *((f"short{i}", 100 * i, 100) for i in range(6)),
            ("long", 200, 2000),
        ]:
            patch = dascore.get_example_patch(
                "random_das",
                shape=(3, length),
                time_step=1.0,
                time_min=self._START + np.timedelta64(at, "s"),
            )
            _write_one_patch(patch, pristine / f"{name}.h5")
        work = tmp_path / "work"

        def reset():
            shutil.rmtree(work, ignore_errors=True)
            return Path(shutil.copytree(pristine, work))

        return reset

    def test_narrow_selections(self, spans):
        """Windows inside, across and past the long patch keep the same rows."""
        edges = np.random.default_rng(7).integers(-150, 2400, (16, 2))
        windows = [
            tuple(self._START + np.timedelta64(int(x), "s") for x in sorted(pair))
            for pair in edges
        ]

        def run(dc):
            spool = dc.spool(spans())
            return [spool.select(time=w).get_contents() for w in windows]

        both(run)

    @pytest.mark.parametrize("index", [0, 2, 3, -1, -7, 7])
    def test_a_first_read_by_position(self, spans, index):
        """Each a spool's first read, past either end too."""
        both(lambda dc: dc.spool(spans())[index])


def _write_one_patch(patch, path):
    """A patch as one DASDAE file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dascore.write(patch, path, "DASDAE")


class TestIndexVersion:
    """An index of an older schema is rebuilt, as dascore rebuilds it."""

    @pytest.mark.parametrize("version", [38, 40])
    def test_older_index_is_rebuilt(self, area, version):
        """The file is made again and the directory walked whole; 40 is the
        last before the time index.
        """
        built = area.reset()
        code = f"import dascore; len(dascore.spool({str(built)!r}))"
        subprocess.run([sys.executable, "-c", code], check=True)
        with closing(sqlite3.connect(built / ".dascore_index.sqlite3")) as con:
            con.execute("UPDATE meta_data SET index_version = ?", (version,))
            con.commit()
        old = area.root / "old"
        shutil.rmtree(old, ignore_errors=True)
        shutil.copytree(built, old)

        def run(dc):
            path = area.root / "work"
            shutil.rmtree(path, ignore_errors=True)
            shutil.copytree(old, path)
            return _read_now(dc.spool(path).update(paths=["nothing"], progress=None))

        both(run)


class _Scope:
    """A path-like object whose str is not its path."""

    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return self.path


# A scan dascore's indexer and daso3's host both call, recording its
# progress option; the first call waits for a second to arrive.
_RECORDING_SCAN = """
import sys, threading, time, dascore, daso3
real, calls, second = dascore.scan, [], threading.Event()
def scan(*args, **kwargs):
    calls.append(kwargs.get("progress"))
    if len(calls) == 1:
        second.wait(1.0)
    else:
        second.set()
    return real(*args, **kwargs)
dascore.scan = scan
"""


class TestReviewD3a2:
    """Differences the D3a2 review found, each against dascore."""

    def test_update_refreshes_its_spool(self, area):
        """The spool update was called on shows the update too."""

        def run(dc):
            path = area.reset()
            spool = dc.spool(path)
            spool.get_contents()
            area.add("a", path / "new" / "a.h5")
            spool.update(progress=None)
            return _read_now(spool)

        both(run)

    def test_file_patches_in_scan_order(self, area):
        """A file's patches present in the order its scan gives them."""
        patch = dascore.get_example_patch()
        start = patch.get_coord("time").min() + np.timedelta64(60, "s")
        two = area.root / "two.h5"
        dascore.write(
            dascore.spool([patch, patch.update_coords(time_min=start)]), two, "DASDAE"
        )
        # a scan giving the later patch first, as some formats' do
        code = (
            "import dascore, daso3\n"
            "real = dascore.scan\n"
            "dascore.scan = lambda *a, **k: list(reversed(real(*a, **k)))\n"
            f"theirs = dascore.spool({str(two)!r}).get_contents()\n"
            "with daso3.native_readers(False):\n"
            f"    ours = daso3.spool({str(two)!r}).get_contents()\n"
            "assert list(theirs['time_min']) == list(ours['time_min'])\n"
            "assert theirs['time_min'].iloc[0] > theirs['time_min'].iloc[1]\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    def test_path_like_scope(self, area):
        """A scope given as a path-like object is its path."""

        def run(dc):
            path = area.reset()
            area.add("a", path / "in" / "a.h5")
            return _read_now(dc.spool(path).update(paths=[_Scope("in")], progress=None))

        both(run)

    @pytest.mark.parametrize("paths", [[123], 123])
    def test_scope_of_another_type(self, area, paths):
        """A scope that is no path refuses as dascore's does."""
        both(lambda dc: dc.spool(area.reset()).update(paths=paths, progress=None))

    def test_explicit_none_on_error(self, area):
        """on_error=None is refused, not read as the default."""
        both(lambda dc: dc.spool(area.reset()).update(on_error=None))

    def test_explicit_none_progress(self, area):
        """progress=None reaches the scan as None."""
        path = area.reset()
        # native readers off: dascore's scan is what the update calls
        code = _RECORDING_SCAN + (
            "with daso3.native_readers(False):\n"
            f"    daso3.spool({str(path)!r}).update(progress=None)\n"
            "assert calls == [None], calls\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    def test_first_update_runs_once(self, area):
        """Two threads reading a new spool at once scan it once."""
        path = area.reset()
        # native readers off in each thread: dascore's scan is what an update calls
        code = _RECORDING_SCAN + (
            f"spool = daso3.spool({str(path)!r})\n"
            "out = {}\n"
            "def part():\n"
            "    with daso3.native_readers(False):\n"
            "        out.update(part=spool[:1])\n"
            "first = threading.Thread(target=part)\n"
            "first.start()\n"
            "time.sleep(0.2)\n"
            "with daso3.native_readers(False):\n"
            "    len(spool)\n"
            "first.join()\n"
            "assert len(calls) == 1, calls\n"
            "assert len(out['part']) == 1\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


class TestPositions:
    """
    Reads by position of a directory's spool answer from the order the view
    keeps, each row read alone, as dascore's catalog reads a one-off.
    """

    @pytest.fixture(scope="class")
    def tied(self, tmp_path_factory):
        """Files of three stations, written out of order, at two shared starts."""
        root = tmp_path_factory.mktemp("tied")
        patch = dascore.get_example_patch("random_das", shape=(3, 20))
        span = patch.get_coord("time").step * 20
        start = patch.get_coord("time").min()
        for k in (1, 0):
            for station in ("c", "a", "b"):
                one = patch.update_coords(time_min=start + k * span)
                one = one.update_attrs(station=station, history=[])
                dascore.write(one, root / f"{station}{k}.h5", "DASDAE")
        return root

    def _run(self, tied, tmp_path, call):
        """`call` of a fresh copy of the files in each library."""

        def run(dc):
            path = tmp_path / dc.__name__
            shutil.rmtree(path, ignore_errors=True)
            shutil.copytree(tied, path)
            return call(dc.spool(path).update(progress=None))

        both(run)

    @pytest.mark.parametrize("index", [0, 1, 2, 3, 5, -1, -4, -6, 6, -7])
    def test_first_and_second_reads(self, tied, tmp_path, index):
        """Each position, ties in time broken as dascore breaks them."""

        def call(spool):
            return spool[index], spool[index], spool.sort("station")[index]

        self._run(tied, tmp_path, call)

    def test_reads_in_a_loop(self, tied, tmp_path):
        """Every position in turn, then backwards."""
        self._run(
            tied, tmp_path, lambda s: [s[i] for i in [*range(6), *range(-1, -7, -1)]]
        )

    @pytest.mark.parametrize(
        "item",
        [slice(1, 4), slice(None, None, -2), slice(-2, None), slice(4, 1, -1)],
    )
    def test_slices(self, tied, tmp_path, item):
        """A slice's rows, then each of its positions."""
        self._run(tied, tmp_path, lambda s: (list(s[item]), s[item][0], s[item][-1]))

    def test_array_selectors(self, tied, tmp_path):
        """Positions picked out of order, and a mask."""

        def call(spool):
            picked = spool[np.array([4, 0, 2])]
            masked = spool[np.arange(6) % 2 == 1]
            return list(picked), picked[1], list(masked), masked[-1]

        self._run(tied, tmp_path, call)

    def test_selected_reads(self, tied, tmp_path):
        """A view of a selection reads its one row of the selected ones."""
        self._run(tied, tmp_path, lambda s: [s.select(station=x)[-1] for x in "abc"])

    def test_reads_after_an_update_elsewhere(self, tied, tmp_path):
        """A spool's reads by position see rows another spool's update added."""

        def call(spool):
            first = spool[0]
            patch = dascore.get_example_patch("random_das", shape=(3, 20))
            early = patch.update_coords(time_min=np.datetime64("1990-01-01"))
            dascore.write(early, Path(spool.spool_path) / "early.h5", "DASDAE")
            mine = isinstance(spool, daso3.Spool)
            (daso3 if mine else dascore).spool(spool.spool_path).update(progress=None)
            return first, spool[0], len(spool)

        self._run(tied, tmp_path, call)

    def test_repeated_reads_warn_of_attrs_left_out(self, tmp_path):
        """
        A second read by position warns of attrs the whole frame leaves out,
        as dascore's catalog warns projecting every row.
        """
        source = tmp_path / "source"
        source.mkdir()
        patch = dascore.get_example_patch("random_das", shape=(3, 20))
        early = patch.update_attrs(x_min=1.0, history=[])
        dascore.write(early, source / "a.h5", "DASDAE")
        step = patch.get_coord("time").step
        late = patch.update_coords(time_min=patch.get_coord("time").max() + step)
        late = late.update_coords(x=("time", np.arange(20.0))).update_attrs(history=[])
        dascore.write(late, source / "b.h5", "DASDAE")

        def run(dc):
            path = tmp_path / dc.__name__
            shutil.rmtree(path, ignore_errors=True)
            shutil.copytree(source, path)
            spool = dc.spool(path).update(progress=None)
            return spool[0], spool[0], spool[1]

        both(run)
