"""daso3's Spool: dascore's index opened by the engine, and the surface."""

import hashlib
import shutil
import sqlite3
import subprocess
import sys

import dascore
import numpy as np
import pytest

import daso3
from boundary import both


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

    def test_unindexed_directory_is_refused(self, tmp_path):
        """Indexing a directory waits for the write path."""
        with pytest.raises(NotImplementedError, match="index it with dascore"):
            daso3.spool(tmp_path)


def _master(path):
    """The schema a file states, rowpages aside."""
    with sqlite3.connect(path) as con:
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
        with pytest.raises(NotImplementedError):
            daso3.spool(tmp_path / "data")
        ours = tmp_path / "data" / ".dascore_index.sqlite3"
        assert _master(ours) == _master(theirs)


class TestSurface:
    """The class subclasses dascore's and inherits none of its verbs."""

    def test_no_public_callable_inherited(self):
        """Every public callable of dascore's Spool is daso3's own."""
        for name in dir(dascore.Spool):
            attr = getattr(dascore.Spool, name)
            if name.startswith("_") or not callable(attr):
                continue
            assert name in vars(daso3.Spool), name

    def test_stub_names_the_verb(self):
        """A verb daso3 does not make says so."""
        spool = daso3.spool(daso3.get_example_patch())
        with pytest.raises(NotImplementedError, match="chunk"):
            spool.chunk(time=10)

    def test_isinstance(self):
        """The class passes dascore's isinstance checks."""
        spool = daso3.spool([daso3.get_example_patch()])
        assert isinstance(spool, dascore.Spool) and isinstance(spool, daso3.Spool)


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

    def test_spool_refusals(self):
        """spool() refuses what dascore's refuses."""
        both(lambda dc: dc.spool())
        both(lambda dc: dc.spool([1, 2]))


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
