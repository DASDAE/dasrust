"""The reader ledger's read rows leave out the registry files dascore refuses."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import dascore
import pytest
from dascore.exceptions import InvalidFiberFileError
from dascore.utils.downloader import fetch

BENCH = Path(__file__).parents[2] / "bench"


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The bench's rows, formats and spools, importing their neighbours by
    name, their data sets kept in a folder of the test's.
    """
    names = ("formats", "rows", "spools")
    held = {x: sys.modules.pop(x) for x in names if x in sys.modules}
    sys.path.insert(0, str(BENCH))
    try:
        with pytest.MonkeyPatch.context() as context:
            context.setenv("DASRUST_BENCH_DATA", str(tmp_path_factory.mktemp("data")))
            importlib.import_module("rows")
        yield SimpleNamespace(**{x: sys.modules[x] for x in names})
    finally:
        sys.path.remove(str(BENCH))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(held)


def test_febus_reads(bench):
    """The Febus files a read refuses are those the read rows leave out."""
    refused = set()
    for name in bench.formats.REGISTRY["Febus"]:
        try:
            dascore.read(fetch(name))
        except InvalidFiberFileError:
            refused.add(name)
    assert refused == bench.formats.UNREADABLE


def test_febus_read_row(bench):
    """The Febus read row reads every file but those, counted without them."""
    names = bench.formats.REGISTRY["Febus"]
    row = next(x for x in bench.rows.ROWS if x.name == "Febus read per file")
    assert row.per == len(names) - len(bench.formats.UNREADABLE)
    read = row.call(dascore, [fetch(x) for x in names])
    unread = {x for x, data in zip(names, read, strict=True) if data is None}
    assert unread == bench.formats.UNREADABLE


def test_mixed_folder(bench):
    """The mixed-format folder links every registry file but those."""
    formats, made = bench.formats, bench.spools.made

    def given(key, files, folder):
        folder.mkdir(parents=True)
        for file in files:
            (folder / file).touch()
        made(key).touch()

    for name, files in formats.REGISTRY.items():
        key = "formats-" + name.replace(" ", "-")
        given(key, files, formats.DATA / key / "dascore")
    given("dasdae400", ["f_00000.h5"], formats.DATA / "dasdae400")
    given("dasdae400-dasrust", [], formats.DATA / "dasdae400-dasrust")
    linked = {x.name for x in formats.files(formats.mixed()["dascore"])}
    listed = {x for files in formats.REGISTRY.values() for x in files}
    assert linked == listed - formats.UNREADABLE | {"f_00000.h5"}
