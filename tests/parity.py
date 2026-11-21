"""
Shared checks for the native kernels: a file's detection, scans, reads and
spool rows through `boundary.both`, and the engine's counts of the files its
kernels decoded and the windows they read meanwhile.
"""

import shutil

from boundary import both
from daso3 import _engine


def counted(call):
    """Run call; how many files kernels decoded and windows they read."""
    before = _engine.native_counts()
    call()
    after = _engine.native_counts()
    return after[0] - before[0], after[1] - before[1]


def reads(path):
    """The read forms compared: whole, sample windows on each axis, both
    together, relative, and unsnapped.
    """
    return [
        lambda dc: dc.read(path),
        lambda dc: dc.read(path, time=(10, 300), samples=True),
        lambda dc: dc.read(path, distance=(2, 40), samples=True),
        lambda dc: dc.read(path, time=(1, 2), distance=(3, 4), samples=True),
        lambda dc: dc.read(path, time=(0, 0.25), relative=True),
        lambda dc: dc.read(path, snap=False),
    ]


def scans(path):
    """The scan forms compared."""
    return [
        lambda dc: dc.get_format(path),
        lambda dc: dc.scan(path),
        lambda dc: dc.scan_to_df(path),
        lambda dc: dc.scan(path, snap=False),
    ]


def rows(path):
    """A spool of the file: its contents, and every row read."""
    return [
        lambda dc: dc.spool(path).get_contents(),
        lambda dc: list(dc.spool(path)),
    ]


def alike(path, native=True):
    """Every form equal to dascore's; with `native`, each scan and read
    decoded natively, and each read that holds data filled natively.
    """
    for call in scans(path)[1:] + reads(path) + rows(path):
        found = []
        decoded, read = counted(lambda c=call: found.append(both(c)))
        assert decoded or not native, path
        outcome = found[0]
        holds = outcome.error is None and _holds_data(outcome.value)
        assert read or not native or not holds, path
    both(scans(path)[0])


def _holds_data(value):
    """Whether a read or a spool's rows hold any samples."""
    try:
        return any(patch.data.size for patch in value)
    except (AttributeError, TypeError):
        return False


def directory(tmp_path, paths):
    """A directory of copies of files, spooled and indexed by each library
    in turn, from the same files: equal contents and rows, the kernels
    decoding them.
    """
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    for path in paths:
        shutil.copy2(path, pristine / path.name)
    work = tmp_path / "work"

    def seen(dc):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(pristine, work)
        spool = dc.spool(work).update(progress=None)
        return len(spool), spool.get_contents(), list(spool)

    return counted(lambda: both(seen))
