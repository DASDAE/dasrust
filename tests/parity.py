"""
Shared checks for the native kernels: a file's detection, scans, reads and
spool rows through `boundary.both`, and the engine's counts of the files its
kernels decoded and the windows they read meanwhile.
"""

import contextlib
import shutil

from dascore.io.core import FiberIO

from boundary import both
from dasrust import _engine

# A registry file of each format a native kernel reads.
NATIVE_FILES = (
    "prodml_2.0.h5",
    "prodml_2.1.h5",
    "febus_1.h5",
    "terra15_das_1_trimmed.hdf5",
    "opto_das_1.hdf5",
    "silixa_h5_1.hdf5",
    "ap_sensing_1.hdf5",
    "neubrex_das_1.h5",
    "neubrex_dts_forge.h5",
    "gdr_1.h5",
    "optasense_odh4_1.h5",
    "nokia_ofdr_downsampled_1.h5",
    "h5_simple_1.h5",
    "PoroTomo_iDAS_1.h5",
    "sample_tdms_file_v4713.tdms",
    "small_channel_patch.sgy",
    "etna_9n_3chan_10s.mseed",
)


def counted(call):
    """Run call; how many files kernels decoded and windows they read."""
    before = _engine.native_counts()
    call()
    after = _engine.native_counts()
    return after[0] - before[0], after[1] - before[1]


def claimed(path, form):
    """The readers of dascore's formats other than `form` that claim a file."""
    FiberIO.manager.load_plugins()
    claims = []
    for name, versions in FiberIO.manager._format_version.items():
        for reader in versions.values():
            if name != form and reader.input_type == "file":
                # detection takes a detector that raises for a no
                with contextlib.suppress(Exception):
                    claims += [reader.name] if reader.get_format(path) else []
    return claims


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


def channel_reads(path):
    """Read forms of patches whose rows run along `channel` (MiniSEED's):
    rows by sample, one row, rows by value and past the patch, and rows
    with a time window.
    """
    return [
        lambda dc: dc.read(path, channel=(1, 2), samples=True),
        lambda dc: dc.read(path, channel=(0, 1), samples=True),
        lambda dc: dc.read(path, channel=(1, 1)),
        lambda dc: dc.read(path, channel=(5, 9)),
        lambda dc: dc.read(path, channel=(1, 3), time=(10, 300), samples=True),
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


def alike(path, native=True, more=()):
    """Every form equal to dascore's, and the `more` read forms; with
    `native`, each scan and read decoded natively, and each read that
    holds data filled natively.
    """
    for call in scans(path)[1:] + reads(path) + list(more) + rows(path):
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
