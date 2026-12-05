"""Each chunk output states the attrs, units and dtype its own members load as."""

import shutil
import sqlite3
from contextlib import closing

import dascore
import numpy as np
import pytest

from boundary import both


def _patches(dc, descending, units, dtypes):
    """Patches four samples long end to end in time, quality 0, 0, 1, ..."""
    patches = []
    for index, (unit, dtype) in enumerate(zip(units, dtypes, strict=True)):
        time = np.arange(index * 4, (index + 1) * 4, dtype=float)
        patch = dc.Patch(
            data=np.full(4, index + 1, dtype=dtype),
            coords={"time": time[::-1] if descending else time},
            dims=("time",),
            attrs={"quality": index // 2, "data_units": unit},
        )
        patches.append(patch)
    return patches


def _spool(dc, root, *args):
    """The patches in memory, or (`root` given) as files dascore wrote once."""
    if root is None:
        return dc.spool(_patches(dc, *args))
    files = root / "files"
    if not files.exists():
        files.mkdir()
        for index, patch in enumerate(_patches(dascore, *args)):
            patch.io.write(files / f"{index}.h5", "DASDAE")
    copy = root / dc.__name__
    if not copy.exists():
        shutil.copytree(files, copy)
    return dc.spool(copy).update(progress=None)


class TestOutputAttributes:
    """Plans, chunked rows and loaded patches are dascore's."""

    @pytest.mark.parametrize("conflict", ["drop", "keep_first"])
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("length", [2, 6, None])
    def test_attrs_follow_output_members(self, conflict, descending, length):
        """An output keeps an attr its own members agree on, or its first's."""

        def run(dc):
            spool = _spool(dc, None, descending, [None] * 3, ["float32"] * 3)
            kwargs = {"time": length, "conflict": conflict}
            if length is not None:
                kwargs["keep_partial"] = True
            outputs = spool.chunk_plan(**kwargs).outputs
            chunked = spool.chunk(**kwargs)
            # dascore's plan has private columns too (docs/deviations.md)
            public = [x for x in outputs if not x.startswith("_")]
            return outputs[public], chunked.get_contents(), list(chunked)

        assert both(run).error is None

    @pytest.mark.parametrize("directory", [False, True])
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize(
        "units,dtypes",
        [
            ([None, "m", "cm"], ["int16"] * 3),
            (["m", "cm", "m"], ["float32"] * 3),
            (["m", "100 cm", "m"], ["int16", "float32", "float64"]),
            (["m", "m", "cm"], ["int8", "uint8", "float16"]),
        ],
    )
    def test_units_and_dtype_follow_loaded_members(
        self, tmp_path, directory, descending, units, dtypes
    ):
        """Members convert to the first units stated, promoted as they load."""

        def run(dc):
            root = tmp_path if directory else None
            spool = _spool(dc, root, descending, units, dtypes)
            out = []
            for kwargs in ({"time": 6, "keep_partial": True}, {"time": None}):
                chunked = spool.chunk(conflict="keep_first", **kwargs)
                out += [chunked.get_contents(), list(chunked)]
            return out

        assert both(run).error is None

    @pytest.mark.parametrize("conflict", ["drop", "keep_first"])
    @pytest.mark.parametrize("dtype", ["", "not a dtype"])
    def test_unknown_member_dtype(self, tmp_path, conflict, dtype):
        """A dtype the index states wrongly leaves the row's unconverted."""

        def run(dc):
            spool = _spool(dc, tmp_path, False, ["m", "mm"], ["int16"] * 2)
            index = spool.indexer.index_path
            with closing(sqlite3.connect(index)) as con:
                con.execute(
                    "UPDATE patches SET dtype = ? "
                    "WHERE patch_row = (SELECT MIN(patch_row) FROM patches)",
                    (dtype,),
                )
                con.commit()
            # read-only, so the edited rows are not scanned again
            spool = dc.spool(index=index)
            return spool.chunk(time=None, conflict=conflict).get_contents()

        assert both(run).error is None
