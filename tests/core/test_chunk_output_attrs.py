"""Each chunk output states the attrs, units and dtype its own members load as."""

import shutil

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
        ],
    )
    def test_units_and_dtype_follow_loaded_members(
        self, tmp_path, directory, descending, units, dtypes
    ):
        """Members convert to the first units stated, promoted as they load."""

        def run(dc):
            root = tmp_path if directory else None
            spool = _spool(dc, root, descending, units, dtypes)
            chunked = spool.chunk(time=6, conflict="keep_first")
            return chunked.get_contents(), list(chunked)

        assert both(run).error is None
