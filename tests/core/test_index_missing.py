"""Index-only spools retain the resolver's missing-file error semantics."""

import shutil

import dascore
import pytest

import dasrust
from boundary import both


class TestMissingIndexedSource:
    """The index's root determines how an HDF5 source is opened."""

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("index_uri", [False, True])
    @pytest.mark.parametrize("kind", ["index_only", "deleted", "present"])
    def test_source(self, tmp_path, native, index_uri, kind):
        """An external index, deleted source and resolvable index match exactly."""
        source = tmp_path / "source.h5"
        dascore.write(
            dascore.get_example_patch(shape=(10, 50)),
            source,
            "PRODML",
            file_version="2.1",
        )
        work = tmp_path / "work"

        def run(lib):
            # Windows leaves the index a raised call's spool still holds open
            shutil.rmtree(work, ignore_errors=True)
            data, side = work / "data", work / "side"
            data.mkdir(parents=True, exist_ok=True)
            side.mkdir(exist_ok=True)
            for name in ("a.h5", "b.h5"):
                shutil.copy2(source, data / name)
            folder = data if kind == "present" else side
            index = folder / f"{lib.__name__}.sqlite3"
            with dascore.config_context(directory_index_map_dir=side / "map"):
                spool = lib.spool(data, index=index).update(progress=None)
                if kind == "deleted":
                    for path in data.glob("*.h5"):
                        path.unlink()
                else:
                    spool = lib.spool(index=index.as_uri() if index_uri else index)
                return spool[1].select(time=(0, 40), distance=(0, 9), samples=True)

        with dasrust.native_readers(native):
            outcome = both(run)
        if kind == "present":
            assert outcome.error is None
        else:
            assert isinstance(outcome.error, FileNotFoundError)
