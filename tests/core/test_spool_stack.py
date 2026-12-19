"""
Boundary tests for `Spool.stack` (CP1): patches added to the first one
compatible with it, compared with dascore's at the pin, in memory and from
a directory, on each backend.
"""

import shutil

import dascore
import pytest

from boundary import both


def _patches(dc):
    """Three equal patches but for their times, as dc's example spool holds."""
    return list(dc.get_example_spool("random_das"))


def _directory(dc, root):
    """A spool of the patches as DASDAE files indexed by dc."""
    folder = root / "files"
    if not folder.exists():
        folder.mkdir(parents=True)
        for num, patch in enumerate(_patches(dascore)):
            patch.io.write(folder / f"{num}.h5", "DASDAE")
    copy = root / dc.__name__
    if not copy.exists():
        shutil.copytree(folder, copy)
    return dc.spool(copy).update(progress=None)


CALLS = {
    "time_varies": lambda s: s.stack(dim_vary="time"),
    "none_varies": lambda s: s.stack(),
    "raise": lambda s: s.stack(check_behavior="raise"),
    "ignore": lambda s: s.stack(check_behavior="ignore"),
    "not_a_dimension": lambda s: s.stack(dim_vary="depth"),
}


class TestStack:
    """Stacks of a spool's patches."""

    @pytest.mark.parametrize("name", sorted(CALLS))
    def test_memory(self, name):
        """Patches in memory."""
        both(lambda dc: CALLS[name](dc.spool(_patches(dc))))

    @pytest.mark.parametrize("name", sorted(CALLS))
    def test_directory(self, name, tmp_path_factory):
        """DASDAE files indexed by each library."""
        root = tmp_path_factory.getbasetemp() / "stack_directory"
        both(lambda dc: CALLS[name](_directory(dc, root)))

    @pytest.mark.parametrize("backend", ["numpy", "dasrust"])
    def test_backend(self, backend):
        """The stack is of the first patch's backend."""

        def run(dc):
            spool = dc.spool(_patches(dc)).set_backend(backend)
            out = spool.stack(dim_vary="time")
            return out, out.backend

        both(run)

    def test_kinds_passed_over(self):
        """A patch of another kind, or other data units, is not added."""

        def run(dc):
            first, second, third = _patches(dc)
            others = [second.update_attrs(tag="other"), third.set_units("m/s")]
            return dc.spool([first, *others]).stack(dim_vary="time")

        both(run)

    def test_sum(self):
        """The data are the patches' sum, labelled as the first."""

        def run(dc):
            first, second, _ = _patches(dc)
            out = dc.spool([first, second.new(data=second.data * 2)])
            return out.stack(dim_vary="time"), first.data + 2 * second.data

        both(run)
