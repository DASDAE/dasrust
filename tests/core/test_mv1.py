"""
Boundary tests for the spool verbs completing the MVP slice (MV1): each
compares daso3 with dascore at the pin.
"""

import shutil

import dascore
import pytest
from dascore.utils.namespace import SpoolNameSpace, _MethodNameSpace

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
