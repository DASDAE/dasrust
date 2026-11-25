"""
Boundary tests for the spool verbs completing the MVP slice (MV1): each
compares daso3 with dascore at the pin.
"""

import dascore
import pytest
from dascore.utils.namespace import SpoolNameSpace, _MethodNameSpace

from boundary import both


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
