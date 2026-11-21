"""dascore's examples through daso3 give daso3 patches."""

import dascore

import daso3
from boundary import both


class TestExamples:
    """daso3.examples is dascore's, its patches converted."""

    def test_named_example(self):
        """An example function gives a daso3 patch equal to dascore's."""
        both(lambda dc: dc.examples.ricker_moveout(velocity=0))

    def test_example_in_a_tuple(self):
        """A patch an example returns beside something else is converted too."""
        both(lambda dc: dc.examples.inventory_patch_pair()[0])

    def test_other_names(self):
        """What is not a function is dascore's own."""
        assert daso3.examples.EXAMPLE_PATCHES is dascore.examples.EXAMPLE_PATCHES
