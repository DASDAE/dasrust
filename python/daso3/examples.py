"""dascore's example patches, as daso3 patches."""

import dascore.examples

from daso3.core.patch import from_dascore


def get_example_patch(example_name="random_das", **kwargs):
    """Load an example Patch."""
    return from_dascore(dascore.examples.get_example_patch(example_name, **kwargs))


get_example_patch.__doc__ = dascore.examples.get_example_patch.__doc__
