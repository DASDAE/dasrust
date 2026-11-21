"""dascore's examples, their patches as daso3 patches."""

import functools

import dascore
import dascore.examples

from daso3.core.patch import from_dascore


def get_example_patch(example_name="random_das", **kwargs):
    """
    Load one of dascore's example patches, as a daso3 patch.

    See <https://dascore.org/api/dascore/examples/get_example_patch.html>.
    """
    return from_dascore(dascore.examples.get_example_patch(example_name, **kwargs))


def _converted(value):
    """A dascore patch as daso3's, in a tuple too; anything else as it is."""
    if isinstance(value, tuple):
        return tuple(_converted(x) for x in value)
    return from_dascore(value) if isinstance(value, dascore.Patch) else value


def __getattr__(name):
    """The other examples of dascore, giving daso3 patches."""
    found = getattr(dascore.examples, name)
    if not callable(found) or isinstance(found, type):
        return found
    return functools.wraps(found)(lambda *a, **kw: _converted(found(*a, **kw)))
