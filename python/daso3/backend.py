"""
daso3's array backend: patch data as daso3 arrays, over Arrow buffers.

dascore imports this module through the `dascore.kernels` entry point named
`daso3` the first time the name is asked for; the class registers the
backend, and the engine then registers its kernels.
"""

from dascore.extensions import ArrayBackend

from daso3 import _engine


class Daso3Backend(ArrayBackend):
    """
    Patch data as daso3 arrays, their operations run by the engine.

    See <https://dascore.org/api/dascore/backends/ArrayBackend.html>.
    """

    name = "daso3"
    array_type = _engine.Array
    from_array = staticmethod(_engine.as_array)


_engine.register_kernels()
