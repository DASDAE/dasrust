"""
dasrust's array backend: patch data as dasrust arrays, over Arrow buffers.

dascore imports this module through the `dascore.kernels` entry point named
`dasrust` the first time the name is asked for; the class registers the
backend, and the engine then registers its kernels.
"""

from dascore.extensions import ArrayBackend

from dasrust import _engine


class DasrustBackend(ArrayBackend):
    """
    Patch data as dasrust arrays, their operations run by the engine.

    See <https://dascore.org/api/dascore/backends/ArrayBackend.html>.
    """

    name = "dasrust"
    array_type = _engine.Array
    from_array = staticmethod(_engine.as_array)


_engine.register_kernels()
