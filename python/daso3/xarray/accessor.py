"""
The ``.dc`` accessor: patch methods on an xarray DataArray, through daso3.

dascore's accessor converts a DataArray to dascore's patch; daso3's takes
its place when this module is imported, which any daso3 conversion does,
and converts to daso3's patch and back. Importing it imports xarray.
"""

import functools
import warnings

from dascore.utils.array_api import is_foreign
from dascore.utils.misc import available_memory, optional_import
from dascore.xarray import accessor

from daso3.core.patch import Patch
from daso3.xarray.patch import patch_to_xarray, xarray_to_patch

_WINDOWS = (accessor.PatchWindow, accessor.PatchImpulseWindow)


def _too_large_to_materialize(data) -> int | None:
    """The size of an array off memory which would not fit in it, else None."""
    size, free = getattr(data, "nbytes", None), available_memory()
    if not is_foreign(data) or size is None or free is None:
        return None
    return int(size) if int(size) > free else None


def _largest_to_materialize(values) -> int | None:
    """The size of the largest array in a call which would not fit, else None."""
    arrays = (x.data if isinstance(x, Patch) else x for x in values)
    found = [x for x in map(_too_large_to_materialize, arrays) if x is not None]
    return max(found, default=None)


def _as_patch(value):
    """A DataArray as daso3's patch of it; anything else unchanged."""
    xr = optional_import("xarray")
    return xarray_to_patch(value) if isinstance(value, xr.DataArray) else value


def _as_xarray(value, lazy):
    """A patch as a DataArray, its named coordinates served lazily."""
    return (
        patch_to_xarray(value, lazy_coords=lazy) if isinstance(value, Patch) else value
    )


class PatchMethods(accessor._PatchMethods):
    """
    dascore's patch methods on a DataArray, run on daso3's patch of it.

    See <https://dascore.org/api/dascore/xarray/accessor.html>.
    """

    def __getattr__(self, name: str):
        """Forward one name to the patch this DataArray describes."""
        if name.startswith("_"):
            msg = f"The accessor forwards a patch's public names, not {name!r}."
            raise AttributeError(msg)
        patch = self.to_patch()
        try:
            value = getattr(patch, name)
        except AttributeError as error:
            msg = f"Neither this accessor nor a Patch has an attribute {name!r}."
            raise AttributeError(msg) from error
        if callable(value):
            return self._method(patch, value, name)
        return _as_xarray(value, accessor._stated_coords(self._data_array))

    def _method(self, patch, bound, name: str):
        """One patch method taking and returning DataArrays."""

        @functools.wraps(bound)
        def call(*args, **kwargs):
            lazy = accessor._stated_coords(self._data_array, *args, *kwargs.values())
            args = [_as_patch(x) for x in args]
            kwargs = {k: _as_patch(v) for k, v in kwargs.items()}
            run = functools.partial(bound, *args, **kwargs)
            size = _largest_to_materialize([patch, *args, *kwargs.values()])
            out = run() if size is None else accessor._guarded(run, name, size)
            if isinstance(out, _WINDOWS):
                return accessor._Windowed(self, patch, out)
            return _as_xarray(out, lazy)

        for extra in ("reduce", "accumulate", "outer", "at"):
            if (nested := getattr(bound, extra, None)) is not None:
                setattr(call, extra, self._method(patch, nested, extra))
        return call

    def __dir__(self) -> list[str]:
        """The patch's own names, and its namespaces."""
        patch = self.to_patch()
        names = {*dir(patch), *patch.get_registered_namespaces(), "to_patch"}
        return sorted(x for x in names if not x.startswith("_"))

    def to_patch(self):
        """Return the patch this DataArray describes."""
        return xarray_to_patch(self._data_array)


def register() -> None:
    """Register daso3's ``.dc`` accessor on ``xarray.DataArray``, over dascore's."""
    xr = optional_import("xarray")
    if getattr(xr.DataArray, "dc", None) is PatchMethods:
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "registration of accessor")
        xr.register_dataarray_accessor("dc")(PatchMethods)


register()


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.xarray.accessor."""
    return getattr(accessor, name)
