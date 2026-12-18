"""dasrust's Spool: Python orchestration over the engine's spool state."""

from inspect import signature

from dascore import BaseSpool as BaseSpool
from dascore import Spool as _Spool
from dascore.extensions import get_backend
from dascore.io import SpoolNameSpace

from dasrust import _borrowed, _engine
from dasrust._borrowed import (
    NamespaceOwner,
    NodeRepr,
    normalize_enrich_kwargs,
)

_METHODS, _GETTERS = _engine.spool_methods()
_DISPLAY = (
    "_rich_style",
    "_repr_node",
    "_summary_blocks",
    "_stated_dims",
    "_measured",
    "_comparable",
    "_value_kinds",
    "_dims_text",
    "_dim_units",
    "_span_text",
    "_tracks_text",
)


class Spool(NodeRepr, NamespaceOwner, BaseSpool):
    """A container of patches, as dascore's `Spool` is, run by dasrust's engine.

    See <https://dascore.org/api/dascore/core/spool/Spool.html>.
    """

    locals().update(_METHODS)
    locals().update({name: property(getter) for name, getter in _GETTERS.items()})
    locals().update({name: vars(_Spool)[name] for name in _DISPLAY})
    __hash__ = None
    _namespace_entry_point_group = SpoolNameSpace.entry_point_group
    _backend = get_backend("lazy[dasrust]")
    _inventory = None
    _enrich_kwargs = None
    _on_unresolved = "warn"
    _warned_unresolved = False
    get_patch_names = _Spool.get_patch_names

    @classmethod
    def get_registered_namespaces(cls):
        """Return registered method namespaces from dascore's registry.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#get_registered_namespaces>.
        """
        return _Spool.get_registered_namespaces.__func__(cls)

    @property
    def backend(self):
        """Return the backend the spool was set to, or None.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#backend>.
        """
        return self._backend

    def set_backend(self, backend):
        """Return a spool whose patches hold arrays a backend makes.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#set_backend>.
        """
        return _Spool.set_backend(self, backend)

    def attach_inventory(self, inventory=None):
        """Attach a DASDAE inventory to this spool.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#attach_inventory>.
        """
        if inventory is not None:
            return _Spool.attach_inventory(self, inventory)
        attached = _borrowed.Spool__blessed_inventory(self, True)
        out = type(self)(self)
        out._inventory, out._enrich_kwargs = attached, None
        return out

    def remove_inventory(self):
        """Return a spool carrying no inventory.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#remove_inventory>.
        """
        return _Spool.remove_inventory(self)

    def enrich(
        self,
        inventory=None,
        *,
        attrs=True,
        coords=True,
        acquisition_key=None,
        time=None,
        on_missing="raise",
        conflict="raise",
        on_unresolved="warn",
    ):
        """Enrich each yielded patch; see `dascore.Spool.enrich`."""
        source = self if inventory is None else Spool.attach_inventory(self, inventory)
        pending = normalize_enrich_kwargs(
            attrs=attrs,
            coords=coords,
            acquisition_key=acquisition_key,
            time=time,
            on_missing=on_missing,
            conflict=conflict,
        )
        _borrowed.Spool__check_inventory_policy(source, on_unresolved, "enrich")
        out = type(source)(source)
        out._enrich_kwargs = pending
        out._on_unresolved = on_unresolved
        out._warned_unresolved = False
        return out

    enrich.__doc__ = _Spool.enrich.__doc__
    enrich.__signature__ = signature(_Spool.enrich)


spool = _engine.spool
