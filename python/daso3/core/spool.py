"""daso3's Spool: Python orchestration over the engine's spool state."""

from inspect import signature

from dascore import Spool as _Spool
from dascore.backends import get_backend
from dascore.constants import (
    enrich_attrs_description,
    enrich_conflict_description,
    enrich_coords_description,
    enrich_on_missing_description,
)
from dascore.core._spool_inventory import normalize_enrich_kwargs
from dascore.core.interfaces import BaseSpool as BaseSpool
from dascore.utils.display import NodeRepr
from dascore.utils.docs import compose_docstring
from dascore.utils.namespace import NamespaceOwner
from dascore.utils.patch import get_patch_names

from daso3 import _engine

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
    """A container of patches, as dascore's `Spool` is, run by daso3's engine.

    See <https://dascore.org/api/dascore/core/spool/Spool.html>.
    """

    locals().update(_METHODS)
    locals().update({name: property(getter) for name, getter in _GETTERS.items()})
    locals().update({name: vars(_Spool)[name] for name in _DISPLAY})
    __hash__ = None
    _namespace_entry_point_group = _Spool._namespace_entry_point_group
    _backend = get_backend("lazy[daso3]")
    _inventory = None
    _enrich_kwargs = None
    _on_unresolved = "warn"
    _warned_unresolved = False
    get_patch_names = get_patch_names

    @classmethod
    def get_registered_namespaces(cls):
        """Return registered method namespaces from dascore's registry.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#get_registered_namespaces>.
        """
        return NamespaceOwner.get_registered_namespaces.__func__(cls)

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
        attached = _Spool._blessed_inventory(self, True)
        out = type(self)(self)
        out._inventory, out._enrich_kwargs = attached, None
        return out

    def remove_inventory(self):
        """Return a spool carrying no inventory.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#remove_inventory>.
        """
        return _Spool.remove_inventory(self)

    @compose_docstring(
        attrs_desc=enrich_attrs_description,
        coords_desc=enrich_coords_description,
        on_missing_desc=enrich_on_missing_description,
        conflict_desc=enrich_conflict_description,
    )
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
        """Enrich each patch this spool yields from an inventory.

        The enrichment is pending: every view of the spool keeps it, and each
        patch it hands out is enriched by `Patch.enrich` as it goes. No patch
        is removed.

        Parameters
        ----------
        inventory
            The inventory to enrich from, or its path, attached first;
            None uses the one attached.
        {attrs_desc}
        {coords_desc}
        acquisition_key
            The inventory identity to resolve, for patches which state none.
        time
            The instant to resolve at, for patches whose time axis is not physical.
        {on_missing_desc}
        {conflict_desc}
        on_unresolved
            What to do with a patch the inventory does not describe: "warn"
            (the default) says so once per spool, "ignore" leaves it silently,
            and "raise" fails.

        See <https://dascore.org/api/dascore/core/spool/Spool.html#enrich>.
        """
        source = self if inventory is None else Spool.attach_inventory(self, inventory)
        pending = normalize_enrich_kwargs(
            attrs=attrs,
            coords=coords,
            acquisition_key=acquisition_key,
            time=time,
            on_missing=on_missing,
            conflict=conflict,
        )
        _Spool._check_inventory_policy(source, on_unresolved, "enrich")
        out = type(source)(source)
        out._enrich_kwargs = pending
        out._on_unresolved = on_unresolved
        out._warned_unresolved = False
        return out

    enrich.__signature__ = signature(_Spool.enrich)


spool = _engine.spool
