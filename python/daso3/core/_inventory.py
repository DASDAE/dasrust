"""Inventory query names resolved with the helpers that own their meaning."""

from collections.abc import Mapping
from functools import partial
from types import SimpleNamespace

from dascore import Spool
from dascore.core.inventory import _SYSTEM_FACT_NAMES
from dascore.utils.pd import (
    drop_selector_names,
    requested_selector_names,
    selector_spec_names,
)


def classified(spool, known_attrs, known_coords, attrs, coords, kwargs):
    """Split index names from inventory facts without reading known queries."""
    requested = requested_selector_names(attrs, coords, kwargs)
    attached = spool._inventory is not None
    selectable = (set(_SYSTEM_FACT_NAMES) if attached else set()) - known_coords
    outside = requested - known_attrs - known_coords - selectable
    tagged = selector_spec_names(coords)
    outside |= tagged - known_coords
    channels = {}
    if attached and outside:
        # The old binding resolves the attachment directly, bypassing overrides.
        reader = SimpleNamespace(
            _resolved_inventory=partial(Spool._resolved_inventory, spool)
        )
        channels = Spool._channel_selectors(
            reader,
            requested,
            known_attrs | known_coords | selectable,
            known_coords,
            coords if isinstance(coords, Mapping) else tagged,
            kwargs,
        )
    return (
        channels,
        selectable,
        requested,
        drop_selector_names(coords, channels),
        {key: value for key, value in kwargs.items() if key not in channels},
    )
