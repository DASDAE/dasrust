"""Resolve selector names before the engine builds its predicates."""

from dasrust import _borrowed


def resolved(known, selectors, kwargs):
    """Resolve namespaces while retaining the arguments needed after a read."""
    call = {"_attrs": selectors[0], "_coords": selectors[1], **kwargs}
    return _borrowed.resolve_query(*known, **call), call
