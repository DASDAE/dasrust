"""Resolve selector names before the engine builds its predicates."""

from dasrust import _borrowed


def resolved(spool, known, selectors, kwargs):
    """The selectors of attributes and of coordinates, by name."""
    attrs, coords, texts = known
    return _borrowed.resolve_query(
        attrs,
        coords,
        # an empty spool states no kind, so any coordinate takes labels
        lambda name: name in texts or not len(spool),
        _attrs=selectors[0],
        _coords=selectors[1],
        **kwargs,
    )
