"""dascore reads only what daso3's coordinates and managers provide."""

import daso3
from guards.surface import attribute_reads

# `.coords` of a patch summary or an xarray object is a mapping, not a
# manager, and the index backend names a frame `coords`.
NOT_MANAGERS = {"items", "index"}
# The data source of a lazy patch, which D2 provides: the names dascore
# reads on one, kept so a pin move that changes them shows.
SOURCE = {
    "anchored",
    "chunk_rows",
    "detach",
    "discard",
    "format",
    "get_resource",
    "key",
    "loadable",
    "narrow",
    "offsets",
    "path",
    "source",
    "version",
}
CLASSES = {
    "manager": (daso3.CoordManager,),
    "coord": (daso3.core.NumericCoord, daso3.core.CoordString),
}


class TestSurface:
    """Every name dascore reads on a coordinate or manager is daso3's."""

    def test_managers_and_coordinates(self):
        """The names read on managers and coordinates all exist on daso3's."""
        found = attribute_reads()
        found["manager"] -= NOT_MANAGERS
        missing = {
            kind: sorted(
                n for n in found[kind] if not any(hasattr(c, n) for c in classes)
            )
            for kind, classes in CLASSES.items()
        }
        assert missing == {"manager": [], "coord": []}

    def test_sources(self):
        """The names read on data sources are those D2 has to provide."""
        assert attribute_reads()["source"] == SOURCE
