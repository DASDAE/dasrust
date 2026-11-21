"""daso3's CoordSummary: dascore's model, rebuilding daso3 coordinates."""

import dascore.core.coords

from daso3 import _engine


class CoordSummary(dascore.core.coords.CoordSummary):
    """
    A coordinate's summary, as dascore states one.

    See <https://dascore.org/api/dascore/core/coords/CoordSummary.html>.
    """

    def to_coord(self):
        """Return the evenly sampled coordinate the summary states."""
        return _engine.summary_coord(self)
