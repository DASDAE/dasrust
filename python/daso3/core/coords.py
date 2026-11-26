"""dascore's `dascore.core.coords`, with daso3's coordinates in place."""

import dascore.core.coords

from daso3 import _engine
from daso3._engine import CoordString as CoordString
from daso3._engine import NumericCoord as NumericCoord
from daso3._engine import concat_coords as concat_coords
from daso3._engine import get_coord as get_coord


class CoordSummary(dascore.core.coords.CoordSummary):
    """
    A coordinate's summary, as dascore states one.

    See <https://dascore.org/api/dascore/core/coords/CoordSummary.html>.
    """

    def to_coord(self):
        """Return the evenly sampled coordinate the summary states."""
        return _engine.summary_coord(self)


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore.core.coords."""
    return getattr(dascore.core.coords, name)
