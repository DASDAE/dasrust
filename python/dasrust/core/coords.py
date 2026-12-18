"""dascore's `dascore.core.coords`, with dasrust's coordinates in place."""

from dascore import extensions

from dasrust import _engine
from dasrust._engine import CoordString as CoordString
from dasrust._engine import NumericCoord as NumericCoord
from dasrust._engine import concat_coords as concat_coords
from dasrust._engine import get_coord as get_coord


class CoordSummary(extensions.CoordSummary):
    """
    A coordinate's summary, as dascore states one.

    See <https://dascore.org/api/dascore/core/coords/CoordSummary.html>.
    """

    def to_coord(self):
        """Return the evenly sampled coordinate the summary states."""
        return _engine.summary_coord(self)
