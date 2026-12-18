"""dascore's namespace, with dasrust's implementations in place."""

from dasrust import _borrowed
from dasrust import core as core
from dasrust import examples as examples
from dasrust import io as io
from dasrust import lazy as lazy
from dasrust import xarray as xarray
from dasrust._engine import Array as Array
from dasrust._engine import __version__ as __version__
from dasrust._engine import get_format as get_format
from dasrust._engine import get_num_threads as get_num_threads
from dasrust._engine import integer_wrapping as integer_wrapping
from dasrust._engine import native_readers as native_readers
from dasrust._engine import read as read
from dasrust._engine import scan as scan
from dasrust._engine import scan_to_df as scan_to_df
from dasrust._engine import set_integer_wrapping as set_integer_wrapping
from dasrust._engine import set_num_threads as set_num_threads
from dasrust._engine import write as write
from dasrust.core import CoordManager as CoordManager
from dasrust.core import CoordString as CoordString
from dasrust.core import CoordSummary as CoordSummary
from dasrust.core import NumericCoord as NumericCoord
from dasrust.core import Patch as Patch
from dasrust.core import PatchMeta as PatchMeta
from dasrust.core import Spool as Spool
from dasrust.core import concat_coords as concat_coords
from dasrust.core import get_coord as get_coord
from dasrust.core import get_coord_manager as get_coord_manager
from dasrust.core.spool import spool as spool
from dasrust.examples import get_example_patch as get_example_patch
from dasrust.examples import get_example_spool as get_example_spool
from dasrust.lazy import LazyArray as LazyArray


def __getattr__(name: str):
    """Forward the public namespace and the table's explicit extras."""
    return _borrowed.forward("top", name)


def __dir__():
    return sorted(set(globals()) | set(_borrowed.TABLE["forward"]["top"]))
