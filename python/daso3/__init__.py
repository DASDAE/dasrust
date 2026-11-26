"""dascore's namespace, with daso3's implementations in place."""

import importlib

import dascore

from daso3 import core as core
from daso3 import examples as examples
from daso3 import io as io
from daso3 import lazy as lazy
from daso3 import xarray as xarray
from daso3._engine import Array as Array
from daso3._engine import __version__ as __version__
from daso3._engine import get_format as get_format
from daso3._engine import get_num_threads as get_num_threads
from daso3._engine import integer_wrapping as integer_wrapping
from daso3._engine import native_readers as native_readers
from daso3._engine import read as read
from daso3._engine import scan as scan
from daso3._engine import scan_to_df as scan_to_df
from daso3._engine import set_integer_wrapping as set_integer_wrapping
from daso3._engine import set_num_threads as set_num_threads
from daso3._engine import write as write
from daso3.core import BaseSpool as BaseSpool
from daso3.core import CoordManager as CoordManager
from daso3.core import CoordString as CoordString
from daso3.core import CoordSummary as CoordSummary
from daso3.core import NumericCoord as NumericCoord
from daso3.core import Patch as Patch
from daso3.core import PatchMeta as PatchMeta
from daso3.core import Spool as Spool
from daso3.core import concat_coords as concat_coords
from daso3.core import get_coord as get_coord
from daso3.core import get_coord_manager as get_coord_manager
from daso3.core.spool import spool as spool
from daso3.examples import get_example_patch as get_example_patch
from daso3.examples import get_example_spool as get_example_spool
from daso3.lazy import LazyArray as LazyArray


def __getattr__(name: str):
    """Forward a name daso3 doesn't define to dascore, submodules included."""
    try:
        return getattr(dascore, name)
    except AttributeError:
        pass
    try:
        return importlib.import_module(f"dascore.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"dascore.{name}":
            raise
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__():
    return sorted(set(globals()) | set(dir(dascore)))
