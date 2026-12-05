"""
A pytest plugin that runs dascore's test suite with daso3 in dascore's place.

`pytest -p daso3_swap` (with this folder on `PYTHONPATH`) makes every import
of dascore written in a file under the run's rootdir resolve as if it named
daso3: `import dascore as dc` binds `daso3`, and `from dascore... import name`
binds daso3's object wherever daso3 replaces the one dascore holds at that
name. dascore and daso3 import dascore as they always do, so dascore's
internals, which daso3 calls, are untouched; dascore's code meets daso3's
objects only where a test hands them over, as it would for a user.
"""

import builtins
import importlib
import os
from types import ModuleType

# The modules daso3 mirrors whole, forwarding the names it does not define:
# dascore's suffix and daso3's.
MIRRORED = (
    ("", ""),
    (".core", ".core"),
    (".core.coords", ".core.coords"),
    (".examples", ".examples"),
    ("._lazy", ".lazy"),
    (".xarray", ".xarray"),
    (".xarray.index", ".xarray.index"),
    (".xarray.accessor", ".xarray.accessor"),
)

_real_import = builtins.__import__
_root = ""


def swaps() -> dict[int, object]:
    """daso3's object for each dascore object it replaces, by the latter's id."""
    found = {}
    for their_suffix, our_suffix in MIRRORED:
        theirs = importlib.import_module(f"dascore{their_suffix}")
        ours = importlib.import_module(f"daso3{our_suffix}")
        found[id(theirs)] = ours
        for name, value in vars(ours).items():
            replaced = getattr(theirs, name, value)
            if name.startswith("_") or isinstance(replaced, ModuleType):
                continue
            if replaced is not value:
                found[id(replaced)] = value
    return found


SWAPS = swaps()


class Swapped(ModuleType):
    """A dascore module seen from the suite: daso3's object where it has one."""

    def __init__(self, module: ModuleType):
        super().__init__(module.__name__)
        self.__wrapped__ = module

    def __getattr__(self, name: str):
        value = getattr(self.__wrapped__, name)
        return SWAPS.get(id(value), value)


def _from_suite(importer) -> bool:
    return bool(_root) and str((importer or {}).get("__file__", "")).startswith(_root)


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    found = _real_import(name, globals, locals, fromlist, level)
    is_dascore = (
        isinstance(found, ModuleType) and found.__name__.partition(".")[0] == "dascore"
    )
    if level or not is_dascore or not _from_suite(globals):
        return found
    if id(found) in SWAPS:
        return SWAPS[id(found)]
    return Swapped(found) if fromlist and "*" not in fromlist else found


def pytest_load_initial_conftests(early_config):
    """Swap before the suite's first conftest imports dascore."""
    global _root
    _root = str(early_config.rootpath) + os.sep
    builtins.__import__ = _import


def pytest_report_header():
    """Name what the swap replaced."""
    names = sorted(getattr(value, "__name__", "?") for value in SWAPS.values())
    return f"daso3_swap: daso3's {', '.join(names)}"


def pytest_unconfigure():
    """Put Python's import back."""
    builtins.__import__ = _real_import
