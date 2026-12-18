"""
A pytest plugin that runs dascore's test suite with dasrust in dascore's place.

`pytest -p dasrust_swap` (with this folder on `PYTHONPATH`) makes every import
of dascore written in a file under the run's rootdir resolve as if it named
dasrust: `import dascore as dc` binds `dasrust`, and `from dascore... import name`
binds dasrust's object wherever dasrust replaces the one dascore holds at that
name. dascore and dasrust import dascore as they always do, so dascore's
internals, which dasrust calls, are untouched; dascore's code meets dasrust's
objects only where a test hands them over, as it would for a user. dasrust
forwards only dascore's public names; the others the suite reaches through
a dasrust module are listed in `FORWARDED` and are dascore's for the run.
"""

import builtins
import importlib
import os
from types import ModuleType

# The modules dasrust mirrors whole, forwarding the names it does not define:
# dascore's suffix and dasrust's.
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

# The names dascore's suite reaches through a dasrust module that dasrust does
# not forward, as dasrust's suffix, dascore's, and the names: each is answered
# with dascore's own object, as the suite would meet it without the swap.
FORWARDED = (
    ("", "", ("backends",)),
    (
        ".core",
        ".core",
        (
            "Inventory",
            "_spool_inventory",
            "coordmanager",
            "interfaces",
            "inventory",
            "inventory_loader",
            "processor",
        ),
    ),
    (
        ".core.coords",
        ".core.coords",
        (
            "BaseCoord",
            "BaseNumericCoord",
            "BaseStringCoord",
            "Blank",
            "Grid",
            "Labels",
            "_CoordModel",
            "_blank_coord",
            "_exact_dtype",
            "_float_allowance",
            "_grid_coord",
            "_is_translation_equivariant",
            "_reduce_time_like",
            "_released_or_exact",
            "get_compatible_values",
            "hash_array",
        ),
    ),
    (".io", ".io", ("core", "silixah5")),
    (".lazy", "._lazy", ("block", "columns", "execute", "identity", "read", "recipe")),
    (".xarray.accessor", ".xarray.accessor", ("_guarded",)),
    (".xarray.index", ".xarray.index", ("_LABEL_BLOCK",)),
)

_real_import = builtins.__import__
_root = ""


def swaps() -> dict[int, object]:
    """DASRust's object for each dascore object it replaces, by the latter's id."""
    found = {}
    for their_suffix, our_suffix in MIRRORED:
        theirs = importlib.import_module(f"dascore{their_suffix}")
        ours = importlib.import_module(f"dasrust{our_suffix}")
        found[id(theirs)] = ours
        for name, value in vars(ours).items():
            replaced = getattr(theirs, name, value)
            if name.startswith("_") or isinstance(replaced, ModuleType):
                continue
            if replaced is not value:
                found[id(replaced)] = value
    return found


SWAPS = swaps()


def renamed() -> list[tuple[ModuleType, str, ModuleType]]:
    """
    Each mirrored module dasrust names otherwise, as its dasrust parent, dascore's
    name and dasrust's module, so `dascore._lazy` read as an attribute is
    `dasrust.lazy` too.
    """
    found = []
    for their_suffix, our_suffix in MIRRORED:
        parent, _, ours = our_suffix.rpartition(".")
        theirs = their_suffix.rpartition(".")[2]
        if theirs != ours:
            module = importlib.import_module(f"dasrust{our_suffix}")
            found.append((importlib.import_module(f"dasrust{parent}"), theirs, module))
    return found


RENAMED = renamed()


def forwarding(ours: ModuleType, own, theirs: ModuleType, names: tuple[str, ...]):
    """
    A module `__getattr__` for dasrust's module answering each listed name
    with dascore's object, and any other name as its own `__getattr__` does.
    """

    def forward(name: str):
        if name in names:
            try:
                return getattr(theirs, name)
            except AttributeError:
                return importlib.import_module(f"{theirs.__name__}.{name}")
        if own is None:
            raise AttributeError(f"module {ours.__name__!r} has no attribute {name!r}")
        return own(name)

    return forward


def forwards() -> list[tuple[ModuleType, object, object]]:
    """Each dasrust module given names, with its own `__getattr__` and the swap's."""
    found = []
    for our_suffix, their_suffix, names in FORWARDED:
        ours = importlib.import_module(f"dasrust{our_suffix}")
        theirs = importlib.import_module(f"dascore{their_suffix}")
        own = vars(ours).get("__getattr__")
        found.append((ours, own, forwarding(ours, own, theirs, names)))
    return found


FORWARDS = forwards()


class Swapped(ModuleType):
    """A dascore module seen from the suite: dasrust's object where it has one."""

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
    for parent, name, module in RENAMED:
        setattr(parent, name, module)
    for module, _, swapped in FORWARDS:
        module.__getattr__ = swapped


def pytest_report_header():
    """Name what the swap replaced."""
    names = sorted(getattr(value, "__name__", "?") for value in SWAPS.values())
    return f"dasrust_swap: dasrust's {', '.join(names)}"


def pytest_unconfigure():
    """Put Python's import and dasrust's modules back."""
    builtins.__import__ = _real_import
    for parent, name, _ in RENAMED:
        delattr(parent, name)
    for module, own, _ in FORWARDS:
        if own is None:
            del module.__getattr__
        else:
            module.__getattr__ = own
