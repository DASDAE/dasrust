"""
A pytest plugin that runs dascore's own benchmark files on dasrust.

After collection, each test module's `dascore` (imported as `dc`) becomes
`dasrust`, and each module-level name it imported from dascore that dasrust
replaces becomes dasrust's. Fixtures then build dasrust objects, while
dascore's processing code runs on them as in real use. The benchmark files
are not edited.

    pytest -p dascore_swap ...   (with bench/ on PYTHONPATH)

With DASRUST_SWAPPED set to a path, the swapped names and the engine's
thread count are written there as JSON.
"""

import json
import os
import types
from pathlib import Path

import dascore

import dasrust


def _from_dascore(value) -> bool:
    """Whether value is a dascore module or an object dascore defines."""
    if isinstance(value, types.ModuleType):
        return value.__name__.split(".")[0] == "dascore"
    return str(getattr(value, "__module__", "")).split(".")[0] == "dascore"


def replacement(name: str, value):
    """DASRust's object for a module's global `name`, or None to keep it."""
    if value is dascore:
        return dasrust
    if not _from_dascore(value) or isinstance(value, types.ModuleType):
        return None
    ours = getattr(dasrust, name, None)
    return ours if ours is not None and not _from_dascore(ours) else None


def pytest_collection_finish(session):
    """Swap the collected modules' dascore names for dasrust's."""
    modules = {x.module for x in session.items if getattr(x, "module", None)}
    swapped = {}
    for module in sorted(modules, key=lambda x: x.__name__):
        for name, value in list(vars(module).items()):
            new = replacement(name, value)
            if new is not None:
                setattr(module, name, new)
                swapped.setdefault(module.__name__, []).append(name)
    if path := os.environ.get("DASRUST_SWAPPED"):
        out = {"swapped": swapped, "threads": dasrust.get_num_threads()}
        Path(path).write_text(json.dumps(out, indent=2) + "\n")
