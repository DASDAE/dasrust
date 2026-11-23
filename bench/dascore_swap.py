"""
A pytest plugin that runs dascore's own benchmark files on daso3.

After collection, each test module's `dascore` (imported as `dc`) becomes
`daso3`, and each module-level name it imported from dascore that daso3
replaces becomes daso3's. Fixtures then build daso3 objects, while
dascore's processing code runs on them as in real use. The benchmark files
are not edited.

    pytest -p dascore_swap ...   (with bench/ on PYTHONPATH)

With DASO3_SWAPPED set to a path, the swapped names and the engine's
thread count are written there as JSON.
"""

import json
import os
import types
from pathlib import Path

import dascore

import daso3


def _from_dascore(value) -> bool:
    """Whether value is a dascore module or an object dascore defines."""
    if isinstance(value, types.ModuleType):
        return value.__name__.split(".")[0] == "dascore"
    return str(getattr(value, "__module__", "")).split(".")[0] == "dascore"


def replacement(name: str, value):
    """daso3's object for a module's global `name`, or None to keep it."""
    if value is dascore:
        return daso3
    if not _from_dascore(value) or isinstance(value, types.ModuleType):
        return None
    ours = getattr(daso3, name, None)
    return ours if ours is not None and not _from_dascore(ours) else None


def pytest_collection_finish(session):
    """Swap the collected modules' dascore names for daso3's."""
    modules = {x.module for x in session.items if getattr(x, "module", None)}
    swapped = {}
    for module in sorted(modules, key=lambda x: x.__name__):
        for name, value in list(vars(module).items()):
            new = replacement(name, value)
            if new is not None:
                setattr(module, name, new)
                swapped.setdefault(module.__name__, []).append(name)
    if path := os.environ.get("DASO3_SWAPPED"):
        out = {"swapped": swapped, "threads": daso3.get_num_threads()}
        Path(path).write_text(json.dumps(out, indent=2) + "\n")
