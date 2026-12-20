"""The explicit, lazy boundary to the implementation we borrow."""

import importlib
import tomllib
from pathlib import Path

TABLE = tomllib.loads(Path(__file__).with_name("borrowed.toml").read_bytes().decode())
_NAMES = {k: v for area in TABLE["names"].values() for k, v in area.items()}


def _resolve(target):
    module, _, attr = target.partition(":")
    value = importlib.import_module(module)
    for part in filter(None, attr.split(".")):
        value = getattr(value, part)
    return value


def __getattr__(name):
    """Resolve a borrowed name once; importing this module imports no dascore."""
    if name not in _NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = _resolve(_NAMES[name])
    return globals()[name]


def live(name):
    """Read a replaceable module attribute at the time it is used."""
    return _resolve(_NAMES[name])


def forward(space, name):
    """Forward only the namespace members declared by the boundary table."""
    if name in TABLE["forward"][space]:
        return _resolve(TABLE["forward"][space][name]["target"])
    ours = "dasrust" if space == "top" else f"dasrust.{space}"
    raise AttributeError(f"module {ours!r} has no attribute {name!r}")
