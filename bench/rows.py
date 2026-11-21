"""The ledger's rows: each times one call against dascore and against daso3."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def _nothing(dc):
    """No setup."""


@dataclass(frozen=True)
class Row:
    """One measured call: `setup(dc)` builds its input, `call(dc, input)` is timed."""

    name: str
    call: Callable[[Any, Any], Any]
    setup: Callable[[Any], Any] = _nothing


ROWS = (Row("get_example_patch", call=lambda dc, _: dc.get_example_patch()),)
