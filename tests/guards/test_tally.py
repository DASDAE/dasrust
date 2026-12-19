"""The processing tally runs, for each method it lists, a call of that method."""

import importlib.util
import re
from pathlib import Path

import dascore
import pytest

PATH = Path(__file__).parents[2] / "bench" / "processing.py"
SPEC = importlib.util.spec_from_file_location("processing", PATH)
TALLY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TALLY)
SPACE = type(dascore.get_example_patch().viz)
TARGETS = [(n, getattr(dascore.Patch, n).__doc__) for n in TALLY.methods()] + [
    (n, getattr(SPACE, n).__doc__) for n in TALLY.viz()
]


@pytest.mark.parametrize(("name", "doc"), TARGETS, ids=[n for n, _ in TARGETS])
def test_calls_its_target(name, doc):
    """The statements a target runs call it, not numpy's function of its name."""
    code = "".join(TALLY.source(name, doc))
    assert re.search(rf"(?<!\bnp)\.{name}\b", code), name
