"""The reader ledger's read rows leave out the registry files dascore refuses."""

import importlib.util
import sys
from pathlib import Path

import dascore
import pytest
from dascore.exceptions import InvalidFiberFileError
from dascore.utils.downloader import fetch

BENCH = Path(__file__).parents[2] / "bench"


@pytest.fixture(scope="module")
def formats():
    """bench/formats.py, which imports its neighbours by name."""
    sys.path.insert(0, str(BENCH))
    try:
        spec = importlib.util.spec_from_file_location("formats", BENCH / "formats.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(BENCH))
    return module


def test_febus_reads(formats):
    """The Febus files a read refuses are those the read rows leave out."""
    refused = set()
    for name in formats.REGISTRY["Febus"]:
        try:
            dascore.read(fetch(name))
        except InvalidFiberFileError:
            refused.add(name)
    assert refused == formats.UNREADABLE
