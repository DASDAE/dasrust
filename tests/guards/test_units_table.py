"""The units core's table is what its generator writes from pint's registry."""

import re
import subprocess
import sys
from pathlib import Path

import dascore
import pint
import pytest

ROOT = Path(__file__).parents[2]
TABLE = ROOT / "crates/dasrust-core/src/units/table.rs"


def test_table_is_generated():
    """Regenerated under the releases it names, the table is unchanged."""
    text = TABLE.read_text(encoding="utf-8")
    named = re.search(r"pint (\S+)'s unit registry as dascore (\S+)'s", text)
    if named.groups() != (pint.__version__, dascore.__version__):
        pytest.skip(f"the table is of pint {named[1]} and dascore {named[2]}")
    # its own process: the generator replaces dascore's registry
    script = ROOT / "scripts/units_table.py"
    out = subprocess.run(
        [sys.executable, script, "--print"], capture_output=True, check=True
    )
    assert out.stdout.decode() == text
