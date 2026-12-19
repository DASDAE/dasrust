"""The units core's table is what its generator writes from pint's registry."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import dascore
import pint
import pytest

ROOT = Path(__file__).parents[2]
TABLE = ROOT / "crates/dasrust-core/src/units/table.rs"


def named() -> tuple[str, str]:
    """The pint and dascore releases the table says it is of."""
    text = TABLE.read_text(encoding="utf-8")
    found = re.search(r"pint (\S+)'s unit registry as dascore (\S+)'s", text)
    return found[1], found[2]


def test_table_is_of_the_pins():
    """The table is of the pint the tests pin and the dascore dasrust pins."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins = {}
    for spec in project["project"]["optional-dependencies"]["test"]:
        if found := re.fullmatch(r"(pint|dascore)(?:\[\w+\])?==(\S+)", spec):
            pins[found[1]] = found[2]
    assert named() == (pins["pint"], pins["dascore"])
    assert f"dascore=={pins['dascore']}" in project["project"]["dependencies"]


def test_table_is_generated():
    """Regenerated under the releases it names, the table is unchanged."""
    if named() != (pint.__version__, dascore.__version__):
        pytest.skip("the installed pint or dascore is not the pins")
    # its own process: the generator replaces dascore's registry
    script = ROOT / "scripts/units_table.py"
    out = subprocess.run(
        [sys.executable, script, "--print"], capture_output=True, check=True
    )
    assert out.stdout.decode() == TABLE.read_text(encoding="utf-8")
