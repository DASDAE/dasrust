"""Every name daso3 forwards to dascore is classified pure or producer."""

import tomllib
from pathlib import Path

import dascore
import dascore.cli  # imported by a test of the namespace, so always listed
import dascore.core
import dascore.testing  # imported by the interface tests, so always listed
import dascore.viz  # imported by any patch's viz, so always listed
import pytest

import daso3

LIST = tomllib.loads((Path(__file__).parent / "forwarded.toml").read_text())
NAMESPACES = {"top": (daso3, dascore), "core": (daso3.core, dascore.core)}


def _forwarded(ours, theirs):
    """The public names of dascore a daso3 namespace does not define itself."""
    own = set(vars(ours))
    return {n for n in dir(theirs) if not n.startswith("_") and n not in own}


class TestForwarded:
    """The checked-in list matches what daso3 forwards at the pin."""

    @pytest.mark.parametrize("space", sorted(NAMESPACES))
    def test_classified(self, space):
        """Each forwarded name is listed once; each listed name is forwarded."""
        pure, producers = (set(LIST[space][k]) for k in ("pure", "producers"))
        assert not pure & producers
        assert _forwarded(*NAMESPACES[space]) == pure | producers

    @pytest.mark.parametrize("space", sorted(NAMESPACES))
    def test_listed_names_are_dascores(self, space):
        """Each listed name, asked of daso3's namespace, is dascore's object."""
        ours, theirs = NAMESPACES[space]
        names = [*LIST[space]["pure"], *LIST[space]["producers"]]
        assert [n for n in names if getattr(ours, n) is not getattr(theirs, n)] == []
