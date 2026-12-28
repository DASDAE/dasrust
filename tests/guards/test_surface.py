"""
The names dascore reads on a lazy patch's data source, which dasrust provides.

An AST pass over the installed dascore follows, within each function,
`._source` and the local names assigned from it, and collects every
attribute read on one. dascore's own guard checks what it reads on
coordinates, managers, lazy arrays and spools against its interfaces, and
`tests/core/test_dascore_interfaces.py` that dasrust's classes give every
member those state; no interface states a data source, so this guard keeps
its names.
"""

import ast
from pathlib import Path

import dascore

# The names dascore reads on a data source, kept so a pin move that
# changes them shows.
SOURCE = {
    "chunk_rows",
    "detach",
    "discard",
    "format",
    "get_resource",
    "key",
    "narrow",
    "offsets",
    "path",
    "planned",
    "source",
    "version",
}


def _holds_source(node, names) -> bool:
    """Whether an expression is a data source: `._source`, or a name of one."""
    if isinstance(node, ast.Name):
        return node.id in names
    return isinstance(node, ast.Attribute) and node.attr == "_source"


class _Reads(ast.NodeVisitor):
    """Attribute reads on data sources, function by function."""

    def __init__(self):
        self.found = set()
        self.names = set()

    def visit_FunctionDef(self, node):
        outer, self.names = self.names, set()
        self.generic_visit(node)
        self.names = outer

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Assign(self, node):
        self.generic_visit(node)
        held = _holds_source(node.value, self.names)
        for target in node.targets:
            if isinstance(target, ast.Name):
                (self.names.add if held else self.names.discard)(target.id)

    def visit_Attribute(self, node):
        if _holds_source(node.value, self.names):
            self.found.add(node.attr)
        self.generic_visit(node)


class TestSurface:
    """dascore reads on a data source the names dasrust's provide."""

    def test_sources(self):
        """The names read on data sources are those D2 has to provide."""
        root = Path(dascore.__file__).parent
        reads = _Reads()
        for path in sorted(root.rglob("*.py")):
            if not path.relative_to(root).as_posix().startswith("tests"):
                reads.visit(
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                )
        assert reads.found == SOURCE
