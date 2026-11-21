"""
The attribute names dascore reads on coordinates and managers.

An AST pass over the installed dascore follows, within each function,
expressions reached from `.coords` and parameters named `coords` or `cm`
(a manager), `coord_map[...]` and
`get_coord(...)` (a coordinate) and `._source` (a patch's data source),
and the local names assigned from them, and collects every attribute read
on one. dascore's own coordinate and manager modules are left out: their
code runs on dascore's objects only.
"""

import ast
from collections import defaultdict
from pathlib import Path

import dascore

SKIPPED = ("core/coords.py", "core/coordmanager.py")
# Parameters named so hold a manager, as `_dimension_indexers(coords, ...)`.
MANAGER_PARAMETERS = ("coords", "cm")


def _module(node) -> bool:
    """Whether an expression is a path into dascore's modules (`dc.proc`)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id in ("dascore", "dc")


def _kind(node, names):
    """What an expression holds: 'manager', 'coord', 'source' or None."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        if node.attr == "coords":
            return None if _module(node.value) else "manager"
        if node.attr == "_source":
            return "source"
        return None
    if isinstance(node, ast.Subscript):
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr == "coord_map":
            return "coord"
        return None
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return "coord" if name == "get_coord" else None
    return None


class _Reads(ast.NodeVisitor):
    """Attribute reads on tracked expressions, function by function."""

    def __init__(self):
        self.found = defaultdict(set)
        self.names = {}

    def visit_FunctionDef(self, node):
        outer, self.names = self.names, {}
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.arg in MANAGER_PARAMETERS:
                self.names[arg.arg] = "manager"
        self.generic_visit(node)
        self.names = outer

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Assign(self, node):
        self.generic_visit(node)
        kind = _kind(node.value, self.names)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if kind is None:
                    self.names.pop(target.id, None)
                else:
                    self.names[target.id] = kind

    def visit_Attribute(self, node):
        kind = _kind(node.value, self.names)
        if kind is not None:
            self.found[kind].add(node.attr)
        self.generic_visit(node)


def attribute_reads(root=None) -> dict[str, set[str]]:
    """{'manager' | 'coord' | 'source': names read} over dascore's code."""
    root = Path(root or Path(dascore.__file__).parent)
    reads = _Reads()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("tests") or relative in SKIPPED:
            continue
        reads.visit(ast.parse(path.read_text(), filename=str(path)))
    return dict(reads.found)
