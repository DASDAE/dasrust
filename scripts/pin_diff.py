"""
List the dascore functions daso3 mirrors that changed between two pins.

`docs/mirror.toml` maps each Rust module and Python edge function of daso3
to the dascore qualified names it mirrors, each with the hash of its source
at the pin. Run as

    python scripts/pin_diff.py OLD NEW

where OLD and NEW are dascore source trees (directories holding the
`dascore` package), or git refs of a dascore clone given with `--repo`. It
prints the mirrored names whose source changed, that were renamed (the same
source under another name) or that vanished: the work order for a pin move.
`--write TREE` sets every hash from TREE, refusing names it lacks.
"""

import argparse
import ast
import copy
import hashlib
import subprocess
import sys
import tomllib
from pathlib import Path

MANIFEST = Path(__file__).parents[1] / "docs" / "mirror.toml"


class Tree:
    """A dascore source tree: a directory, or a git ref of a clone."""

    def __init__(self, where: str, repo: str | None):
        self.where, self.repo = where, repo
        self._parsed: dict[str, ast.Module | None] = {}

    def text(self, relative: str) -> str | None:
        """A file's text, or None where the tree lacks it."""
        if self.repo is None:
            path = Path(self.where) / relative
            return path.read_text() if path.exists() else None
        out = subprocess.run(
            ["git", "-C", self.repo, "show", f"{self.where}:{relative}"],
            capture_output=True,
            text=True,
        )
        return out.stdout if out.returncode == 0 else None

    def module(self, dotted: str) -> tuple[str | None, ast.Module | None]:
        """A module's text and syntax tree, parsed once."""
        relative = dotted.replace(".", "/") + ".py"
        if relative not in self._parsed:
            text = self.text(relative)
            self._parsed[relative] = None if text is None else ast.parse(text)
        return self.text(relative), self._parsed[relative]


def _split(name: str, tree: Tree):
    """A qualified name as (module, its source, its tree, the path inside it)."""
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        source, module = tree.module(".".join(parts[:cut]))
        if module is not None:
            return source, module, parts[cut:]
    return None, None, parts


def _find(body, path):
    """The definition a path of names reaches through classes and functions."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in body:
        if isinstance(node, kinds) and node.name == path[0]:
            return node if len(path) == 1 else _find(node.body, path[1:])
    return None


def _digest(node) -> str:
    """A definition's hash: its syntax tree, its own name left out, so a
    renamed function hashes as it did and formatting changes nothing.
    """
    unnamed = copy.copy(node)
    unnamed.name = ""
    text = ast.dump(unnamed, include_attributes=False)
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def source_hash(name: str, tree: Tree) -> str | None:
    """The hash of a qualified name's source in a tree, or None if absent."""
    _, module, path = _split(name, tree)
    if module is None:
        return None
    node = _find(module.body, path)
    return None if node is None else _digest(node)


def _definitions(tree: Tree, module_name: str):
    """Every qualified definition in a module, with its source hash."""
    _, module = tree.module(module_name)
    out = {}

    def walk(body, prefix):
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}.{node.name}"
                out[_digest(node)] = name
                walk(node.body, name)

    if module is not None:
        walk(module.body, module_name)
    return out


def entries(manifest: dict):
    """(owner, qualified name, hash) of each mirrored name."""
    for owner, names in manifest.items():
        if owner == "pin":
            continue
        for name, digest in names.items():
            yield owner, name, digest


def diff(old: Tree, new: Tree, manifest: dict) -> list[str]:
    """What changed, was renamed or vanished, one line each."""
    lines = []
    for owner, name, digest in entries(manifest):
        before, after = source_hash(name, old), source_hash(name, new)
        if before is not None and before != digest:
            lines.append(
                f"stale     {name}: the manifest's hash is not OLD's ({owner})"
            )
        if after is None:
            moved = _definitions(new, _module_of(name, old) or "").get(before)
            what = f"renamed   {name} -> {moved}" if moved else f"vanished  {name}"
            lines.append(f"{what} ({owner})")
        elif before != after:
            lines.append(f"changed   {name} ({owner})")
    return lines


def _module_of(name: str, tree: Tree) -> str | None:
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        if tree.module(".".join(parts[:cut]))[1] is not None:
            return ".".join(parts[:cut])
    return None


def write(tree: Tree, manifest: dict, pin: str | None) -> int:
    """Set every hash from a tree; refuse names it lacks."""
    missing = []
    out = [
        "# What daso3 mirrors of dascore: each Rust module and Python edge",
        "# function, the dascore qualified names it mirrors, and each one's",
        "# source hash at the pin. scripts/pin_diff.py writes the hashes.",
        "",
        "[pin]",
        f'dascore = "{pin or manifest["pin"]["dascore"]}"',
    ]
    for owner, names in manifest.items():
        if owner == "pin":
            continue
        out += ["", f'["{owner}"]']
        for name in names:
            digest = source_hash(name, tree)
            if digest is None:
                missing.append(name)
            out.append(f'"{name}" = "{digest or ""}"')
    if missing:
        sys.stderr.write("not in the tree:\n  " + "\n  ".join(missing) + "\n")
        return 1
    MANIFEST.write_text("\n".join(out) + "\n")
    return 0


def main(argv=None) -> int:
    """Print the work order of a pin move, or write the hashes."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("old", nargs="?")
    parser.add_argument("new", nargs="?")
    parser.add_argument("--repo", help="a dascore clone OLD and NEW are refs of")
    parser.add_argument("--write", metavar="TREE", help="set the hashes from TREE")
    parser.add_argument("--pin", help="the commit --write records")
    args = parser.parse_args(argv)
    manifest = tomllib.loads(MANIFEST.read_text())
    if args.write:
        return write(Tree(args.write, args.repo), manifest, args.pin)
    if not (args.old and args.new):
        parser.error("give OLD and NEW, or --write TREE")
    lines = diff(Tree(args.old, args.repo), Tree(args.new, args.repo), manifest)
    sys.stdout.write(
        ("\n".join(lines) if lines else "no mirrored function changed") + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
