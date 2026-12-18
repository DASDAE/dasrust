"""List followed and borrowed files changed between two dascore commits.

Run python scripts/pin_changes.py OLD NEW --repo /path/to/dascore.
The repository defaults to ../dascore; neither source tree is imported.
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def git(repo, *args):
    """Read git output, refusing invalid commits and repository paths."""
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def followed_files(record, borrowed, available):
    """Resolve borrowed modules in either tree and include the recorded files."""
    paths = {path for group in record["follows"].values() for path in group}
    targets = [x for group in borrowed["names"].values() for x in group.values()]
    targets += [
        x["target"] for group in borrowed["forward"].values() for x in group.values()
    ]
    targets += [x for group in borrowed["tables"].values() for x in group]
    targets += borrowed["methods"]
    for target in targets:
        parts = target.partition(":")[0].rstrip(".").split(".")
        if parts[0] != "dascore":
            continue
        while parts:
            stem = "/".join(parts)
            found = {f"{stem}.py", f"{stem}/__init__.py"} & available
            if found:
                paths.update(found)
                break
            parts.pop()
    return sorted(paths)


def changes(repo, old, new, record, borrowed):
    """Show a diff stat for each changed dependency file, including deletions."""
    available = set()
    for ref in (old, new):
        available.update(git(repo, "ls-tree", "-r", "--name-only", ref).splitlines())
    paths = followed_files(record, borrowed, available)
    if not paths:
        return ""
    return git(
        repo,
        "diff",
        "--stat",
        "--stat-name-width=1000",
        "--no-renames",
        old,
        new,
        "--",
        *paths,
    )


def main(argv=None):
    """Print the file-level work order for a pin move."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--repo", type=Path, default=ROOT.parent / "dascore")
    args = parser.parse_args(argv)
    record = tomllib.loads((ROOT / "docs/follows.toml").read_text())
    borrowed = tomllib.loads((ROOT / "python/dasrust/borrowed.toml").read_text())
    result = changes(args.repo, args.old, args.new, record, borrowed)
    sys.stdout.write(result or "no followed or borrowed file changed\n")


if __name__ == "__main__":
    main()
