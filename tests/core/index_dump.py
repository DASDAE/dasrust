"""
An index file's contents, keyed so two indexes of one directory compare.

Row ids and stamps are left out, rows are keyed by source path and patch
key, attr cells by attr name and kind, and links by definition key. The
whole dump holds every row; the content dump only what a patch references,
for comparing an updated index, which keeps the definitions and attr
columns of sources since removed, with a fresh one. Run as a script, it
prints the dump of the file given as JSON, so a test reads an index in a
process of its own.
"""

import json
import sqlite3
import sys


def _columns(con, table):
    return [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]


def _rows(con, table):
    names = _columns(con, table)
    return [
        dict(zip(names, r, strict=True))
        for r in con.execute(f'SELECT * FROM "{table}"')
    ]


def dump(path, whole=True) -> dict:
    """What an index holds: whole, schema included, or what patches reference."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out = {}
    if whole:
        rows = con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master")
        out["master"] = sorted(rows.fetchall())
    meta = _rows(con, "meta_data")[0]
    meta.pop("last_indexed_ns")
    out["meta"] = meta
    sources = {r["source_row"]: r for r in _rows(con, "sources")}
    out["sources"] = sorted(
        (
            sorted(
                (k, v)
                for k, v in r.items()
                if k not in ("source_row", "last_indexed_ns")
            )
            for r in sources.values()
        ),
        key=repr,
    )
    keys, patches = {}, []
    for r in _rows(con, "patches"):
        key = (sources[r.pop("source_row")]["source_path"], r["source_patch_key"])
        keys[r.pop("patch_row")] = key
        patches.append((key, sorted(r.items())))
    out["patches"] = sorted(patches, key=repr)
    meta = {
        r["column_name"]: (r["attr_name"], r["value_kind"])
        for r in _rows(con, "attr_meta")
    }
    attrs = []
    for r in _rows(con, "attrs"):
        key = keys[r.pop("patch_row")]
        attrs.append(
            (
                key,
                sorted(((meta[c], v) for c, v in r.items() if v is not None), key=repr),
            )
        )
    out["attrs"] = sorted(attrs, key=repr)
    units = {
        (r["attr_name"], r["value_kind"]): r["units"] for r in _rows(con, "attr_meta")
    }
    held = {name for _, values in attrs for name, _ in values}
    out["attr_units"] = sorted(
        ((list(k), v) for k, v in units.items() if k in held), key=repr
    )
    defs = {r.pop("coord_row"): r for r in _rows(con, "coord_defs")}
    links = []
    for r in _rows(con, "patch_coords"):
        d = defs[r["coord_row"]]
        links.append(
            (
                keys[r["patch_row"]],
                r["coord_name"],
                r["coord_dims"],
                d["def_key"],
                r["dtype"],
            )
        )
    out["links"] = sorted(links, key=repr)
    used = set(defs) if whole else {r["coord_row"] for r in _rows(con, "patch_coords")}
    out["defs"] = sorted(
        (sorted(d.items()) for c, d in defs.items() if c in used), key=repr
    )
    out["runs"] = sorted(
        (
            (defs[r["coord_row"]]["def_key"], sorted(r.items())[1:])
            for r in _rows(con, "coord_runs")
            if r["coord_row"] in used
        ),
        key=repr,
    )
    variants = con.execute("SELECT * FROM coord_variants")
    out["variants"] = sorted(variants.fetchall(), key=repr)
    con.close()
    return out


if __name__ == "__main__":
    sys.stdout.write(json.dumps(dump(sys.argv[1], whole=sys.argv[2:] != ["content"])))
