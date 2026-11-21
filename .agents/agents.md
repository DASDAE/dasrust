# DASO3 agent guide

DASO3 (`daso3`) implements dascore's spool, catalog, coordinates and lazy arrays in Rust, behind thin Python wrappers. `import daso3 as dc` stands in for `import dascore as dc` on the API listed in `docs/mvp_api.md`. dascore is a runtime dependency: processing, readers without a Rust kernel, units, config and viz come from it.

## Rules

- **Copy nothing from dascore, code or tests.** Read dascore to learn its behaviour, build that behaviour here, and check it with boundary tests. Leave its internal structure behind.
- **Python is wrappers only.** It holds:
  - signatures and docstrings;
  - conversion of Python values (quantities, datetime-likes, dtypes) into engine values;
  - conversion to and from dascore objects at the edge.

  Logic belongs in Rust. Python line count is tracked, and a change that grows it says why.
- **Core and bindings stay apart.** `crates/daso3-core` holds the logic, has no pyo3, and is tested with `cargo test`. `crates/daso3-py` only translates types.
- **Data crosses the boundary as Arrow or numpy buffers.** Arrow goes through the PyCapsule interface. Copy only where a caller needs to own the data.
- **Behaviour matches dascore dev at the pinned commit** (`pyproject.toml`). Each deliberate difference goes in `docs/deviations.md` with the test that pins it.
- **Scale work waits for the scale pass**, unless a design choice would block scaling later.
- **Keep it pretty.**
  - Small modules with one job each, named in the domain's terms.
  - No dead code, and no shims kept just in case.
  - Comments explain intent only. The reasoning behind a change goes in the commit message.

## Layout

- `crates/daso3-core/`: coordinates, patch metadata, the relation (Arrow), catalog and index, planning, lazy arrays and buffer filling, native readers.
- `crates/daso3-py/`: pyo3 bindings, built as `daso3._engine`.
- `python/daso3/`: the wrappers and dascore's namespace with daso3's pieces in place.
- `tests/`: pytest, mirroring `python/daso3`; Rust unit tests sit next to the code.
- `bench/`: the ledger, with a dascore column for each row.
- `docs/`: the plan, the MVP API, deviations and design notes.

## Checks

`scripts/check.sh` runs every check, in this order, inside `.venv`:

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
maturin develop --release --skip-install   # rebuilds daso3/_engine in place
ruff check python tests bench
ruff format --check python tests bench
pytest tests -n 3
```

It points `PYO3_PYTHON` at the venv's Python, so cargo and maturin share one build cache. Set the venv up once, and rerun the last line after changing `pyproject.toml`:

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python maturin
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release --uv -E test,dev
```

Benchmarks run one at a time: `OMP_NUM_THREADS=1 .venv/bin/python bench/run.py LABEL` writes `bench/results/LABEL.json`, and `.venv/bin/python bench/summarize.py` prints the ledger.

## Tests

- **Boundary tests.** Run the same public call through dascore and through daso3, then compare the results with `tests/boundary.py`: data, coordinates, attrs, frames, errors and warnings. Generated cases are seeded.
- **Behaviour, not internals.** Test public behaviour. Each Rust module tests its own invariants.
- **Organization.** Group tests in classes, and keep fixtures close to where they are used.

## Commits

- One logical change per commit, written as the repo owner: no AI or tool attribution, no Co-Authored-By trailers, and no other libraries named.
- The repo is local only. Push nowhere until Derrick says.
- Don't hard-wrap Markdown prose.
