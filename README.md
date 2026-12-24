# DASRust

Rust implementations of [dascore](https://github.com/DASDAE/dascore)'s spool, catalog, coordinates and lazy arrays, behind thin Python wrappers.

## Installation

DASRust needs Python 3.13 or newer. There are wheels for Linux (x86_64, arm64), macOS (Intel, Apple silicon) and Windows (x86_64), so no Rust compiler is needed.

With pip:

```bash
pip install dasrust
```

With uv, name the dascore version too. DASRust depends on a pre-release of dascore, which uv installs only when asked for it:

```bash
uv pip install dasrust dascore==1.0.0b1   # in an environment
uv add dasrust dascore==1.0.0b1           # in a project
```

For Rust, with no Python:

```bash
cargo add dasrust
```

## Usage

```python
import dasrust as dc   # in place of: import dascore as dc
```

`dasrust` covers the API listed in [`docs/mvp_api.md`](https://github.com/DASDAE/dasrust/blob/main/docs/mvp_api.md) and takes the rest from dascore, which it depends on, pinned to one release. Between two releases the tests may run on a later commit of dascore, which [`ci.yml`](https://github.com/DASDAE/dasrust/blob/main/.github/workflows/ci.yml) then names (`DASCORE`). Processing methods from dascore work on its patches.

The traces of miniSEED and SAC files are labelled by their SEED ids, `NET.STA.LOC.CHA` along `seed_id`, as in the dascore after 1.0.0b1 (DASDAE/dascore#1867). dascore 1.0.0b1 itself, which DASRust depends on until then, numbers them along `channel`.

Live data, from a network or a cable, come as spools too: `dc.stream` ([`docs/streaming.md`](https://github.com/DASDAE/dasrust/blob/main/docs/streaming.md)).

Good to know:

- A patch from files is read again by each method. Call `load()` first if you use it more than once.
- `chunk` joins patches whose sampling steps differ by less than 5 % on their mean step, and labels can move by many samples. The Rust API's `max_drift` limits that.
- Where patches overlap, `chunk` keeps the samples of the one that starts first and leaves the later one's out, also where they lie between the first one's labels.

The Rust API is the [`dasrust`](https://crates.io/crates/dasrust) crate: patches and memory spools read, selected and merged with no Python.

Status: early development. See [`docs/plan.md`](https://github.com/DASDAE/dasrust/blob/main/docs/plan.md) and the [changelog](https://github.com/DASDAE/dasrust/blob/main/CHANGELOG.md).
