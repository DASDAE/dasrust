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

spool = dc.spool("recordings").update()   # a folder of files, or one file
print(spool.get_contents()[["time_min", "time_max", "time_step"]])

hour = spool.select(time=("2026-03-01T23:30", "2026-03-02T00:30"))
print(hour.get_gaps())

windows = hour.chunk(time=600, overlap=300)   # files joined, then cut; seconds
filtered = windows.map(lambda patch: patch.pass_filter(time=(1, 5)))   # a list
dc.write(dc.spool(filtered), "filtered.h5", "DASDAE")
```

The API is dascore's, and so is its documentation: the [tutorials](https://dascore.org/tutorial/spool.html), and for a method's options `import dascore` and `help(dascore.Spool.chunk)`. What dasrust implements itself is listed for developers in [`docs/mvp_api.md`](https://github.com/DASDAE/dasrust/blob/main/docs/mvp_api.md). It takes the rest from dascore, which it depends on, pinned to one release. Between two releases the tests may run on a later commit of dascore, which [`ci.yml`](https://github.com/DASDAE/dasrust/blob/main/.github/workflows/ci.yml) then names (`DASCORE`). Processing methods from dascore work on its patches.

The traces of miniSEED and SAC files are labelled by their SEED ids, `NET.STA.LOC.CHA` along `seed_id`, as in the dascore after 1.0.0b1 (DASDAE/dascore#1867). dascore 1.0.0b1 itself, which DASRust depends on until then, numbers them along `channel`. Select stations and channels by name, by a list of names or by a pattern: `spool.select(station="ANMO", channel="HH*")`.

Live data, from a network or a cable, come as spools too: `dc.stream` ([`docs/streaming.md`](https://github.com/DASDAE/dasrust/blob/main/docs/streaming.md)).

Call `update()` before each reading of an archive that grows, such as a network's files of today:

```python
import numpy as np

spool = spool.update()   # only new and changed files are read
last = spool.select(time=(np.datetime64("now") - np.timedelta64(120, "s"), None))
for patch in last.chunk(time=60):
    print(patch.data.std())
```

Records added at the end of a miniSEED file since then don't disturb the reading, and are there after the next `update()`. They can make a patch another one, as where one of several stations in a file is ahead of the others, or a recorder's clock drifts: the error says to update. A last record that is only half written is left out, with a warning.

Good to know:

- `update()` finds the files that are new, changed or gone since the last time. It keeps an index in the folder, or in your cache where that can't be written, `.dasrust_index.sqlite3`.
- `chunk` joins nothing across a gap, and windows start anew after one. A last window that is not full is left out, unless `keep_partial=True`.
- `chunk(time=None)` joins the files of a recording without cutting windows: `spool.select(station="ANMO", channel="*Z").chunk(time=None)`.
- A patch from files is read again by each method. Call `load()` first if you use it more than once.
- Write what you process to a new file, as DASDAE (`.h5`): in a file that exists, a patch of the same traces and times takes the place of the old one. miniSEED and SAC files are written by the Rust API only.
- After `decimate` or `resample`, the rate is in `patch.get_coord("time").step`. An attribute such as `sample_rate` stays as the recorder stated it.
- `chunk` joins patches whose sampling steps differ by less than 5 % on their mean step, and labels can move by many samples. `with dc.config_context(sampling_group_tolerance=0.01):` makes it 1 %, and the Rust API's `max_drift` limits how far labels move.
- Where patches overlap, `chunk` keeps the samples of the one that starts first and leaves the later one's out, also where they lie between the first one's labels.

The Rust API is the [`dasrust`](https://crates.io/crates/dasrust) crate: patches and memory spools read, selected and merged with no Python.

Status: early development. See [`docs/plan.md`](https://github.com/DASDAE/dasrust/blob/main/docs/plan.md) and the [changelog](https://github.com/DASDAE/dasrust/blob/main/CHANGELOG.md).
