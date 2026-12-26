# dasrust

Patches and spools of DAS and seismic data in Rust, with no Python: files read natively, data lazy or read in place from the caller's memory, coordinates labelled as [dascore](https://github.com/DASDAE/dascore) labels them, and selections and merges with dascore's answers. It is the Rust API of [DASRust](https://github.com/DASDAE/dasrust), whose Python package stands in for dascore's spools, coordinates and lazy arrays.

It reads miniSEED, SAC, SEG-Y, TDMS, DASCore's Arrow patches and several HDF5 DAS formats; writes miniSEED and SAC; selects patches and spools by value, by sample, by attrs and by text codes; and merges a spool's members along a dimension. Spools are held in memory, or opened over a directory with the `index` feature: `Spool::open(dir)` reads the Rust API's own index of the directory as it stands, or builds one where there is none, and `update()` brings it up to date. dasrust's Python keeps another, with its own `update()`: files that only one of them has found are not seen by the other. Releases before 0.1 may change any part of the API; the [changelog](https://github.com/DASDAE/dasrust/blob/main/CHANGELOG.md) says what changed.

## Usage

Read a day of hourly miniSEED files, pick one station's channels over ten minutes, and join the pieces across files:

```rust,no_run
use dasrust::{Query, Range, Spool};

fn main() -> dasrust::Result<()> {
    // Each file's patches, their samples decoded only when viewed or loaded.
    let mut patches = Vec::new();
    for hour in 0..24 {
        patches.extend(dasrust::read(format!("day/{hour:02}.mseed"))?);
    }
    let spool = Spool::new(patches)?;

    // Codes are text coordinates along `seed_id`; times are nanoseconds
    // since the epoch, here 2024-01-02T03:04:05.
    let start = 1_704_164_645_000_000_000;
    let picked = spool.select(&[
        ("station", Query::Equal("STA1".into())),
        ("channel", Query::Glob("HH?".into())),
        ("time", Range::times(start, start + 600_000_000_000).into()),
    ])?;

    // One patch for each contiguous stretch, as `spool.chunk(time=None)`.
    for patch in picked.merge("time")?.iter() {
        let patch = patch?;
        let samples = patch.view::<i32>()?;
        println!("{:?} {:?}, first {:?}", patch.dims(), patch.shape(), samples.first());
    }
    Ok(())
}
```

Write a patch, or a spool to one miniSEED file. What a format cannot hold is refused, saying what would hold it:

```rust,no_run
use dasrust::{Mseed, Sac};

fn main() -> dasrust::Result<()> {
    let patch = &dasrust::read("in.mseed")?[0];
    patch.write_mseed("out.mseed", &Mseed::default().record_length(512))?;
    // One file a channel in a folder that exists, samples past float32 rounded.
    patch.write_sac_files("sac", &Sac::default().round_samples(true))?;
    Ok(())
}
```

## Features

Every feature but `index` is on by default (`cargo add dasrust --features index`):

| feature | adds |
|---|---|
| `spool` | memory spools, their selections and merges, and streams of live data |
| `index` | directory spools (`Spool::open`, `update`), on an index of a directory's patches, beside the one dasrust's Python keeps; it turns on `spool` and `readers`, and builds SQLite from C |
| `readers` | reading files: detection and the native kernels of the formats read as bytes; writing miniSEED and SAC |
| `hdf5` | the HDF5 formats, read without the C library |
| `parallel` | the engine's pool on threads |

A WebAssembly build turns the defaults off and takes `spool`, `readers` and `hdf5`, as the repository's checks build it. It cannot open files, so `read_bytes` takes the bytes of one.

## Licence

MIT.
