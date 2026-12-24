//! What the fuzz targets share: each input is written to a file and opened
//! as the native readers open one, then detected, walked, or scanned and
//! read by the kernels named; or read by the Rust API, from the file and from
//! memory. Any input must give an answer or a decline: never a panic, an
//! abort, a hang, or memory far beyond its size.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use dasrust::{Patch, by_number};
use dasrust_core::io::detect::Detector;
use dasrust_core::io::file::File;
use dasrust_core::io::h5::{Elem, Result, read};
use dasrust_core::io::kernels::found::{Constant, Ctx, NameSet, Named, Snap};
use dasrust_core::io::kernels::hdf5::dasdae;
use dasrust_core::io::kernels::{self, Kernel, Natives};
use dasrust_core::lazy::fill::Readers;
use dasrust_core::lazy::source::{OnChange, Stored};
use dasrust_core::manager::CoordManager;
use dasrust_core::values::CoordDType;
use dasrust_core::values::{DType, Opaque};

/// The most bytes one read of a window takes.
const READ_BYTES: u64 = 1 << 20;
/// The most samples a window takes along an axis.
const AXIS: u64 = 64;
/// The most objects a walk of a file's tree visits.
const OBJECTS: usize = 256;

/// The most samples of a patch loaded whole.
const SAMPLES: usize = 1 << 18;

/// The file each input is written to, one per process, in the temp dir.
fn scratch() -> &'static PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| std::env::temp_dir().join(format!("dasrust-fuzz-{}", std::process::id())))
}

/// The input as the readers open a file; None where they open none. A
/// scratch file that cannot be written fails the run rather than leaving
/// every input untried.
pub fn open(data: &[u8]) -> Option<File> {
    std::fs::write(scratch(), data).expect("the input written to its file");
    File::open(scratch()).ok().flatten()
}

/// The Rust API's patches of the input, loaded: from its file, and from
/// memory, which must give the same ones or the same error. A patch stating
/// more samples than `SAMPLES` is not loaded, as a few bytes may state any
/// number of them.
pub fn read_bytes(data: &[u8]) {
    std::fs::write(scratch(), data).expect("the input written to its file");
    let read = dasrust::read(scratch());
    let huge = |patch: &Patch| {
        let count = patch
            .shape()
            .iter()
            .try_fold(1, |n: usize, &x| n.checked_mul(x));
        count.is_none_or(|n| n > SAMPLES)
    };
    if read.iter().flatten().any(huge) {
        return;
    }
    let loaded = |found: dasrust::Result<Vec<Patch>>| {
        let loaded: dasrust::Result<Vec<Patch>> =
            found.and_then(|found| found.iter().map(Patch::load).collect());
        loaded.map_err(|why| why.to_string())
    };
    let stored = loaded(read);
    let name = scratch().to_str().expect("a temp dir named in UTF-8");
    match (loaded(dasrust::read_bytes(name, data.to_vec())), stored) {
        (Ok(found), Ok(stored)) => {
            assert_eq!(found.len(), stored.len());
            assert!(found.iter().zip(&stored).all(|(a, b)| same(a, b)));
        }
        (found, stored) => assert_eq!(found.map(drop), stored.map(drop)),
    }
}

/// Whether two patches hold the same samples and labels, a NaN or NaT the
/// same as another.
fn same(a: &Patch, b: &Patch) -> bool {
    let samples = by_number!(&a.dtype().dtype, T => {
        let (a, b) = (a.view::<T>().unwrap(), b.view::<T>().unwrap());
        a.iter().zip(&b).all(|(x, y)| x == y || format!("{x:?}{y:?}") == "NaNNaN")
    }, _ => a.dtype() == b.dtype());
    let labels = |patch: &Patch| -> Vec<String> {
        let coords = patch.coordinates();
        let text = coords.map(|c| format!("{:?}", (c.name(), c.dims(), c.units(), c.labels())));
        text.collect()
    };
    samples && a.shape() == b.shape() && labels(a) == labels(b)
}

/// Every detector's answer for the input.
pub fn detect(data: &[u8], detectors: &[Detector]) {
    let Some(file) = open(data) else { return };
    for detector in detectors {
        let _ = detector.answer(&file, "1");
    }
}

/// Every object of the input's HDF5 tree, from the root, and a window of
/// each dataset of numbers.
pub fn walk(data: &[u8]) {
    let Some(file) = open(data) else { return };
    let mut paths = vec!["/".to_string()];
    let mut seen = HashSet::new();
    while let Some(path) = paths.pop() {
        if seen.len() >= OBJECTS {
            break;
        }
        let Ok(Some(obj)) = file.obj(&path) else {
            continue;
        };
        if !seen.insert(obj.address) {
            continue;
        }
        let _ = obj.listed_attrs();
        if let Ok(Some(members)) = obj.members() {
            for (name, _) in members {
                paths.push(format!("{}/{name}", path.trim_end_matches('/')));
            }
        }
        if let Some((ds, info)) = obj.dataset()
            && let Elem::Num(num, _) = info.elem
        {
            for windows in windows(&info.shape, num.size() as u64) {
                let mut out = vec![0u8; bytes(&windows, num.size() as u64)];
                let _ = read::window(&file, ds, info, &windows, &mut out);
            }
        }
    }
}

/// The patches the kernels named find in the input, under both snaps, and
/// windows of each read by its kernel and by the offsets it states.
pub fn scan(data: &[u8], names: &[&str]) {
    let Some(file) = open(data) else { return };
    for kernel in kernels::KERNELS
        .iter()
        .filter(|k| names.contains(&k.name()))
    {
        if kernel.name() == dasdae::DASDAE.name() {
            scan_dasdae(&file);
            continue;
        }
        for snap in [Snap::All(true), Snap::All(false)] {
            let mut units = units;
            let mut sets = sets;
            let mut ctx = Ctx {
                snap,
                max_shift: 0.2,
                max_shift_text: "0.2".into(),
                limit: 256,
                units: &mut units,
                sets: &mut sets,
                kept: vec![],
                warned: vec![],
                undecoded: false,
                held: false,
            };
            let Ok(found) = kernels::found(*kernel, &file, &mut ctx) else {
                continue;
            };
            for patch in &found.patches {
                let plain = match &patch.source {
                    Named::Dataset(_, plain) => plain.clone(),
                    _ => None,
                };
                let key = patch.source.key();
                read_patch(*kernel, &file, key, &patch.coords, &patch.dtype, plain);
            }
        }
    }
}

fn scan_dasdae(file: &File) {
    for snap in [dasdae::Snap::Default, dasdae::Snap::Off] {
        let shift = dasdae::Shift {
            max_shift: 0.2,
            limit: 256,
        };
        let mut units = units;
        let Ok(groups) = dasdae::metadata(file, None, snap, shift, &mut units) else {
            continue;
        };
        for group in groups {
            let kernel = &dasdae::DASDAE;
            read_patch(
                kernel,
                file,
                &group.key,
                &group.coords,
                &group.dtype,
                group.plain,
            );
        }
    }
}

/// Windows of a patch's data, read by its kernel, and by the offsets its
/// source states where it states them.
fn read_patch(
    kernel: &dyn Kernel,
    file: &File,
    key: &str,
    coords: &CoordManager,
    dtype: &str,
    plain: Option<(dasrust_core::lazy::source::Layout, Vec<u64>)>,
) {
    let Ok(shape) = coords.shape() else { return };
    let shape: Vec<u64> = shape.into_iter().map(|n| n as u64).collect();
    for dtype in dtypes(dtype) {
        let item = dtype.dtype.itemsize() as u64;
        for windows in windows(&shape, item) {
            let mut out = vec![0u8; bytes(&windows, item)];
            let _ = kernel.read(file, key, &windows, &dtype, &mut out);
        }
        let Some((layout, extent)) = &plain else {
            continue;
        };
        let Some(&(format, version)) = kernel.stands_for().first() else {
            continue;
        };
        let stored = Stored {
            path: Arc::from(file.path.to_string_lossy().as_ref()),
            format: format.into(),
            version: version.into(),
            key: key.into(),
            origin_id: "".into(),
            dtype: dtype.clone(),
            layout: Some(layout.clone()),
            stat: Some(file.stat),
            on_change: OnChange::Refuse,
            plain: None,
        };
        let natives = Natives::new(vec![(format.to_uppercase(), version.to_string())]);
        let at: Vec<i64> = extent.iter().map(|&n| n as i64).collect();
        for windows in windows(extent, item) {
            let mut out = vec![0u8; bytes(&windows, item)];
            let windows: Vec<(i64, i64)> =
                windows.iter().map(|&(a, z)| (a as i64, z as i64)).collect();
            let _ = natives.read(&stored, &windows, &at, &mut out);
        }
    }
}

/// The stored dtypes `str(dtype)` names, in either byte order; one-byte
/// text as MiniSEED's text records hold it.
fn dtypes(name: &str) -> Vec<CoordDType> {
    let mut out: Vec<CoordDType> = vec![];
    if name == "|S1" {
        let text = Opaque {
            descr: "|S1".into(),
            name: "|S1".into(),
            itemsize: 1,
            kind: 'S',
        };
        out.push(CoordDType::native(DType::Opaque(text)));
    }
    for kind in [
        "b1", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", "M8[ns]",
    ] {
        for order in ['<', '>'] {
            let Some((dtype, big_endian)) = DType::parse(&format!("{order}{kind}")) else {
                continue;
            };
            let found = CoordDType { dtype, big_endian };
            if found.name() == name && !out.contains(&found) {
                out.push(found);
            }
        }
    }
    out
}

/// A window at the start of an array, one about its middle (past the
/// first record or chunk of a long axis) and one at its end, each at most
/// `AXIS` samples an axis and `READ_BYTES` in all.
fn windows(shape: &[u64], item: u64) -> Vec<Vec<(u64, u64)>> {
    let mut lengths: Vec<u64> = shape.iter().map(|&n| n.min(AXIS)).collect();
    while lengths
        .iter()
        .try_fold(item, |n, &k| n.checked_mul(k))
        .is_none_or(|n| n > READ_BYTES)
    {
        let Some(longest) = lengths.iter_mut().max() else {
            break;
        };
        *longest /= 2;
    }
    let head = lengths.iter().map(|&k| (0, k)).collect();
    let middle = shape
        .iter()
        .zip(&lengths)
        .map(|(&n, &k)| (n / 2 - k / 2, n / 2 - k / 2 + k))
        .collect();
    let tail = shape
        .iter()
        .zip(&lengths)
        .map(|(&n, &k)| (n - k, n))
        .collect();
    vec![head, middle, tail]
}

fn bytes(windows: &[(u64, u64)], item: u64) -> usize {
    windows.iter().map(|(a, z)| z - a).product::<u64>() as usize * item as usize
}

/// Units as dascore spells them: none for no text, else the text.
fn units(text: &str) -> Result<Option<Arc<str>>> {
    Ok((!text.is_empty()).then(|| text.into()))
}

/// The names of a set dascore holds, as the kernels copy them.
fn sets(set: NameSet) -> Result<Vec<String>> {
    let name = match set {
        NameSet::TdmsAttrs => "tdms.attr_names",
    };
    let names = kernels::constants().find_map(|(n, c)| match c {
        Constant::Names(names) if *n == name => Some(*names),
        _ => None,
    });
    Ok(names
        .unwrap_or_default()
        .iter()
        .map(|s| s.to_string())
        .collect())
}

/// The input's bytes, as the byte detectors read them.
pub const BYTE_DETECTORS: &[Detector] = &[
    Detector::Dasarrow,
    Detector::Mseed,
    Detector::Sac,
    Detector::Segy,
    Detector::Tdms,
];
