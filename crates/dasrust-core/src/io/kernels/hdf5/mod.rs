//! The HDF5 formats' kernels, each reading a file's structure as h5py
//! shows it, and what they share: a dataset's layout, dtype and windows,
//! and a group's members.

pub mod ap_sensing;
pub mod dasdae;
pub mod dashdf5;
pub mod febus;
pub mod gdr;
pub mod h5simple;
pub mod header;
pub mod neubrex;
pub mod nokia;
pub mod odh4;
pub mod optodas;
pub mod prodml;
pub mod silixa;
pub mod terra15;

use std::sync::Arc;

use crate::io::h5::{self, Decline, Elem, File, Obj, Result, declined, read};
use crate::lazy::source::Layout;
use crate::manager::CoordManager;
use crate::values::{CoordDType, Store};

/// Where plain reads find a dataset's rows, with its shape, as
/// `_dataset_source` states them.
pub fn layout_of(obj: &Obj) -> Option<(Layout, Vec<u64>)> {
    let info = obj.info()?;
    Some((info.layout.clone()?, info.shape.clone()))
}

/// A group's members, as (name, is a group).
pub fn members(obj: &Obj) -> Result<Vec<(String, bool)>> {
    match obj.listed()? {
        Some(m) => Ok(m.to_vec()),
        None => declined("a dataset where a group belongs"),
    }
}

/// A group's member, declined where it has none of the name.
pub fn child(file: &File, obj: &Obj, name: &str) -> Result<Arc<Obj>> {
    file.obj(&format!("{}/{name}", obj.path.trim_end_matches('/')))?
        .ok_or_else(|| Decline::new("a member not found"))
}

/// The dtype a dataset of numbers is stored as.
pub fn dtype_of(obj: &Obj) -> Result<CoordDType> {
    let Some(Elem::Num(num, big)) = obj.info().map(|i| i.elem) else {
        return declined("data of a type not read natively");
    };
    Ok(CoordDType {
        dtype: num.dtype(),
        big_endian: big,
    })
}

/// Every value of a dataset of numbers, in C order.
pub fn read_numbers(obj: &Obj) -> Result<crate::values::Column> {
    let (ds, info) = obj.dataset().ok_or_else(|| Decline::new("a group"))?;
    let Elem::Num(num, big) = info.elem else {
        return Err(Decline::new("values of a type not read natively"));
    };
    let shape = h5::sizes(&info.shape)?;
    h5::bytes_of(&info.shape, num.size())?;
    let store = Store::new(num.dtype(), big, shape, ds.read_raw_bytes()?);
    store
        .column()
        .cloned()
        .ok_or_else(|| Decline::new("values not read"))
}

/// Declined where a dataset states more samples than its file could hold
/// (an unwritten or corrupt array's shape), so a reader making labels
/// from its shape makes no more than the file holds values.
pub fn holds(file: &File, data: &Obj) -> Result<()> {
    let info = data.info().ok_or_else(|| Decline::new("a group"))?;
    let samples = info.shape.iter().try_fold(1u64, |n, &k| n.checked_mul(k));
    let item = match info.elem {
        Elem::Num(num, _) => num.size() as u64,
        _ => 1,
    };
    h5::held(file.stat.size, samples.unwrap_or(u64::MAX), item).map(|_| ())
}

/// Declined where a patch's coordinates do not shape its stored data, as
/// dascore's read of it then raises.
pub fn fits(coords: &CoordManager, data: &Obj) -> Result<()> {
    let shape = coords.shape()?;
    let stored = data.info().map(|i| &i.shape[..]).unwrap_or_default();
    if shape.len() != stored.len() || shape.iter().zip(stored).any(|(a, b)| *a as u64 != *b) {
        return declined("coordinates of another shape than the data");
    }
    Ok(())
}

/// A window of the dataset a key names, or of `default` where the key is
/// empty, read as stored (`H5ArrayMixin.read_array`).
pub fn keyed_window(
    file: &File,
    key: &str,
    default: &str,
    windows: &[(u64, u64)],
    dtype: &CoordDType,
    out: &mut [u8],
) -> Result<()> {
    let path = if key.is_empty() { default } else { key };
    let data = file
        .obj(path)?
        .ok_or_else(|| Decline::new("no dataset at the key"))?;
    if dtype_of(&data)? != *dtype {
        return declined("data of another dtype");
    }
    let (ds, info) = data.dataset().ok_or_else(|| Decline::new("a group"))?;
    read::stored_window(file, ds, info, windows, out)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::{Duration, SystemTime};

    use super::*;
    use crate::io::kernels::{Failure, Natives, kernel};
    use crate::lazy::fill::Readers;
    use crate::lazy::source::{OnChange, Stored, stat_of};
    use crate::values::DType;

    #[test]
    fn kernel_selection_matches_both_format_and_version() {
        for (format, version) in [("DaSdAe", "1"), ("DASDAE", "2")] {
            assert_eq!(kernel(format, version).unwrap().name(), "dasdae");
        }
    }

    #[test]
    fn readers_reuse_parsed_and_explicitly_held_files() {
        let held = Arc::new(h5::layout_fixture());
        let path = &held.path;
        let readers = Natives::default();
        let file = readers.file(path).unwrap();
        assert!(Arc::ptr_eq(&file, &readers.file(path).unwrap()));

        let readers = Natives::default();
        readers.hold(held.clone());
        assert!(Arc::ptr_eq(&held, &readers.file(path).unwrap()));
    }

    #[test]
    fn parsed_reads_require_supported_formats_and_matching_stats() {
        let file = h5::layout_fixture();
        let data = file.obj("/rows").unwrap().unwrap();
        let mut stored = Stored {
            path: file.path.to_str().unwrap().into(),
            format: "H5Simple".into(),
            version: "1".into(),
            key: "/rows".into(),
            origin_id: "".into(),
            dtype: dtype_of(&data).unwrap(),
            layout: None,
            stat: Some(file.stat),
            on_change: OnChange::Refuse,
            plain: None,
        };
        for formats in [
            vec![],
            vec![("SEGY".into(), "1".into())],
            vec![("H5SIMPLE".into(), "2".into())],
        ] {
            assert!(!Natives::new(formats).claims(&stored));
        }
        let readers = Natives::new(vec![("H5SIMPLE".into(), "1".into())]);
        assert!(readers.claims(&stored));
        let mut out = [0u8; 4];
        assert!(readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        assert_eq!(out, [6, 0, 7, 0]);

        stored.stat.as_mut().unwrap().size += 1;
        out.fill(0xbb);
        assert!(!readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        assert_eq!(out, [0xbb; 4]);
        // why, asked once
        let path = Path::new(&*stored.path);
        let why = "a file changed since it was read";
        assert!(matches!(readers.failure(path), Some(Failure::Declined(w)) if w == why));
        assert!(readers.failure(path).is_none());
        // a file that is not there, whose error is kept
        stored.path = format!("{}.missing", stored.path).into();
        assert!(!readers.read(&stored, &[(1, 2), (1, 3)], &[4, 5], &mut out));
        let missing = readers.failure(Path::new(&*stored.path));
        assert!(
            matches!(missing, Some(Failure::Io(e)) if e.kind() == std::io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn a_file_held_replaces_one_held_at_its_path() {
        let first = Arc::new(h5::layout_fixture());
        let readers = Natives::default();
        readers.hold(first.clone());
        let second = Arc::new(File::open(&first.path).unwrap().unwrap());
        readers.hold(second.clone());
        assert!(Arc::ptr_eq(&second, &readers.file(&first.path).unwrap()));
    }

    #[test]
    fn plain_reads_need_the_stat_their_source_records() {
        // A file of three rows of two u32 that is not HDF5, so only reads by
        // the offsets its source records find them.
        let dir = std::env::temp_dir().join(format!("dasrust-plain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.bin");
        let rows: Vec<u8> = (0..24).collect();
        std::fs::write(&path, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        let (dtype, big_endian) = DType::parse("<u4").unwrap();
        let stored = Stored {
            path: path.to_str().unwrap().into(),
            format: "PRODML".into(),
            version: "2.1".into(),
            key: "".into(),
            origin_id: "".into(),
            dtype: CoordDType { dtype, big_endian },
            layout: Some(Layout {
                offsets: vec![10],
                chunk_rows: 3,
            }),
            stat: stat_of(&path),
            on_change: OnChange::Refuse,
            plain: None,
        };
        let natives = Natives::new(vec![("PRODML".into(), "2.1".into())]);
        let read = |natives: &Natives| {
            let mut out = vec![0u8; 8];
            natives
                .read(&stored, &[(1, 2), (0, 2)], &[3, 2], &mut out)
                .then_some(out)
        };
        assert_eq!(read(&natives).as_deref(), Some(&rows[8..16]));
        // rewritten in place: the fill holding it open, and the next one,
        // find another stat and read nothing stale
        std::fs::write(&path, vec![0u8; 34]).unwrap();
        let later = SystemTime::UNIX_EPOCH + Duration::from_secs(1);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(later).unwrap();
        assert_eq!(read(&natives), None);
        assert_eq!(read(&Natives::new(natives.formats.clone())), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri's stat states no inode, which tells the files apart"
    )]
    fn found_rows_need_the_file_they_were_found_in() {
        use crate::lazy::source::identity_of_open;
        // Rows the engine found are read only from the very file it found
        // them in: another file of the same size and time, or the same file
        // written again with its time put back, is not read by them.
        let dir = std::env::temp_dir().join(format!("dasrust-found-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.bin");
        let rows: Vec<u8> = (0..24).collect();
        std::fs::write(&path, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        let opened = || std::fs::File::open(&path).unwrap();
        let (dtype, big_endian) = DType::parse("<u4").unwrap();
        let stat = stat_of(&path).unwrap();
        let stored = Stored {
            path: path.to_str().unwrap().into(),
            format: "PRODML".into(),
            version: "2.1".into(),
            key: "".into(),
            origin_id: "".into(),
            dtype: CoordDType { dtype, big_endian },
            layout: None,
            stat: None,
            on_change: OnChange::Refuse,
            plain: Some(crate::lazy::source::Plain {
                layout: Layout {
                    offsets: vec![10],
                    chunk_rows: 3,
                },
                stat,
                identity: identity_of_open(&opened()).unwrap(),
            }),
        };
        let formats = vec![("PRODML".to_string(), "2.1".to_string())];
        let read = || {
            let mut out = vec![0u8; 8];
            Natives::new(formats.clone())
                .read(&stored, &[(1, 2), (0, 2)], &[3, 2], &mut out)
                .then_some(out)
        };
        assert_eq!(read().as_deref(), Some(&rows[8..16]));
        let as_found = |file: &std::fs::File| {
            let at = SystemTime::UNIX_EPOCH + Duration::from_nanos(stat.mtime_ns as u64);
            file.set_modified(at).unwrap();
            assert_eq!(stat_of(&path), Some(stat));
        };
        // the same file written in place, its time put back
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        std::io::Write::write_all(&mut &file, &[0x11; 34]).unwrap();
        as_found(&file);
        assert_eq!(read(), None);
        // another file put in its place, at the same size and time
        let other = dir.join("other.bin");
        std::fs::write(&other, [vec![0xee; 10], rows.clone()].concat()).unwrap();
        std::fs::rename(&other, &path).unwrap();
        as_found(&opened());
        assert_eq!(read(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
