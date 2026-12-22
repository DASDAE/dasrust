//! A file's bytes read with no file: what `read` gives of a file on disk
//! that holds them, whole, damaged or cut off.
#![cfg(feature = "readers")]

use std::path::{Path, PathBuf};

use dasrust::{Error, Mseed, Patch, Sac, Samples, by_number, read, read_bytes, same_coords};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/data/");

/// A miniSEED 2, a miniSEED 3 and a SAC file, by the names they are read
/// under; `tests/rust_api/test_read.py` has those of the other formats.
fn files() -> Vec<(&'static str, Vec<u8>)> {
    let small = std::fs::read(format!("{DATA}mseed_small.mseed")).unwrap();
    let patch = &read_bytes("small", small.clone()).unwrap()[0];
    let one = [("seed_id", Samples::Range(None, Some(1)))];
    let (mut third, mut sac) = (vec![], vec![]);
    let options = Mseed::default().version(3);
    patch.write_mseed_to(&mut third, &options).unwrap();
    let trace = patch.iselect(&one).unwrap();
    trace.write_sac_to(&mut sac, &Sac::default()).unwrap();
    vec![
        ("small.mseed", small),
        ("third.mseed", third),
        ("trace.sac", sac),
    ]
}

/// A folder of a test's own, emptied first.
fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Patches loaded, or the first error of reading or loading them.
fn loaded(patches: Result<Vec<Patch>, Error>) -> Result<Vec<Patch>, String> {
    let patches = patches.and_then(|found| found.iter().map(Patch::load).collect());
    patches.map_err(|why: Error| why.to_string())
}

/// Two reads' patches, of the same samples, coordinates and attrs, but for
/// their ids where those are made of the file's path and time.
fn assert_same(a: &[Patch], b: &[Patch]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
        by_number!(&a.dtype().dtype, T => {
            let (a, b) = (a.view::<T>().unwrap(), b.view::<T>().unwrap());
            assert!(a.iter().zip(&b).all(|(x, y)| x == y || format!("{x:?}{y:?}") == "NaNNaN"));
        }, _ => panic!("no numbers"));
        assert!(same_coords(a.coords(), b.coords()).unwrap());
        let attrs = |patch: &Patch| -> Vec<_> {
            let stated = (patch.attrs().iter()).filter(|(name, _)| !name.ends_with("_id"));
            stated.map(|(n, v)| format!("{n}: {v:?}")).collect()
        };
        assert_eq!(attrs(a), attrs(b));
    }
}

#[test]
fn a_files_bytes_give_its_patches_loaded() {
    let dir = folder("read-bytes-whole");
    for (name, bytes) in files() {
        std::fs::write(dir.join(name), &bytes).unwrap();
        let stored = read(dir.join(name)).unwrap();
        let found = read_bytes(name, bytes).unwrap();
        assert!(!found.is_empty() && found.iter().all(Patch::is_loaded));
        assert_same(&found, &stored);
    }
}

#[test]
fn a_name_is_no_path() {
    // the file there is neither read nor compared with these bytes
    let path = format!("{DATA}mseed_small.mseed");
    let (_, other) = files().swap_remove(1);
    let found = read_bytes(&path, other.clone()).unwrap();
    assert_same(&found, &read_bytes("", other).unwrap());
    let id = |patch: &Patch| format!("{:?}", patch.attrs().get("origin_id").unwrap());
    assert_ne!(id(&found[0]), id(&read(&path).unwrap()[0]));
}

#[cfg(feature = "spool")]
#[test]
fn files_of_one_name_merge() {
    let (_, whole) = files().swap_remove(0);
    let whole = &read_bytes("small", whole).unwrap()[0];
    let halves = [(None, Some(150)), (Some(150), None)].map(|(from, to)| {
        let half = [("time", Samples::Range(from, to))];
        let mut bytes = vec![];
        let half = whole.iselect(&half).unwrap();
        (half.write_mseed_to(&mut bytes, &Mseed::default())).unwrap();
        read_bytes("half", bytes).unwrap().remove(0)
    });
    let merged = dasrust::Spool::new(halves).unwrap().merge("time").unwrap();
    assert_eq!(merged.len().unwrap(), 1);
    let merged = merged.get(0).unwrap();
    let samples = |patch: &Patch| patch.view::<i32>().unwrap().to_owned();
    assert_eq!(samples(&merged), samples(whole));
    assert!(same_coords(merged.coords(), whole.coords()).unwrap());
}

#[test]
fn damage_gives_what_it_gives_in_a_file() {
    let dir = folder("read-bytes-damaged");
    let mut refused = 0;
    let mut files = files();
    // one its kernel declines, once its structure is parsed
    let hdf5 = std::fs::read(format!("{DATA}fuzz/h5simple_channels.h5")).unwrap();
    files.push(("simple.h5", hdf5));
    for (name, whole) in files {
        let path = dir.join(name);
        let mut check = |bytes: Vec<u8>| {
            std::fs::write(&path, &bytes).unwrap();
            let stored = loaded(read(&path));
            std::fs::remove_file(&path).unwrap();
            match (read_bytes(path.to_str().unwrap(), bytes), stored) {
                (Ok(found), Ok(stored)) => assert_same(&found, &stored),
                (found, stored) => {
                    assert_eq!(
                        found.map(drop).map_err(|why| why.to_string()),
                        stored.map(drop)
                    );
                    refused += 1;
                }
            }
        };
        for at in 0..whole.len() {
            // every length of the headers, then some
            if at < 512 || at % 37 == 0 {
                check(whole[..at].to_vec());
                let mut bytes = whole.clone();
                bytes[at] ^= [0xff, 0x01, 0x80][at % 3];
                check(bytes);
            }
        }
    }
    assert!(refused > 2000, "{refused}");
}

#[test]
fn bytes_no_reader_reads_say_why() {
    let why = |name: &str, bytes: &[u8]| {
        let error = read_bytes(name, bytes.to_vec()).unwrap_err();
        assert!(matches!(error, Error::Unsupported { .. }), "{error:?}");
        error.to_string()
    };
    assert_eq!(
        why("a.bin", &[0; 64]),
        "No native reader reads a.bin: no reader claims it."
    );
    let after = [&[0; 512][..], b"\x89HDF\r\n\x1a\n"].concat();
    assert_eq!(
        why("a.h5", &after),
        "No native reader reads a.h5: an HDF5 file after a userblock."
    );
    // text may open an RSF file, which only dascore can tell
    let error = read_bytes("a.txt", b"some text".to_vec()).unwrap_err();
    assert!(matches!(error, Error::Undecided { .. }), "{error:?}");
}
