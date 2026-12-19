//! Directory spools with no Python: a directory of a miniSEED file of the
//! test data and SAC files this test writes, opened, selected, changed and
//! opened again, as a caller who only links the crate opens one. Its index
//! is the file dascore's Python keeps in the directory.

#![cfg(feature = "index")]

use std::fs;
use std::path::{Path, PathBuf};

use dasrust::{
    Coordinate, Decode, End, Error, Kind, Merge, Open, Patch, Query, Range, Spool, Tolerance,
    Value, coordinates, read,
};

/// `tests/data/mseed_small.py` writes it: two stations of 300 samples at
/// 100 Hz from 2024-01-02T03:04:05.5.
const MSEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/mseed_small.mseed"
);
const MSEED_START: i64 = 1_704_164_645_500_000_000;
const SECOND: i64 = 1_000_000_000;
/// The index file dasrust's Python keeps in a directory it can write.
const INDEX: &str = ".dasrust_index.sqlite3";

/// A big-endian SAC version 6 file of five float32 samples at 50 Hz of a
/// station, starting `second` seconds into 2023-07-19T13:14, its other
/// fields undefined but its codes: its tag is `NT.{station}.10.HSF`.
fn sac(path: &Path, station: &[u8; 8], second: i32) {
    sac_at(path, station, second, 0);
}

/// `sac`'s file, starting `msec` milliseconds later.
fn sac_at(path: &Path, station: &[u8; 8], second: i32, msec: i32) {
    let mut floats = [-12345.0f32; 70];
    floats[0] = 0.02;
    floats[5] = 0.0;
    let mut ints = [-12345i32; 40];
    for (index, value) in [
        (0, 2023),
        (1, 200),
        (2, 13),
        (3, 14),
        (4, second),
        (5, msec),
    ] {
        ints[index] = value;
    }
    for (index, value) in [(6, 6), (9, 5), (15, 1), (35, 1)] {
        ints[index] = value;
    }
    let mut texts = [*b"-12345  "; 24];
    for (index, value) in [
        (0, station),
        (3, b"10      "),
        (20, b"HSF     "),
        (21, b"NT      "),
    ] {
        texts[index] = *value;
    }
    let mut raw: Vec<u8> = floats.iter().flat_map(|v| v.to_be_bytes()).collect();
    raw.extend(ints.iter().flat_map(|v| v.to_be_bytes()));
    raw.extend(texts.as_flattened());
    raw.extend(
        [1.5f32, -2.0, 3.25, 0.0, 8.0]
            .iter()
            .flat_map(|v| v.to_be_bytes()),
    );
    fs::write(path, raw).unwrap();
}

/// A directory of a test's own: the miniSEED file, two SAC files of
/// stations `AAA` and `BBB`, one under a hive folder, and notes no kernel
/// reads.
fn directory(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dasrust-index-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("kind=raw")).unwrap();
    fs::copy(MSEED, dir.join("small.mseed")).unwrap();
    sac(&dir.join("aaa.sac"), b"AAA     ", 15);
    sac(&dir.join("kind=raw/bbb.sac"), b"BBB     ", 20);
    fs::write(dir.join("notes.txt"), "not data").unwrap();
    dir
}

fn tag(patch: &Patch) -> String {
    match patch.attrs().get("tag") {
        Some(Value::Str(s)) => s.to_string(),
        other => panic!("no tag: {other:?}"),
    }
}

fn tags(spool: &Spool) -> Vec<String> {
    spool.iter().map(|p| tag(&p.unwrap())).collect()
}

/// The samples of two patches are the same.
fn same_samples(a: &Patch, b: &Patch) {
    match a.dtype().name().as_str() {
        "float32" => assert_eq!(a.view::<f32>().unwrap(), b.view::<f32>().unwrap()),
        "int32" => assert_eq!(a.view::<i32>().unwrap(), b.view::<i32>().unwrap()),
        other => panic!("no samples compared of {other}"),
    }
}

#[test]
fn a_directory_opens_as_the_patches_its_files_hold() {
    let dir = directory("open");
    let spool = Spool::open(&dir).unwrap();
    assert!(dir.join(INDEX).exists());
    // by time: the SAC files of 2023, then the miniSEED file of 2024
    assert_eq!(
        tags(&spool),
        ["NT.AAA.10.HSF", "NT.BBB.10.HSF", "XX.00.HHZ"]
    );
    let files = ["aaa.sac", "kind=raw/bbb.sac", "small.mseed"];
    for (member, file) in spool.load_all().unwrap().iter().zip(files) {
        let mut read = read(dir.join(file)).unwrap().remove(0);
        if file.starts_with("kind=raw") {
            read = read.update_attrs([("kind", "raw")]).unwrap();
        }
        assert_eq!(member.attrs(), read.attrs());
        assert_eq!(
            format!("{:?}", member.coords()),
            format!("{:?}", read.coords())
        );
        same_samples(member, &read.load().unwrap());
    }
    let skipped = spool.skipped().unwrap();
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].path, dir.join("notes.txt"));
    assert!(skipped[0].why.contains("undecided"), "{}", skipped[0].why);
}

#[test]
fn an_unchanged_directory_is_not_read_again() {
    let dir = directory("unchanged");
    assert_eq!(Spool::open(&dir).unwrap().scanned(), 4);
    let again = Spool::open(&dir).unwrap();
    assert_eq!((again.scanned(), again.len().unwrap()), (0, 3));
    let skipped = again.skipped().unwrap();
    assert_eq!(skipped.len(), 1);
    // asked once a spool: the notes' reason is the open's
    fs::remove_file(dir.join("notes.txt")).unwrap();
    assert_eq!(again.skipped().unwrap(), skipped);
}

/// The directory "changed" names, a file added, one rewritten and one
/// removed since its index was built.
fn changed(name: &str) -> PathBuf {
    let dir = directory(name);
    Spool::open(&dir).unwrap();
    sac(&dir.join("ccc.sac"), b"CCC     ", 25);
    sac(&dir.join("aaa.sac"), b"AAB     ", 15);
    fs::remove_file(dir.join("kind=raw/bbb.sac")).unwrap();
    dir
}

#[test]
fn an_index_is_opened_as_it_stands() {
    let dir = changed("stands");
    let index = dir.join(INDEX);
    let written = fs::metadata(&index).unwrap().modified().unwrap();
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(spool.scanned(), 0);
    assert_eq!(fs::metadata(&index).unwrap().modified().unwrap(), written);
    // its rows as indexed: the file added not one, the one removed one
    assert_eq!(spool.len().unwrap(), 3);
    let station = |s: &str| [("tag", Query::Glob(format!("NT.{s}.*")))];
    let count = |s: &str| spool.select(&station(s)).unwrap().len().unwrap();
    assert_eq!((count("AAA"), count("AAB"), count("CCC")), (1, 0, 0));
    // a member is its file read now
    let tag = spool.get(0).unwrap().attrs().get("tag").cloned();
    assert_eq!(tag, Some(Value::from("NT.AAB.10.HSF")));
    assert!(matches!(spool.get(1), Err(Error::Io(_))));
}

/// Every file and folder under `dir` made read-only, or writable again.
fn set_read_only(dir: &Path, read_only: bool) {
    use std::os::unix::fs::PermissionsExt;
    let mut paths = vec![dir.to_path_buf()];
    let mut k = 0;
    while k < paths.len() {
        if paths[k].is_dir() {
            paths.extend(fs::read_dir(&paths[k]).unwrap().map(|e| e.unwrap().path()));
        }
        k += 1;
    }
    for path in paths {
        let mode = match (path.is_dir(), read_only) {
            (true, true) => 0o555,
            (true, false) => 0o755,
            (false, true) => 0o444,
            (false, false) => 0o644,
        };
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn a_read_only_archive_opens_as_its_index_stands() {
    let dir = changed("read-only");
    set_read_only(&dir, true);
    // a filesystem that lets it be written proves nothing here
    if fs::File::create(dir.join("probe")).is_ok() {
        set_read_only(&dir, false);
        return;
    }
    let opened = Spool::open(&dir);
    let updated = opened.as_ref().ok().map(Spool::update);
    set_read_only(&dir, false);
    let opened = opened.unwrap();
    assert_eq!((opened.scanned(), opened.len().unwrap()), (0, 3));
    let Some(Err(Error::Core(e))) = updated else {
        panic!("an index that cannot be written was updated");
    };
    assert_eq!(e.kind(), Kind::InvalidIndex);
    let refused = "attempt to write a readonly database";
    let index = dir.join(INDEX);
    assert_eq!(
        e.message(),
        format!("Cannot write the index {}: {refused}", index.display())
    );
}

#[test]
fn files_added_rewritten_and_removed_are_updated() {
    let dir = changed("changed");
    let spool = Spool::open(&dir).unwrap().update().unwrap();
    assert_eq!(spool.scanned(), 2);
    assert_eq!(
        tags(&spool),
        ["NT.AAB.10.HSF", "NT.CCC.10.HSF", "XX.00.HHZ"]
    );
    let again = spool.update().unwrap();
    assert_eq!((again.scanned(), tags(&again)), (0, tags(&spool)));
}

#[test]
fn only_a_root_spool_updates() {
    let dir = directory("root");
    let spool = Spool::open(&dir).unwrap();
    let sacs = spool
        .select(&[("tag", Query::Glob("NT.*".into()))])
        .unwrap();
    for derived in [sacs, spool.merge("time").unwrap()] {
        let Err(Error::Core(e)) = derived.update() else {
            panic!("a spool made from another updated");
        };
        assert_eq!(e.kind(), Kind::InvalidSpool);
        assert!(
            e.message()
                .starts_with("update() is only allowed on a root spool")
        );
    }
    // patches in memory are current as they are
    let memory = Spool::new(spool.load_all().unwrap()).unwrap();
    same_members(&memory.update().unwrap(), &memory);
}

#[test]
fn a_select_keeps_and_trims_members() {
    let dir = directory("select");
    let spool = Spool::open(&dir).unwrap();
    let sacs = spool
        .select(&[("tag", Query::Glob("NT.*".into()))])
        .unwrap();
    assert_eq!(tags(&sacs), ["NT.AAA.10.HSF", "NT.BBB.10.HSF"]);
    let raw = spool
        .select(&[("kind", Query::Equal("raw".into()))])
        .unwrap();
    assert_eq!(tags(&raw), ["NT.BBB.10.HSF"]);
    // the last two seconds of the miniSEED file's three
    let range = Range::new(End::Time(MSEED_START + SECOND), End::Open);
    let late = spool.select(&[("time", Query::from(range))]).unwrap();
    assert_eq!(late.len().unwrap(), 1);
    assert_eq!(late.get(0).unwrap().shape(), [2, 200]);
}

#[test]
fn a_member_whose_file_changed_since_the_open_is_missing() {
    let dir = directory("missing");
    let spool = Spool::open(&dir).unwrap();
    sac(&dir.join("small.mseed"), b"MSD     ", 0);
    let Err(Error::Core(e)) = spool.get(2) else {
        panic!("a file rewritten as another format holds no such patch");
    };
    assert_eq!(e.kind(), Kind::MissingPatch);
    assert!(
        e.message().contains("update the spool to index it again"),
        "{}",
        e.message()
    );
}

#[test]
fn a_kept_spool_reads_its_members_after_another_update_replaced_their_rows() {
    let dir = directory("kept");
    let spool = Spool::open(&dir).unwrap();
    let before = tags(&spool);
    // the files touched, unchanged: an update replaces their rows, as a
    // dascore update of a file the Rust API left does
    for file in ["aaa.sac", "kind=raw/bbb.sac", "small.mseed"] {
        let later = fs::metadata(dir.join(file)).unwrap().modified().unwrap()
            + std::time::Duration::from_secs(5);
        let handle = fs::File::options()
            .write(true)
            .open(dir.join(file))
            .unwrap();
        handle.set_modified(later).unwrap();
    }
    assert_eq!(Spool::open(&dir).unwrap().update().unwrap().scanned(), 3);
    assert_eq!(tags(&spool), before);
    let kind = spool.get(1).unwrap().attrs().get("kind").cloned();
    assert_eq!(kind, Some(Value::Str("raw".into())));
    // its selections' too
    let sacs = spool
        .select(&[("tag", Query::Glob("NT.*".into()))])
        .unwrap();
    assert_eq!(sacs.load_all().unwrap().len(), 2);
}

/// The members of two spools are the same patches, data, coordinates and
/// attrs, in either order: outputs that tie on time come in the order of
/// the rows they merge, which differ.
fn same_members(a: &Spool, b: &Spool) {
    let stated = |p: &Patch| {
        let one = |c: Coordinate| {
            let held = (c.dims(), c.units(), c.step(), c.labels());
            format!("{} {held:?}", c.name())
        };
        coordinates(p.coords()).map(one).collect::<Vec<_>>()
    };
    let sorted = |s: &Spool| {
        let mut out = s.load_all().unwrap();
        out.sort_by_cached_key(|p| (format!("{:?}", p.attrs().get("tag")), stated(p)));
        out
    };
    let (a, b) = (sorted(a), sorted(b));
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(&b) {
        assert_eq!(a.attrs(), b.attrs());
        assert_eq!(stated(a), stated(b));
        same_samples(a, b);
    }
}

/// A directory of two stations' SAC files of five samples, each station's
/// two in a run, then two after a gap, the last overlapping the one before.
fn stretches(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dasrust-index-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for station in [b"AAA     ", b"BBB     "] {
        for (k, msec) in [0, 100, 300, 380].into_iter().enumerate() {
            let code = String::from_utf8_lossy(&station[..3]).to_string();
            sac_at(&dir.join(format!("{code}.{k}.sac")), station, 15, msec);
        }
    }
    dir
}

/// A merge plans over the index's rows as over a memory spool's of the
/// same members: what it opens to plan (none here, each row stepped and
/// of one run) and the outputs it makes are the same.
#[test]
fn a_directory_merges_as_a_spool_of_its_members_does() {
    let dir = stretches("merge");
    let spool = Spool::open(&dir).unwrap();
    let memory = Spool::new(spool.load_all().unwrap()).unwrap();
    let merged = spool.merge("time").unwrap();
    // each station's run one output, and its overlapping pair another, by
    // their start; two that start together come in the order the walk met
    // their first files, readdir's, as dascore's indexer walks, which
    // differs between file systems
    let tags: Vec<_> = (merged.load_all().unwrap().iter())
        .map(|p| p.attrs().get("tag").cloned().unwrap())
        .collect();
    let listed: Vec<_> = (fs::read_dir(&dir).unwrap())
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let met = |name: String| listed.iter().position(|n| *n == name).unwrap();
    let (a, b) = (Value::from("NT.AAA.10.HSF"), Value::from("NT.BBB.10.HSF"));
    let pair = |k: usize| match met(format!("AAA.{k}.sac")) < met(format!("BBB.{k}.sac")) {
        true => [a.clone(), b.clone()],
        false => [b.clone(), a.clone()],
    };
    assert_eq!(tags, [pair(0), pair(2)].concat());
    let shapes: Vec<_> = (merged.load_all().unwrap().iter())
        .map(|p| p.shape().to_vec())
        .collect();
    assert_eq!(shapes, [[1, 10], [1, 10], [1, 9], [1, 9]]);
    same_members(&merged, &memory.merge("time").unwrap());
    // a selection first, and a merge of the merge after one
    let late = |s: &Spool| {
        let from = Range::new(End::Time(1_689_772_455_050_000_000), End::Open);
        s.select(&[("time", Query::from(from))]).unwrap()
    };
    same_members(
        &late(&spool).merge("time").unwrap(),
        &late(&memory).merge("time").unwrap(),
    );
    let again = |s: &Spool| late(&s.merge("time").unwrap()).merge("time").unwrap();
    same_members(&again(&spool), &again(&memory));
    // a tolerance wide enough to span the gap joins each station's files
    let joined = Merge::default().tolerance(Tolerance::Steps(10.0));
    let wide = spool.merge_with("time", &joined).unwrap();
    assert_eq!(wide.len().unwrap(), 2);
    same_members(&wide, &memory.merge_with("time", &joined).unwrap());
    // so does the spool of an open that read nothing
    let reopened = Spool::open(&dir).unwrap();
    assert_eq!(reopened.scanned(), 0);
    same_members(
        &reopened.merge("time").unwrap(),
        &memory.merge("time").unwrap(),
    );
}

#[test]
fn the_index_version_is_the_one_dasrusts_python_writes() {
    assert_eq!(dasrust::INDEX_VERSION, 4);
}

#[test]
fn a_file_opens_no_spool() {
    let dir = directory("file");
    let Err(Error::Io(e)) = Spool::open(dir.join("aaa.sac")) else {
        panic!("a file is not a directory");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::NotADirectory);
    let Err(Error::Io(e)) = Spool::open(dir.join("gone")) else {
        panic!("a path that is not there is no directory");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn an_index_is_read_under_the_decode_it_records() {
    let dir = directory("decode");
    let shifted = Open::default().decode(Decode::default().max_shift(0.3));
    assert_eq!(Spool::open_with(&dir, &shifted).unwrap().scanned(), 4);
    // none given, the recorded one is read under, no file scanned again
    let adopted = Spool::open(&dir).unwrap();
    assert_eq!((adopted.scanned(), adopted.len().unwrap()), (0, 3));
    // one given that it does not record is refused, the index left be
    let Err(Error::Decode { index, why, .. }) =
        Spool::open_with(&dir, &Open::default().decode(Decode::default()))
    else {
        panic!("an index opened under a decode it does not record");
    };
    assert_eq!(index, dir.join(INDEX));
    assert_eq!(
        why,
        format!(
            "The index {} was scanned with snap=null and max_shift=0.3, but was opened \
             with snap=null and max_shift=0.2; open it with the decode it records, or with \
             none given to read it under that one.",
            dir.join(INDEX).display()
        )
    );
    assert_eq!(Spool::open_with(&dir, &shifted).unwrap().scanned(), 0);
}

#[cfg(unix)]
#[test]
fn an_unwritable_directory_is_indexed_in_the_map_given() {
    use std::os::unix::fs::PermissionsExt;
    let dir = directory("unwritable");
    let maps = dir.with_file_name("dasrust-index-unwritable-maps");
    let _ = fs::remove_dir_all(&maps);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
    let probe = dir.join(".probe");
    let writable = fs::write(&probe, b"").is_ok();
    let opened = (!writable).then(|| Spool::open_with(&dir, &Open::default().map_dir(&maps)));
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    let _ = fs::remove_file(&probe);
    let Some(opened) = opened else {
        // the filesystem lets a read-only directory be written
        return;
    };
    assert_eq!(opened.unwrap().len().unwrap(), 3);
    assert!(!dir.join(INDEX).exists());
    let held: Vec<_> = fs::read_dir(maps.join(".dasrust"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(".dasrust_index_") && n.ends_with(".sqlite3"))
        .collect();
    assert_eq!(held.len(), 1, "{held:?}");
}
