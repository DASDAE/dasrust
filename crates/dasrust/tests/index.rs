//! Directory spools with no Python: a directory of a miniSEED file of the
//! test data and SAC files this test writes, opened, selected, changed and
//! opened again, as a caller who only links the crate opens one. Its index
//! is the file dascore's Python keeps in the directory.

#![cfg(feature = "index")]

use std::fs;
use std::path::{Path, PathBuf};

use dasrust::{
    Attrs, Coordinate, Data, Decode, End, Error, Kind, Labels, Merge, Mseed, Open, Patch, Query,
    Range, Ratio, Spool, Tolerance, Value, coordinates, exact_time, labels, manager, read,
};
use libmseed::{Encoding, FormatVersion, NsTime, PackOptions, Record, Samples};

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
/// fields undefined but its codes: its id is `NT.{station}.10.HSF`.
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

/// The id of a patch's first trace.
fn id(patch: &Patch) -> String {
    match patch.coordinate("seed_id").unwrap().labels().unwrap() {
        Some(Labels::Text(ids)) => ids[0].clone(),
        other => panic!("no ids: {other:?}"),
    }
}

fn ids(spool: &Spool) -> Vec<String> {
    spool.iter().map(|p| id(&p.unwrap())).collect()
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
        ids(&spool),
        ["NT.AAA.10.HSF", "NT.BBB.10.HSF", "XX.STA1.00.HHZ"]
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

/// A digitizer's log is in no patch: its file is listed by the open that
/// reads it, as a file of nothing else is by every open.
#[test]
fn what_a_file_is_read_without_is_listed() {
    let dir = directory("left_out");
    let mut log = Record::new("FDSN:XX_01_00_L_O_G", NsTime::from_nanos(MSEED_START));
    log.samples = Some(Samples::Text(b"clock locked".to_vec()));
    log.encoding = Some(Encoding::TEXT);
    let options = PackOptions {
        format: Some(FormatVersion::V2),
        flush: true,
        ..Default::default()
    };
    let raw = log.pack(&options).unwrap().concat();
    fs::write(dir.join("log.mseed"), &raw).unwrap();
    let waves = fs::read(MSEED).unwrap();
    fs::write(dir.join("small.mseed"), [raw, waves].concat()).unwrap();
    let listed = |spool: &Spool| -> Vec<(PathBuf, bool)> {
        let of_logs = (spool.skipped().unwrap().into_iter())
            .filter(|s| s.why.ends_with("times, are left out: XX.01.00.LOG"));
        of_logs.map(|s| (s.path, s.partly)).collect()
    };
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(ids(&spool)[2..], ["XX.STA1.00.HHZ"]);
    let logs = (dir.join("log.mseed"), false);
    let both = [logs.clone(), (dir.join("small.mseed"), true)];
    assert_eq!(listed(&spool), both);
    assert_eq!(listed(&Spool::open(&dir).unwrap()), [logs]);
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
    let station = |s: &str| [("seed_id", Query::Glob(format!("NT.{s}.*")))];
    let count = |s: &str| spool.select(&station(s)).unwrap().len().unwrap();
    assert_eq!((count("AAA"), count("AAB"), count("CCC")), (1, 0, 0));
    // a member is its file read now
    assert_eq!(id(&spool.get(0).unwrap()), "NT.AAB.10.HSF");
    assert!(matches!(spool.get(1), Err(Error::Io(_))));
}

/// Every file and folder under `dir` made read-only, or writable again.
#[cfg(unix)]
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
        ids(&spool),
        ["NT.AAB.10.HSF", "NT.CCC.10.HSF", "XX.STA1.00.HHZ"]
    );
    let again = spool.update().unwrap();
    assert_eq!((again.scanned(), ids(&again)), (0, ids(&spool)));
}

#[test]
fn only_a_root_spool_updates() {
    let dir = directory("root");
    let spool = Spool::open(&dir).unwrap();
    let sacs = spool
        .select(&[("seed_id", Query::Glob("NT.*".into()))])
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
        .select(&[("seed_id", Query::Glob("NT.*".into()))])
        .unwrap();
    assert_eq!(ids(&sacs), ["NT.AAA.10.HSF", "NT.BBB.10.HSF"]);
    let raw = spool
        .select(&[("kind", Query::Equal("raw".into()))])
        .unwrap();
    assert_eq!(ids(&raw), ["NT.BBB.10.HSF"]);
    // the last two seconds of the miniSEED file's three
    let range = Range::new(End::Time(MSEED_START + SECOND), End::Open);
    let late = spool.select(&[("time", Query::from(range))]).unwrap();
    assert_eq!(late.len().unwrap(), 1);
    assert_eq!(late.get(0).unwrap().shape(), [2, 200]);
}

/// `MSEED`'s two records, their channels `first` and `second`: one patch
/// of both stations where they are one channel, else one of each.
fn channels(path: &Path, first: &[u8; 3], second: &[u8; 3]) {
    let mut raw = fs::read(MSEED).unwrap();
    raw[15..18].copy_from_slice(first);
    raw[512 + 15..512 + 18].copy_from_slice(second);
    fs::write(path, raw).unwrap();
}

/// A member whose file, rewritten in its format, holds no patch of its key
/// is missing, and iteration skips it.
#[test]
fn a_member_its_file_no_longer_holds_is_missing() {
    let dir = directory("missing");
    let file = dir.join("small.mseed");
    channels(&file, b"HHZ", b"BHN");
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(spool.len().unwrap(), 4);
    channels(&file, b"HHZ", b"EHE");
    let missing: Vec<String> = (0..4)
        .filter_map(|k| match spool.get(k) {
            Ok(_) => None,
            Err(Error::Core(e)) if e.kind() == Kind::MissingPatch => Some(e.message()),
            Err(e) => panic!("{e}"),
        })
        .collect();
    let [why] = missing.as_slice() else {
        panic!("one member is gone: {missing:?}");
    };
    assert!(why.contains("XX.00.BHN"), "{why}");
    assert!(
        why.ends_with("update the spool to index it again."),
        "{why}"
    );
    assert_eq!(ids(&spool).len(), 3);
    assert_eq!(spool.load_all().unwrap().len(), 3);
    // the one patch a file is left with is found by its key, which is not
    // that of another station's
    channels(&file, b"BHN", b"BHN");
    let whole = read(&file).unwrap().remove(0);
    let raw = fs::read(&file).unwrap();
    fs::write(&file, &raw[512..]).unwrap();
    assert_eq!(ids(&spool)[2..], ["XX.STA2.00.BHN"]);
    fs::write(&file, &raw[..512]).unwrap();
    assert_eq!(ids(&spool).len(), 2);
    // a patch read before that, its samples not, says what has come of it
    let why = whole.view::<i32>().unwrap_err().to_string();
    assert!(why.contains("a file changed since it was read"), "{why}");
}

/// A member whose file is of another format now, or holds several patches
/// where it held the one, is not missing: which patch is its own cannot be
/// told, and iteration gives the error, not skipping it.
#[test]
fn a_member_whose_file_holds_what_its_row_cannot_name_is_declined() {
    let dir = directory("declined");
    let file = dir.join("small.mseed");
    let spool = Spool::open(&dir).unwrap();
    let declined = |why: &str| {
        let found = [
            spool.get(2).err(),
            spool.iter().find_map(|p| p.err()),
            spool.load_all().err(),
        ];
        for error in found {
            let Some(Error::Declined {
                path, why: told, ..
            }) = error
            else {
                panic!("a member read from another's file: {error:?}");
            };
            assert_eq!((&path, told.as_str()), (&file, why));
        }
    };
    sac(&file, b"MSD     ", 0);
    declined(
        "it is SAC 6 now, where its index recorded MSEED 2; update the spool to index it again",
    );
    channels(&file, b"HHZ", b"BHN");
    declined(
        "it holds 2 patches now, where its index recorded one; update the spool to index it again",
    );
}

#[test]
fn a_kept_spool_reads_its_members_after_another_update_replaced_their_rows() {
    let dir = directory("kept");
    let spool = Spool::open(&dir).unwrap();
    let before = ids(&spool);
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
    assert_eq!(ids(&spool), before);
    let kind = spool.get(1).unwrap().attrs().get("kind").cloned();
    assert_eq!(kind, Some(Value::Str("raw".into())));
    // its selections' too
    let sacs = spool
        .select(&[("seed_id", Query::Glob("NT.*".into()))])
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
        out.sort_by_cached_key(|p| (id(p), stated(p)));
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

/// The order a walk meets a directory's files in: each a station and its
/// file's place in time.
type Met = [(&'static str, usize); 8];

/// A directory of two stations' SAC files of five samples, each station's
/// two in a run, then two after a gap, the last overlapping the one before.
/// A walk, which takes a directory as it is listed, meets them in the order
/// `met` gives: file systems list names in orders of their own, so each is
/// written into the file listed at its place.
fn stretches(name: &str, met: &Met) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dasrust-index-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for k in 0..met.len() {
        fs::write(dir.join(format!("{k}.sac")), "").unwrap();
    }
    let listed: Vec<PathBuf> = (fs::read_dir(&dir).unwrap())
        .map(|e| e.unwrap().path())
        .collect();
    for (path, (station, k)) in listed.iter().zip(met) {
        let code = format!("{station:<8}");
        let msec = [0, 100, 300, 380][*k];
        sac_at(path, code.as_bytes().try_into().unwrap(), 15, msec);
    }
    dir
}

/// A walk that meets `AAA`'s first run first by its second file, after
/// which `BBB`'s first file comes before `AAA`'s, and their second runs the
/// other way around.
const CROSSED: Met = [
    ("AAA", 1),
    ("BBB", 0),
    ("AAA", 0),
    ("BBB", 1),
    ("BBB", 3),
    ("AAA", 2),
    ("BBB", 2),
    ("AAA", 3),
];

/// The station of each of a spool's members.
fn stations(spool: &Spool) -> Vec<String> {
    let code = |id: String| id.split('.').nth(1).unwrap().to_string();
    ids(spool).into_iter().map(code).collect()
}

/// Outputs that start together come in the order the walk met them: each
/// where the first met of its files is, whichever of them that is, not the
/// first of them in time. dascore's come so (`TestMergeAgainstDascore` in
/// `tests/rust_api/test_index.py`).
#[test]
fn outputs_that_start_together_come_in_the_order_the_walk_met_them() {
    let (a, b) = ("AAA", "BBB");
    let in_turn = |first, then| std::array::from_fn(|k| ([first, then][k / 4], 3 - k % 4));
    let walks: [(Met, [&str; 4]); 4] = [
        (in_turn(a, b), [a, b, a, b]),
        (in_turn(b, a), [b, a, b, a]),
        (CROSSED, [a, b, b, a]),
        (
            CROSSED.map(|(s, k)| (if s == a { b } else { a }, k)),
            [b, a, a, b],
        ),
    ];
    for (k, (met, outputs)) in walks.iter().enumerate() {
        let dir = stretches(&format!("met-{k}"), met);
        let merged = Spool::open(&dir).unwrap().merge("time").unwrap();
        assert_eq!(stations(&merged), outputs, "{met:?}");
    }
}

/// A merge plans over the index's rows as over a memory spool's of the
/// same members: what it opens to plan (none here, each row stepped and
/// of one run) and the outputs it makes are the same.
#[test]
fn a_directory_merges_as_a_spool_of_its_members_does() {
    let dir = stretches("merge", &CROSSED);
    let spool = Spool::open(&dir).unwrap();
    let memory = Spool::new(spool.load_all().unwrap()).unwrap();
    let merged = spool.merge("time").unwrap();
    // each station's run one output, and its overlapping pair another, by
    // their start
    assert_eq!(stations(&merged), ["AAA", "BBB", "BBB", "AAA"]);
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
    // and stations merge apart by a label as by their ids
    let by = Merge::default().group(["station"]);
    let apart = spool.merge_with("time", &by).unwrap();
    same_members(&apart, &merged);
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
    assert_eq!(dasrust::INDEX_VERSION, 7);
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

/// An update reads under the decode the open adopted, so an index made
/// again under another since is refused, whether the open gave a decode or
/// took the one recorded, and left as it is. Windows removes no index a
/// spool holds open.
#[cfg(unix)]
#[test]
fn an_update_keeps_the_decode_the_open_adopted() {
    let dir = directory("adopted");
    let shifted = Open::default().decode(Decode::default().max_shift(0.3));
    let plain = Open::default().decode(Decode::default());
    for (how, again) in [(&Open::default(), &shifted), (&shifted, &plain)] {
        let _ = fs::remove_file(dir.join(INDEX));
        let spool = Spool::open_with(&dir, how).unwrap();
        let kept = spool.update().unwrap();
        fs::remove_file(dir.join(INDEX)).unwrap();
        Spool::open_with(&dir, again).unwrap();
        for spool in [&spool, &kept] {
            let Err(Error::Decode { index, .. }) = spool.update() else {
                panic!("an update under a decode the open did not adopt");
            };
            assert_eq!(index, dir.join(INDEX));
        }
        assert_eq!(Spool::open_with(&dir, again).unwrap().scanned(), 0);
    }
}

#[test]
fn an_index_is_kept_where_the_open_says() {
    let dir = directory("elsewhere");
    let maps = dir.with_file_name("dasrust-index-elsewhere-maps");
    let _ = fs::remove_dir_all(&maps);
    fs::create_dir(&maps).unwrap();
    let path = maps.join("kept.sqlite3");
    let plain = Open::default().map_dir(&maps);
    let how = plain.clone().index_path(&path);
    let spool = Spool::open_with(&dir, &how).unwrap();
    assert_eq!((spool.len().unwrap(), spool.scanned()), (3, 4));
    assert!(path.exists() && !dir.join(INDEX).exists());
    sac(&dir.join("new.sac"), b"CCC     ", 40);
    let spool = spool.update().unwrap();
    assert_eq!((spool.len().unwrap(), spool.scanned()), (4, 1));
    // found again, told of it or by the map that notes it
    for how in [&how, &plain] {
        let again = Spool::open_with(&dir, how).unwrap();
        assert_eq!((again.len().unwrap(), again.scanned()), (4, 0));
    }
    assert!(!dir.join(INDEX).exists());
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

/// Patches of several stations, whose index rows state the first and the
/// last label only, merge by the labels their files hold.
#[test]
fn files_of_several_stations_merge_by_their_labels() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("dasrust-index-labels");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let second = |k: i64| MSEED_START + k * SECOND;
    for (k, names) in [(0, "ABD"), (1, "ABD"), (2, "ACD")] {
        let time = exact_time(second(k), Ratio::from(i128::from(SECOND / 100)), 100).unwrap();
        let names: Vec<&str> = names.split("").filter(|name| !name.is_empty()).collect();
        let on = Some("seed_id");
        let ids: Vec<_> = (names.iter())
            .map(|name| format!("XX.{name}.00.HHZ"))
            .collect();
        let ids: Vec<_> = ids.iter().map(String::as_str).collect();
        let coords = vec![
            ("seed_id", None, labels(&ids).unwrap()),
            ("time", None, time),
            ("network", on, labels(&["XX"; 3]).unwrap()),
            ("station", on, labels(&names).unwrap()),
            ("location", on, labels(&["00"; 3]).unwrap()),
            ("channel", on, labels(&["HHZ"; 3]).unwrap()),
        ];
        let coords = manager(&["seed_id", "time"], coords).unwrap();
        let data = Data::from_vec(vec![k as i32; 300], vec![3, 100]).unwrap();
        let patch = Patch::new(data, coords, Attrs::new()).unwrap();
        let path = dir.join(format!("{k}.mseed"));
        patch.write_mseed(&path, &Mseed::default()).unwrap();
    }
    let by = Merge::default().group(["network", "station"]);
    let merged = Spool::open(&dir).unwrap().merge_with("time", &by).unwrap();
    let found: Vec<_> = (merged.load_all().unwrap().iter())
        .map(|p| {
            let Some(Labels::Text(names)) = p.coordinate("station").unwrap().labels().unwrap()
            else {
                panic!("text")
            };
            let ends = p.view::<i32>().unwrap();
            let ends = (*ends.first().unwrap(), *ends.last().unwrap());
            (names.concat(), p.shape().to_vec(), ends)
        })
        .collect();
    assert_eq!(
        found,
        [
            ("ABD".to_string(), vec![3, 200], (0, 1)),
            ("ACD".to_string(), vec![3, 100], (2, 2)),
        ]
    );
}
