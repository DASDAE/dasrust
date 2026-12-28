//! Directory spools with no Python: a directory of a miniSEED file of the
//! test data and SAC files this test writes, opened, selected, changed and
//! opened again, as a caller who only links the crate opens one.

#![cfg(feature = "index")]

use std::fs;
use std::path::{Path, PathBuf};

use dasrust::{
    Attrs, Coordinate, Data, Decode, End, Error, Kind, Labels, Merge, Mseed, Open, Patch, Query,
    Range, Ratio, Samples, Spool, Tolerance, Value, coordinates, exact_time, labels, manager, read,
};
use libmseed::{Encoding, FormatVersion, NsTime, PackOptions, Record};

/// `tests/data/mseed_small.py` writes it: two stations of 300 samples at
/// 100 Hz from 2024-01-02T03:04:05.5.
const MSEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/mseed_small.mseed"
);
const MSEED_START: i64 = 1_704_164_645_500_000_000;
const SECOND: i64 = 1_000_000_000;
/// The index file the Rust API keeps in a directory it can write.
const INDEX: &str = ".dasrust_index_rust.sqlite3";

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

/// What a patch states of itself beside its samples.
fn stated(patch: &Patch) -> String {
    format!("{:?} {} {:?}", patch.dtype(), laid(patch), patch.attrs())
}

/// A patch's coordinates.
fn laid(patch: &Patch) -> String {
    let coords = coordinates(patch.coords()).map(|c| {
        let held = (c.dims(), c.units(), c.step(), c.labels());
        format!("{} {held:?}", c.name())
    });
    format!("{:?}", coords.collect::<Vec<_>>())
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
        assert_eq!(stated(member), stated(&read));
        same_samples(member, &read.load().unwrap());
    }
    let skipped = spool.skipped().unwrap();
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].path, dir.join("notes.txt"));
    assert!(
        skipped[0].why.contains("knows its format"),
        "{}",
        skipped[0].why
    );
}

/// A record of a digitizer's log: text at 0 Hz.
fn log_record() -> Vec<u8> {
    let mut log = Record::new("FDSN:XX_01_00_L_O_G", NsTime::from_nanos(MSEED_START));
    log.samples = Some(libmseed::Samples::Text(b"clock locked".to_vec()));
    log.encoding = Some(Encoding::TEXT);
    let options = PackOptions {
        format: Some(FormatVersion::V2),
        flush: true,
        ..Default::default()
    };
    log.pack(&options).unwrap().concat()
}

/// A digitizer's log is in no patch: its file is listed by the open that
/// reads it, as a file of nothing else is by every open.
#[test]
fn what_a_file_is_read_without_is_listed() {
    let dir = directory("left_out");
    let raw = log_record();
    fs::write(dir.join("log.mseed"), &raw).unwrap();
    let waves = fs::read(MSEED).unwrap();
    fs::write(dir.join("small.mseed"), [raw, waves].concat()).unwrap();
    let listed = |spool: &Spool| -> Vec<(PathBuf, bool)> {
        let of_logs = (spool.skipped().unwrap().into_iter()).filter(|s| {
            s.why
                .ends_with("0 Hz have no times and are left out: FDSN:XX_01_00_L_O_G")
        });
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
fn a_file_being_written_is_read_without_its_last_record() {
    let dir = directory("being_written");
    let path = dir.join("small.mseed");
    let raw = fs::read(MSEED).unwrap();
    // the first of its two records, and a part of the second
    fs::write(&path, &raw[..512 + 100]).unwrap();
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(read(&path).unwrap()[0].shape()[0], 1);
    let skipped = spool.skipped().unwrap();
    let told = skipped.iter().find(|s| s.path == path).unwrap();
    assert!(told.partly && told.undecoded);
    assert!(told.why.starts_with("the last 100 bytes are left out"));
    fs::write(&path, raw).unwrap();
    let whole = spool.update().unwrap();
    assert_eq!(read(&path).unwrap()[0].shape()[0], 2);
    assert!(whole.skipped().unwrap().iter().all(|s| s.path != path));
}

#[test]
fn a_channel_in_an_encoding_not_read_is_listed() {
    let dir = directory("not_read");
    let path = dir.join("small.mseed");
    // the second of its two records stated in Steim-3
    let mut raw = fs::read(MSEED).unwrap();
    let blockette = 512 + usize::from(u16::from_be_bytes([raw[512 + 46], raw[512 + 47]]));
    assert_eq!(raw[blockette..blockette + 2], 1000u16.to_be_bytes());
    raw[blockette + 4] = 19;
    let refused = |raw: &[u8]| {
        fs::write(&path, raw).unwrap();
        read(&path).unwrap_err().to_string()
    };
    let why = "samples in an encoding that is not read are left out: \
               XX.STA2.00.HHZ (encoding 19, STEIM-3 integer compression)";
    let alone = refused(&raw[512..]);
    assert!(alone.contains(why), "{alone}");
    fs::write(&path, raw).unwrap();
    assert_eq!(read(&path).unwrap().len(), 1);
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(ids(&spool)[2..], ["XX.STA1.00.HHZ"]);
    let skipped = spool.skipped().unwrap();
    let told = skipped.iter().find(|s| s.path == path).unwrap();
    assert_eq!((told.why.as_str(), told.partly), (why, true));
    // a warning may pass over a log, but not over waveforms: they are told
    // apart where a file holds patches, a log or nothing else beside them,
    // by the open that reads it and, where it gave no patch, by the next
    let (part, log) = (fs::read(&path).unwrap(), log_record());
    let files = [
        ("a_log.mseed", log.clone(), false),
        ("b_log_waves.mseed", [&log, &part[..512]].concat(), false),
        ("c_log_steim3.mseed", [&log, &part[512..]].concat(), true),
        ("d_steim3.mseed", part[512..].to_vec(), true),
        ("e_all.mseed", [&log[..], &part].concat(), true),
    ];
    fs::remove_file(&path).unwrap();
    for (name, raw, _) in &files {
        fs::write(dir.join(name), raw).unwrap();
    }
    let undecoded = |spool: Spool| -> Vec<(String, bool)> {
        let skipped = spool.skipped().unwrap().into_iter();
        let told = skipped.filter(|s| s.path.extension().is_some_and(|e| e == "mseed"));
        let name = |path: PathBuf| path.file_name().unwrap().to_str().unwrap().to_string();
        told.map(|s| (name(s.path), s.undecoded)).collect()
    };
    let listed = |of: &[usize]| -> Vec<(String, bool)> {
        of.iter()
            .map(|&k| (files[k].0.to_string(), files[k].2))
            .collect()
    };
    assert_eq!(undecoded(spool.update().unwrap()), listed(&[0, 1, 2, 3, 4]));
    assert_eq!(undecoded(Spool::open(&dir).unwrap()), listed(&[0, 2, 3]));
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
    // a member is of its file as indexed, or none
    let refused = spool.get(0).unwrap_err().to_string();
    assert!(refused.contains("`update()`"), "{refused}");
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

/// A hive folder's file, whose patches are always read from it, as the
/// folder's names stand over its attrs.
const HIVED: &str = "kind=raw/small.mseed";

/// A file rewritten at the same size as soon as it was read, within a tick
/// of the file system's clock, gives no patch of the old one's labels.
#[test]
fn a_file_rewritten_at_once_is_read_again() {
    let dir = directory("rewritten-at-once");
    let file = dir.join(HIVED);
    fs::remove_file(dir.join("small.mseed")).unwrap();
    channels(&file, b"HHZ", b"HHZ");
    let old = fs::read(&file).unwrap();
    // an hour later
    let mut new = old.clone();
    new[24] += 1;
    new[512 + 24] += 1;
    let spool = Spool::open(&dir).unwrap();
    let spool = spool
        .select(&[("seed_id", Query::Glob("XX.*".into()))])
        .unwrap();
    let starts = |patch: &Patch, at: i64| laid(patch).contains(&format!("Time([{at},"));
    for _ in 0..20 {
        fs::write(&file, &old).unwrap();
        assert!(starts(&spool.get(0).unwrap(), MSEED_START));
        let patch = read(&file).unwrap().remove(0);
        fs::write(&file, &new).unwrap();
        // the samples of a patch read before are refused
        assert!(patch.view::<i32>().is_err());
        let later = MSEED_START + 3600 * SECOND;
        assert!(starts(&read(&file).unwrap()[0], later));
        let why = spool.get(0).unwrap_err().to_string();
        assert!(why.contains("update the spool"), "{why}");
    }
}

/// A member whose file, rewritten in its format, holds no patch of its key
/// is missing, which iteration gives the error of: it is not skipped.
#[test]
fn a_member_its_file_no_longer_holds_is_missing() {
    let dir = directory("missing");
    let file = dir.join(HIVED);
    fs::remove_file(dir.join("small.mseed")).unwrap();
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
    let found = || -> Vec<String> {
        assert!(spool.load_all().is_err());
        assert!(spool.iter().any(|p| p.is_err()));
        spool.iter().filter_map(|p| Some(id(&p.ok()?))).collect()
    };
    assert_eq!(found().len(), 3);
    // the one patch a file is left with is found by its key, which is not
    // that of another station's
    channels(&file, b"BHN", b"BHN");
    let whole = read(&file).unwrap().remove(0);
    let raw = fs::read(&file).unwrap();
    fs::write(&file, &raw[512..]).unwrap();
    assert_eq!(found()[2..], ["XX.STA2.00.BHN"]);
    fs::write(&file, &raw).unwrap();
    assert_eq!(found().len(), 2);
    fs::write(&file, &raw[..512]).unwrap();
    assert_eq!(found().len(), 2);
    // a patch read before that, its samples not, says what has come of it
    let why = whole.view::<i32>().unwrap_err().to_string();
    assert!(why.contains("changed after the patch was read"), "{why}");
}

/// A member whose file is of another format now is declined, and iteration
/// gives the error, not skipping it.
#[test]
fn a_member_whose_file_is_of_another_format_is_declined() {
    let dir = directory("declined");
    let file = dir.join(HIVED);
    fs::rename(dir.join("small.mseed"), &file).unwrap();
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
}

/// `MSEED`'s first record, `hours` later.
fn later(hours: u8) -> Vec<u8> {
    let mut record = fs::read(MSEED).unwrap()[..512].to_vec();
    record[24] += hours;
    record
}

/// Records added at the end of a file change nothing of what a spool or a
/// patch made before lists of it, however they are read.
#[test]
fn a_file_that_grows_keeps_its_patches() {
    // in a folder whose rows make their patches, and one whose files do
    for name in ["small.mseed", HIVED] {
        let dir = directory("grows");
        fs::remove_file(dir.join("small.mseed")).unwrap();
        let file = dir.join(name);
        let mut raw = later(0);
        fs::write(&file, &raw).unwrap();
        let station = [("seed_id", Query::Glob("XX.*".into()))];
        let root = Spool::open(&dir).unwrap();
        let spool = root.select(&station).unwrap();
        let held = spool.get(0).unwrap();
        let merged = || spool.merge("time").unwrap().get(0).unwrap();
        let window = || {
            let cut = spool.merge_with("time", &Merge::default().length(1.0));
            cut.unwrap().get(0).unwrap()
        };
        let (joined, first) = (merged(), window());
        let samples = |patch: &Patch| patch.load().unwrap().view::<i32>().unwrap().to_owned();
        let wanted = read(&file).unwrap()[0].view::<i32>().unwrap().to_owned();
        // the piece itself, whose first record ends after three seconds, then
        // two after gaps
        let mut next = later(0);
        next[26] += 3;
        for more in [next, later(1), later(2)] {
            raw.extend(more);
            fs::write(&file, &raw).unwrap();
            let opened = Spool::open(&dir).unwrap().select(&station).unwrap();
            for patch in [
                &held,
                &joined,
                &spool.get(0).unwrap(),
                &opened.get(0).unwrap(),
                &merged(),
            ] {
                assert_eq!(samples(patch), wanted, "{name}");
            }
            for patch in [&first, &window()] {
                assert_eq!(
                    samples(patch),
                    wanted.slice(ndarray::s![.., ..100]).into_dyn()
                );
            }
            assert_eq!(spool.iter().filter(|p| p.is_ok()).count(), 1);
        }
        let updated = root.update().unwrap().select(&station).unwrap();
        assert_eq!(updated.len().unwrap(), 3);
        assert_eq!(updated.get(0).unwrap().shape(), [1, 600]);
        // written anew, a file is another, though it is larger
        let unread = spool.get(0).unwrap();
        fs::write(&file, [later(5), later(6), later(7), later(8)].concat()).unwrap();
        let why = unread.load().unwrap_err().to_string();
        assert!(why.contains("`update()`"), "{why}");
        let why = spool.iter().find_map(|p| p.and_then(|p| p.load()).err());
        assert!(why.unwrap().to_string().contains("update"));
    }
}

/// The files of a directory touched, unchanged, five seconds later.
fn touch(dir: &Path, files: &[&str]) {
    for file in files {
        let later = fs::metadata(dir.join(file)).unwrap().modified().unwrap()
            + std::time::Duration::from_secs(5);
        let handle = fs::File::options()
            .write(true)
            .open(dir.join(file))
            .unwrap();
        handle.set_modified(later).unwrap();
    }
}

/// A spool opened before another update replaced its rows still finds its
/// members: one whose patch its row stands for is refused where its file
/// changed since, and any other read as its file is now.
#[test]
fn a_kept_spool_finds_its_members_after_another_update_replaced_their_rows() {
    let dir = directory("kept");
    let spool = Spool::open(&dir).unwrap();
    let before = ids(&spool);
    let made = spool.get(0).unwrap();
    touch(&dir, &["kind=raw/bbb.sac", "small.mseed"]);
    assert_eq!(Spool::open(&dir).unwrap().update().unwrap().scanned(), 2);
    // (one that reads the labels of a file changed since is refused as its
    // samples are, though the index holds the file's new rows)
    let pattern = [("seed_id", Query::Glob("NT.*".into()))];
    let refused = spool.select(&pattern).err().unwrap().to_string();
    assert!(refused.contains("`update()`"), "{refused}");
    let kind = spool.get(1).unwrap().attrs().get("kind").cloned();
    assert_eq!(kind, Some(Value::Str("raw".into())));
    assert_eq!(spool.get(1).unwrap().load().unwrap().shape(), made.shape());
    let refused = spool.get(2).unwrap_err().to_string();
    assert!(refused.contains("small.mseed changed"), "{refused}");
    assert!(refused.contains("`update()`"), "{refused}");
    assert_eq!(ids(&spool.update().unwrap()), before);
}

/// The rows a spool was opened with answer its selections, not those another
/// spool's update left in the index.
#[test]
fn a_selection_is_of_the_patches_the_spool_was_opened_with() {
    let dir = directory("opened-with");
    let before = ids(&Spool::open(&dir).unwrap());
    let spool = Spool::open(&dir).unwrap();
    fs::remove_file(dir.join("aaa.sac")).unwrap();
    // (of another time, or a coarse clock has it for the file moved)
    let file = dir.join("new.sac");
    sac(&file, b"NEW     ", 30);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    let opened = fs::File::options().write(true).open(&file).unwrap();
    opened.set_modified(later).unwrap();
    let now = Spool::open(&dir).unwrap().update().unwrap();
    let count = |spool: &Spool, query: Query| spool.select(&[("station", query)]).unwrap().len();
    let glob = |s: &str| Query::Glob(s.into());
    for (station, was, is) in [("AAA", 1, 0), ("BBB", 1, 1), ("NEW", 0, 1), ("*", 3, 3)] {
        assert_eq!(count(&spool, glob(station)).unwrap(), was, "{station}");
        assert_eq!(count(&now, glob(station)).unwrap(), is, "{station}");
    }
    let start = End::Time(MSEED_START);
    let later = [("time", Query::Range(Range::new(start, End::Open)))];
    assert_eq!(ids(&spool.select(&later).unwrap()), before[2..]);
    assert_eq!(spool.len().unwrap(), 3);
}

/// Each opens an index of its own connection, as a process does, and brings
/// one that is not finished up to date itself, writing rows the others wrote.
#[test]
fn a_new_directory_opened_several_times_at_once_is_whole_in_each() {
    let dir = directory("at-once");
    let names = [b"S0      ", b"S1      ", b"S2      ", b"S3      "];
    for k in 0..600 {
        let station = names[k % names.len()];
        let second = (k / names.len()) as i32;
        sac(&dir.join(format!("s{k}.sac")), station, second);
    }
    for _ in 0..4 {
        let _ = fs::remove_file(dir.join(INDEX));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let spool = Spool::open(&dir).unwrap();
                    assert_eq!(spool.len().unwrap(), 603);
                    for station in ["S0", "S1", "S2", "S3"] {
                        let one = [("station", Query::Equal(station.into()))];
                        let one = spool.select(&one).unwrap();
                        assert_eq!(one.len().unwrap(), 150, "{station}");
                        assert_eq!(one.iter().filter(|p| p.is_ok()).count(), 150);
                    }
                });
            }
        });
    }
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
    assert_eq!(dasrust::INDEX_VERSION, 11);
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
    let held: Vec<_> = fs::read_dir(maps.join(".dasrust_rust"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(".dasrust_index_") && n.ends_with(".sqlite3"))
        .collect();
    assert_eq!(held.len(), 1, "{held:?}");
}

/// A directory of miniSEED files, each of one second at 100 Hz of the
/// channels `channels` of the stations its letters name, a file after
/// another.
fn seconds(name: &str, files: &[&str], channels: &[&str]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dasrust-index-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for (k, stations) in files.iter().enumerate() {
        let start = MSEED_START + k as i64 * SECOND;
        let time = exact_time(start, Ratio::from(i128::from(SECOND / 100)), 100).unwrap();
        let rows: Vec<(String, &str)> = (stations.chars())
            .flat_map(|s| channels.iter().map(move |c| (s.to_string(), *c)))
            .collect();
        let n = rows.len();
        let text = |label: fn(&(String, &str)) -> String| {
            labels(&rows.iter().map(label).collect::<Vec<_>>()).unwrap()
        };
        let on = Some("seed_id");
        let coords = vec![
            ("seed_id", None, text(|(s, c)| format!("XX.{s}.00.{c}"))),
            ("time", None, time),
            ("network", on, text(|_| "XX".into())),
            ("station", on, text(|(station, _)| station.clone())),
            ("location", on, text(|_| "00".into())),
            ("channel", on, text(|(_, channel)| channel.to_string())),
        ];
        let coords = manager(&["seed_id", "time"], coords).unwrap();
        let data = Data::from_vec(vec![k as i32; n * 100], vec![n, 100]).unwrap();
        let patch = Patch::new(data, coords, Attrs::new()).unwrap();
        let path = dir.join(format!("{k}.mseed"));
        patch.write_mseed(&path, &Mseed::default()).unwrap();
    }
    dir
}

/// Patches of several stations, whose index rows state the first and the
/// last label only, merge by the labels their files hold.
#[test]
fn files_of_several_stations_merge_by_their_labels() {
    let dir = seconds("labels", &["ABD", "ABD", "ACD"], &["HHZ"]);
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

/// A spool's patches are made from its index's rows: a file is opened for
/// the labels of each set of channels, and one more to see that the rows
/// of a kind state their patches, unless the file held several.
#[test]
fn patches_are_made_from_their_rows() {
    let files = ["ABD", "ABD", "ACD", "ABD", "ABCD", "ACD", "ABD"];
    let single = ["A", "A", "B", "C", "A"];
    let cases = [
        ("one", &files[..], &["HHZ"][..], &[0, 1, 2, 4][..]),
        (
            "three",
            &files[..],
            &["HHE", "HHN", "HHZ"][..],
            &[0, 2, 4][..],
        ),
        ("single", &single[..], &["HHZ"][..], &[0, 1][..]),
    ];
    for (name, files, channels, opened) in cases {
        let dir = seconds(name, files, channels);
        let path = |k: usize| dir.join(format!("{k}.mseed"));
        let expected: Vec<Patch> = (0..files.len())
            .flat_map(|k| read(path(k)).unwrap())
            .map(|p| p.load().unwrap())
            .collect();
        let spool = Spool::open(&dir).unwrap();
        let away = dir.with_extension("away");
        let _ = fs::remove_dir_all(&away);
        fs::create_dir_all(&away).unwrap();
        let gone: Vec<usize> = (0..files.len()).filter(|k| !opened.contains(k)).collect();
        for &k in &gone {
            fs::rename(path(k), away.join(k.to_string())).unwrap();
        }
        let made: Vec<Patch> = spool.iter().map(Result::unwrap).collect();
        assert_eq!(made.len(), files.len() * channels.len());
        for (made, read) in made.iter().zip(&expected) {
            assert!(!made.is_loaded());
            assert_eq!(stated(made), stated(read), "{name}");
        }
        // what selects and merges them opens no other
        let one = [(
            "time",
            Query::from(Range::new(End::Time(MSEED_START + SECOND), End::Open)),
        )];
        let kept = spool.select(&one).unwrap();
        assert_eq!(
            kept.iter().map(Result::unwrap).count(),
            made.len() - channels.len()
        );
        let by = Merge::default().group(["station"]);
        assert!(spool.merge_with("time", &by).unwrap().len().unwrap() > 0);
        // the samples of a file that is gone are refused, until it is back
        let first = gone[0] * channels.len();
        let refused = made[first].load().unwrap_err().to_string();
        assert!(refused.contains("is gone"), "{refused}");
        assert!(refused.contains("`update()`"), "{refused}");
        for &k in &gone {
            fs::rename(away.join(k.to_string()), path(k)).unwrap();
        }
        for (made, read) in made.iter().zip(&expected) {
            same_samples(&made.load().unwrap(), read);
        }
    }
}

/// The windows of one file open it once, and each keeps what it reads.
#[test]
fn the_windows_of_a_file_open_it_once() {
    let dir = seconds("windows", &["AB"], &["HHZ"]);
    let path = dir.join("0.mseed");
    let whole = read(&path).unwrap()[0].load().unwrap();
    let spool = Spool::open(&dir).unwrap();
    let windows = Merge::default().length((0.1, "s"));
    let windows = spool.merge_with("time", &windows).unwrap();
    let first = windows.get(0).unwrap();
    let away = dir.join("away");
    fs::rename(&path, &away).unwrap();
    let made: Vec<Patch> = windows.iter().map(Result::unwrap).collect();
    fs::rename(&away, &path).unwrap();
    assert_eq!(made.len(), 10);
    assert_eq!(laid(&made[0]), laid(&first));
    for (k, window) in made.iter().enumerate() {
        assert!(!window.is_loaded());
        let from = 10 * k as i64;
        let of = [("time", Samples::Range(Some(from), Some(from + 10)))];
        same_samples(&window.load().unwrap(), &whole.iselect(&of).unwrap());
    }
    // each `get` gives a patch of its own, not loaded by another's use
    let (one, other) = (spool.get(0).unwrap(), spool.get(0).unwrap());
    one.load().unwrap();
    assert!(!other.is_loaded());
    assert_eq!(Spool::new([one, other]).unwrap().len().unwrap(), 2);
}

/// A station's file, whatever other stations' there are.
type Station = fn(&Path, &[u8; 8]);

/// A SAC or miniSEED file that has taken the place of another, of its size
/// and time, is refused: its codes are not those of the patch made from its
/// row.
#[test]
fn a_file_swapped_for_one_of_its_size_and_time_is_refused() {
    let one_record: Station = |path, station| {
        let mut raw = fs::read(MSEED).unwrap()[..512].to_vec();
        raw[8..13].copy_from_slice(&station[..5]);
        fs::write(path, raw).unwrap();
    };
    let cases: [(&str, Station, &str); 2] = [
        ("sac", |path, station| sac(path, station, 0), "NT._.10.HSF"),
        ("mseed", one_record, "XX._.00.HHZ"),
    ];
    for (format, write, of) in cases {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dasrust-swapped-{format}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = |station: &str| dir.join(format!("{station}.{format}"));
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let stations = ["A", "B", "C", "D"];
        for station in stations {
            let code = format!("{station:<8}");
            write(&path(station), code.as_bytes().try_into().unwrap());
            let file = fs::File::options().write(true).open(path(station)).unwrap();
            file.set_modified(time).unwrap();
        }
        // the first two are read to see that their rows state their patches
        let spool = Spool::open(&dir).unwrap();
        let made: Vec<Patch> = spool.iter().map(Result::unwrap).collect();
        let named: Vec<String> = made.iter().map(id).collect();
        let [c, d] = ["C", "D"].map(|station| {
            let name = of.replace('_', station);
            named.iter().position(|id| *id == name).unwrap()
        });
        let away = dir.join("away");
        let moves = [
            (path("C"), &away),
            (path("D"), &path("C")),
            (away.clone(), &path("D")),
        ];
        for (from, to) in moves {
            fs::rename(from, to).unwrap();
        }
        for k in [c, d] {
            let refused = made[k].load().unwrap_err().to_string();
            assert!(
                refused.contains("set its time to now"),
                "{format}: {refused}"
            );
        }
        let a = named.iter().position(|id| *id == of.replace('_', "A"));
        let a = made[a.unwrap()].load().unwrap();
        same_samples(&a, &read(path("A")).unwrap()[0]);
    }
}

/// A merge of patches told apart by their labels opens a file for each set
/// of stations, and no other: of the directory, of a selection that cuts
/// the labels or not, in windows, and of a merge, planned over its members
/// or, where samples were selected of it, over its outputs.
#[test]
fn a_merge_by_labels_opens_a_file_for_each_set() {
    let files = ["ABD", "ABD", "ACD", "ABD", "ACD", "ACD"];
    let dir = seconds("merges", &files, &["HHE", "HHZ"]);
    let path = |k: usize| dir.join(format!("{k}.mseed"));
    let read = (0..files.len()).flat_map(|k| read(path(k)).unwrap());
    let read = Spool::new(read.map(|p| p.load().unwrap())).unwrap();
    let by = || Merge::default().group(["network", "station", "channel"]);
    let merge = |spool: Spool| spool.merge_with("time", &by()).unwrap();
    let among = |spool: Spool, names: &str| {
        let query = [("seed_id", Query::Glob(names.into()))];
        merge(spool.select(&query).unwrap())
    };
    let late = Range::new(End::Time(MSEED_START + SECOND / 2), End::Open);
    type Case<'a> = (&'a str, &'a dyn Fn(Spool) -> Spool, usize);
    let cases: [Case<'_>; 8] = [
        ("all", &merge, 8),
        (
            "later",
            &|s| merge(s.select(&[("time", Query::from(late))]).unwrap()),
            8,
        ),
        (
            "windows",
            &|s| s.merge_with("time", &by().length(0.5)).unwrap(),
            24,
        ),
        ("two stations", &|s| among(s, "XX.[ABC].*"), 8),
        ("every station", &|s| among(s, "XX.*"), 8),
        ("a merge", &|s| merge(merge(s)), 8),
        (
            "a merge in windows",
            &|s| merge(s).merge_with("time", &by().length(0.5)).unwrap(),
            24,
        ),
        (
            "samples of a merge",
            &|s| {
                let late = [("time", Samples::Range(Some(5), None))];
                merge(merge(s).iselect(&late).unwrap())
            },
            8,
        ),
    ];
    for (name, plan, count) in cases {
        let spool = Spool::open(&dir).unwrap();
        let gone = [1, 3, 4, 5];
        for k in gone {
            fs::rename(path(k), dir.join(format!("{k}.away"))).unwrap();
        }
        let ours = plan(spool);
        assert_eq!(ours.len().unwrap(), count, "{name}");
        for k in gone {
            fs::rename(dir.join(format!("{k}.away")), path(k)).unwrap();
        }
        let theirs = plan(read.clone()).load_all().unwrap();
        assert_eq!(theirs.len(), count, "{name}");
        for (ours, theirs) in ours.load_all().unwrap().iter().zip(&theirs) {
            assert_eq!(laid(ours), laid(theirs), "{name}");
            same_samples(ours, theirs);
        }
    }
}

/// A file that was another when it was read before is read as it is now.
#[test]
fn an_earlier_read_of_a_file_is_let_go() {
    let dir = seconds("earlier", &["AB", "AB", "AB"], &["HHE", "HHZ"]);
    Spool::open(&dir).unwrap();
    let last = dir.join("2.mseed");
    let expected: Vec<Patch> = read(&last).unwrap();
    let expected: Vec<Patch> = expected.iter().map(|p| p.load().unwrap()).collect();
    let (bytes, at) = (fs::read(&last).unwrap(), fs::metadata(&last).unwrap());
    fs::copy(dir.join("0.mseed"), &last).unwrap();
    read(&last).unwrap()[0].load().unwrap();
    fs::write(&last, bytes).unwrap();
    let file = fs::File::options().write(true).open(&last).unwrap();
    file.set_modified(at.modified().unwrap()).unwrap();
    let spool = Spool::open(&dir).unwrap();
    assert_eq!(spool.scanned(), 0);
    for (made, read) in spool.iter().skip(4).zip(&expected) {
        same_samples(&made.unwrap().load().unwrap(), read);
    }
}

/// A directory moved since it was indexed, its index with it: every file
/// has another path and its patches other ids, which are made again, the
/// files opened no more than where the directory was.
#[test]
fn a_moved_directorys_patches_are_made_from_their_rows() {
    let files = ["AB", "AB", "CD", "AB", "CD"];
    for (name, channels, opened) in [
        ("moved", &["HHE", "HHZ"][..], &[0, 2][..]),
        ("moved-one", &["HHZ"][..], &[0, 1, 2][..]),
    ] {
        let was = seconds(name, &files, channels);
        Spool::open(&was).unwrap();
        let dir = was.with_extension("now");
        let _ = fs::remove_dir_all(&dir);
        fs::rename(&was, &dir).unwrap();
        // (as the made ones name it, whose files are away: through no link)
        let dir = fs::canonicalize(&dir).unwrap();
        let path = |k: usize| dir.join(format!("{k}.mseed"));
        let expected: Vec<Patch> = (0..files.len())
            .flat_map(|k| read(path(k)).unwrap())
            .map(|p| p.load().unwrap())
            .collect();
        let spool = Spool::open(&dir).unwrap();
        for k in (0..files.len()).filter(|k| !opened.contains(k)) {
            fs::rename(path(k), dir.join(format!("{k}.away"))).unwrap();
        }
        let made: Vec<Patch> = spool.iter().map(Result::unwrap).collect();
        for k in (0..files.len()).filter(|k| !opened.contains(k)) {
            fs::rename(dir.join(format!("{k}.away")), path(k)).unwrap();
        }
        assert_eq!(made.len(), expected.len());
        for (made, read) in made.iter().zip(&expected) {
            assert_eq!(stated(made), stated(read), "{name}");
            same_samples(&made.load().unwrap(), read);
        }
        let by = Merge::default().group(["station", "channel"]);
        let merged = |spool: Spool| spool.merge_with("time", &by).unwrap().load_all().unwrap();
        let (ours, theirs) = (merged(spool), merged(Spool::new(expected).unwrap()));
        assert_eq!(ours.len(), theirs.len());
        for (ours, theirs) in ours.iter().zip(&theirs) {
            assert_eq!(stated(ours), stated(theirs), "{name}");
        }
    }
}
