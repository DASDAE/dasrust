//! Files read with no Python: a miniSEED file and an Arrow patch of the test
//! data, and SAC and miniSEED files this test writes, as a caller who only
//! links the crate reads them.
#![cfg(feature = "readers")]

use std::path::{Path, PathBuf};

use dasrust::{Coord, Data, Error, Patch, Value, get_format, read, read_bytes, scan};
use dasrust_core::values::num::Num;
use libmseed::{FormatVersion, NsTime, PackOptions, Record, Samples};

/// `tests/data/mseed_small.py` writes it: two stations of 300 Steim-2
/// samples at 100 Hz from 2024-01-02T03:04:05.5.
const MSEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/mseed_small.mseed"
);
const MSEED_START: i64 = 1_704_164_645_500_000_000;

/// `tests/data/arrow_small.py` writes it: a message of 4 times by 3
/// distances, from the same time, 1/1024 s apart.
const ARROW: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/arrow_small.arrows"
);

fn text(patch: &Patch, name: &str) -> Vec<String> {
    match patch.coords().coord(name).unwrap() {
        Coord::Text(c) => (0..c.values().len()).map(|i| c.text(i)).collect(),
        Coord::Numeric(_) => panic!("{name} holds numbers"),
    }
}

/// The time coordinate's first label and step, in nanoseconds.
fn times(patch: &Patch) -> (i64, i64) {
    let time = patch.coords().coord("time").unwrap();
    let step = time.numeric().unwrap().step.unwrap();
    match (time.min().unwrap().unwrap(), step) {
        (Num::Time(start, _), Num::Time(step, _)) => (start, step),
        other => panic!("not times: {other:?}"),
    }
}

/// A big-endian SAC version 6 file of five float32 samples at 50 Hz, its
/// start 2023-07-19T13:14:15.16, every other field undefined but its codes.
fn sac(path: &Path) {
    let mut floats = [-12345.0f32; 70];
    floats[0] = 0.02;
    floats[5] = 0.0;
    let mut ints = [-12345i32; 40];
    for (index, value) in [(0, 2023), (1, 200), (2, 13), (3, 14), (4, 15), (5, 160)] {
        ints[index] = value;
    }
    for (index, value) in [(6, 6), (9, 5), (15, 1), (35, 1)] {
        ints[index] = value;
    }
    let mut texts = [*b"-12345  "; 24];
    for (index, value) in [
        (0, b"ABC     "),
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
    std::fs::write(path, raw).unwrap();
}

/// A miniSEED 3 trace of three samples 5 * 10^9 s apart, from
/// 2023-11-14T22:13:20.
fn past_the_times_held(path: &Path) {
    let start = NsTime::from_nanos(1_700_000_000_000_000_000);
    let mut record = Record::new("FDSN:XX_STA_00_H_H_Z", start);
    record.sample_rate = 2e-10;
    record.samples = Some(Samples::Int32(vec![1, 2, 3]));
    let options = PackOptions {
        format: Some(FormatVersion::V3),
        flush: true,
        ..Default::default()
    };
    std::fs::write(path, record.pack(&options).unwrap().concat()).unwrap();
}

fn written(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("dasrust-read");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn a_mseed_file_reads_as_one_patch_of_its_stations() {
    assert_eq!(
        get_format(MSEED).unwrap(),
        Some(("MSEED".into(), "2".into()))
    );
    let patches = read(MSEED).unwrap();
    assert_eq!(patches.len(), 1);
    let patch = &patches[0];
    assert_eq!(patch.dims(), ["seed_id", "time"]);
    assert_eq!(patch.shape(), [2, 300]);
    assert_eq!(patch.dtype().name(), "int32");
    assert_eq!(text(patch, "station"), ["STA1", "STA2"]);
    assert_eq!(text(patch, "seed_id"), ["XX.STA1.00.HHZ", "XX.STA2.00.HHZ"]);
    assert_eq!(text(patch, "channel"), ["HHZ", "HHZ"]);
    assert_eq!(times(patch), (MSEED_START, 10_000_000));
    let view = patch.view::<i32>().unwrap();
    assert_eq!(
        view.slice(ndarray::s![.., ..3])
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [-400, -397, -394, 1000, 993, 986]
    );
    assert_eq!(view[[1, 299]], 1000 - 7 * 299);
    assert!(patch.attrs().is_complete());
    assert_eq!(patch.attrs().get("tag"), Some(&Value::from("")));
}

#[test]
fn other_data_leaves_the_data_id_out() {
    let patch = &read(MSEED).unwrap()[0];
    assert!(matches!(patch.attrs().get("data_id"), Some(Value::Str(id)) if !id.is_empty()));
    let data = Data::from_vec(vec![7i32; 600], vec![2, 300]).unwrap();
    let other = patch.with_data(data).unwrap();
    assert_eq!(other.attrs().get("data_id"), Some(&Value::from("")));
    assert!(!other.attrs().is_complete());
    assert_eq!(other.attrs().get("tag"), patch.attrs().get("tag"));
}

#[test]
fn a_scan_of_a_replaced_file_loads_the_file_there_now() {
    let path = written("replaced");
    std::fs::copy(MSEED, &path).unwrap();
    let before = read(&path).unwrap();
    before[0].data().load().unwrap();
    // another file at the path, read and loaded from: a scan's patches
    // load from the file it scanned
    sac(&path);
    let after = scan(&path).unwrap();
    let samples = after[0].data().view::<f32>().unwrap();
    assert_eq!(
        samples.iter().copied().collect::<Vec<_>>(),
        [1.5, -2.0, 3.25, 0.0, 8.0]
    );
}

#[cfg(unix)]
#[test]
fn a_file_not_opened_to_load_is_named() {
    use std::os::unix::fs::PermissionsExt;

    let path = written("closed.mseed");
    let _ = std::fs::remove_file(&path);
    std::fs::copy(MSEED, &path).unwrap();
    let patches = scan(&path).unwrap();
    std::fs::set_permissions(&path, PermissionsExt::from_mode(0o000)).unwrap();
    if std::fs::File::open(&path).is_ok() {
        return; // root reads it all the same
    }
    let Err(Error::Io(e)) = patches[0].load() else {
        panic!("not an I/O error");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied);
    assert!(e.to_string().starts_with(path.to_str().unwrap()), "{e}");
}

/// Writes miniSEED 2 at 99.98 Hz, whose records start between microseconds;
/// the second's samples have a code Steim-2 lacks.
fn damaged(path: &Path) {
    let mut record = Record::new("FDSN:XX_STA_00_H_H_Z", NsTime::from_nanos(MSEED_START));
    record.sample_rate = 99.98;
    record.samples = Some(Samples::Int32((0..5_001).map(|i| i % 100).collect()));
    let options = PackOptions {
        format: Some(FormatVersion::V2),
        record_length: Some(512),
        flush: true,
        ..Default::default()
    };
    let mut raw = record.pack(&options).unwrap();
    // the second frame's third word: nibble 10 with dnib 00
    let frame = &mut raw[1][64 + 64..];
    frame[0] = frame[0] & !0b1100 | 0b1000;
    frame[8] &= 0b0011_1111;
    std::fs::write(path, raw.concat()).unwrap();
}

#[test]
fn a_damaged_record_is_named_and_windows_beside_it_read() {
    let path = written("damaged.mseed");
    damaged(&path);
    // records off one grid by parts of a microsecond, and yet one recording
    let patches = read(&path).unwrap();
    let [whole] = &patches[..] else {
        panic!("{} patches", patches.len());
    };
    assert_eq!(whole.shape(), [1, 5_001]);
    let alone = whole.load().unwrap_err().to_string();
    let named = format!("{} was not read: the record of 20", path.display());
    assert!(alone.starts_with(&named), "{alone}");
    assert!(
        alone.contains(" at byte 512: invalid Steim data"),
        "{alone}"
    );
    let window = |from, to| {
        let range = dasrust::Samples::Range(from, to);
        whole.iselect(&[("time", range)]).unwrap()
    };
    let last = window(Some(5_000), None);
    assert_eq!(last.view::<i32>().unwrap()[[0, 0]], 0);
    #[cfg(feature = "spool")]
    {
        let parts = [window(None, Some(100)), window(Some(100), None)];
        let merged = dasrust::Spool::new(parts).unwrap().merge("time").unwrap();
        let joined = merged.get(0).unwrap();
        assert_eq!(merged.len().unwrap(), 1);
        assert_eq!(joined.load().unwrap_err().to_string(), alone);
    }
}

/// The records of `MSEED`'s stations, the second's stated in Steim-3.
#[cfg(feature = "spool")]
fn not_all_read() -> Vec<u8> {
    let mut raw = std::fs::read(MSEED).unwrap();
    let blockette = 512 + usize::from(u16::from_be_bytes([raw[512 + 46], raw[512 + 47]]));
    assert_eq!(raw[blockette..blockette + 2], 1000u16.to_be_bytes());
    raw[blockette + 4] = 19;
    raw
}

/// A file read without a part of it is named by the spool, which tells
/// waveforms not decoded from a log.
#[cfg(feature = "spool")]
#[test]
fn a_spool_of_files_names_what_it_was_read_without() {
    use dasrust::{End, Query, Range, Spool};
    let mut log = Record::new("FDSN:XX_01_00_L_O_G", NsTime::from_nanos(MSEED_START));
    log.samples = Some(Samples::Text(b"clock locked".to_vec()));
    log.encoding = Some(libmseed::Encoding::TEXT);
    let options = PackOptions {
        format: Some(FormatVersion::V2),
        flush: true,
        ..Default::default()
    };
    let log = log.pack(&options).unwrap().concat();
    let (waves, part) = (std::fs::read(MSEED).unwrap(), not_all_read());
    let file = |name: &str, raw: &[&[u8]]| {
        std::fs::write(written(name), raw.concat()).unwrap();
        written(name)
    };
    let files = [
        file("whole.mseed", &[&waves]),
        file("log_beside.mseed", &[&log, &waves]),
        file("part.mseed", &[&part]),
        file("both.mseed", &[&log, &part]),
        file("log.mseed", &[&log]),
    ];
    let told = |spool: &Spool| -> Vec<(PathBuf, bool, bool)> {
        let skipped = spool.skipped().unwrap().into_iter();
        skipped.map(|s| (s.path, s.partly, s.undecoded)).collect()
    };
    let spool = Spool::read(&files).unwrap();
    let left_out = [
        (1, true, false),
        (2, true, true),
        (3, true, true),
        (4, false, false),
    ]
    .map(|(k, partly, undecoded)| (files[k].clone(), partly, undecoded));
    assert_eq!(told(&spool), left_out);
    let why = &spool.skipped().unwrap()[2].why;
    assert!(why.contains("XX_01_00_L_O_G") && why.contains("XX.STA2.00.HHZ (encoding 19"));
    // the patches are those `read` gives of each file in turn
    let ids = |patches: Vec<Patch>| -> Vec<Value> {
        let id = |p: &Patch| p.attrs().get("data_id").unwrap().clone();
        patches.iter().map(id).collect()
    };
    let each = files.iter().flat_map(|file| read(file).unwrap()).collect();
    assert_eq!(ids(spool.iter().map(Result::unwrap).collect()), ids(each));

    // as told by what is selected from it, and by an update, not by a merge
    let later = Range::new(End::Time(MSEED_START + 1_000_000_000), End::Open);
    let cut = spool.select(&[("time", Query::Range(later))]).unwrap();
    assert_eq!(told(&cut), left_out);
    assert_eq!(told(&spool.update().unwrap()), left_out);
    assert_eq!(told(&spool.merge("time").unwrap()), []);
    assert_eq!(told(&Spool::new(read(&files[2]).unwrap()).unwrap()), []);

    // a file of nothing else is refused, as `read` refuses it
    let none = file("none.mseed", &[&log, &part[512..]]);
    let refused = Spool::read([&files[0], &none]).unwrap_err();
    assert_eq!(refused.to_string(), read(&none).unwrap_err().to_string());
    assert!(matches!(refused, Error::Declined { path, undecoded: true, .. } if path == none));
}

#[cfg(feature = "spool")]
#[test]
fn a_spool_of_files_keeps_no_samples() {
    use dasrust::{Query, Samples, Spool};
    let path = written("kept.mseed");
    damaged(&path);
    let mut patches = read(MSEED).unwrap();
    let other = read(&path).unwrap().remove(0);
    let window = [("time", Samples::Range(None, Some(50)))];
    patches.extend([&patches[0], &other].map(|p| p.iselect(&window).unwrap()));
    let spool = Spool::new(patches).unwrap();
    let count = spool.len().unwrap();
    let none_loaded =
        |spool: &Spool| (0..spool.len().unwrap()).all(|k| !spool.get(k).unwrap().is_loaded());
    for patch in spool.iter() {
        assert!(patch.unwrap().load().unwrap().is_loaded());
    }
    assert!(none_loaded(&spool));
    assert_eq!(spool.load_all().unwrap().len(), count);
    assert!(none_loaded(&spool));
    // nor does the spool that a text some labels match makes of its members
    let one = spool
        .select(&[("station", Query::Equal("STA1".into()))])
        .unwrap();
    for patch in one.iter() {
        let patch = patch.unwrap();
        assert_eq!(text(&patch, "station"), ["STA1"]);
        patch.load().unwrap();
    }
    assert!(one.len().unwrap() > 1 && none_loaded(&one) && none_loaded(&spool));
    // a patch handed out keeps what it read, its clones with it, and is
    // the member it was
    let patch = spool.get(0).unwrap();
    let clone = patch.clone();
    patch.load().unwrap();
    assert!(clone.is_loaded());
    let again = Spool::new([patch.clone(), spool.get(0).unwrap()]).unwrap();
    assert_eq!(again.len().unwrap(), 1);
    // and a member in memory is shared, not read again
    let at = |patch: &Patch| patch.view::<i32>().unwrap().as_ptr();
    assert_eq!(at(&again.get(0).unwrap()), at(&patch));
}

#[test]
fn a_scan_loads_no_data() {
    let patch = &scan(MSEED).unwrap()[0];
    assert!(!patch.is_loaded());
    assert_eq!(patch.shape(), [2, 300]);
    assert_eq!(patch.load().unwrap().view::<i32>().unwrap()[[0, 1]], -397);
}

#[test]
fn a_big_endian_sac_file_reads_native() {
    let path = written("trace.sac");
    sac(&path);
    assert_eq!(get_format(&path).unwrap(), Some(("SAC".into(), "6".into())));
    let patch = &read(&path).unwrap()[0];
    assert_eq!(patch.dims(), ["seed_id", "time"]);
    assert_eq!(patch.shape(), [1, 5]);
    assert_eq!(patch.dtype().name(), "float32");
    assert_eq!(text(patch, "network"), ["NT"]);
    assert_eq!(text(patch, "source_id"), ["FDSN:NT_ABC_10_H_S_F"]);
    assert_eq!(times(patch), (1_689_772_455_160_000_000, 20_000_000));
    let view = patch.view::<f32>().unwrap();
    assert_eq!(
        view.iter().copied().collect::<Vec<_>>(),
        [1.5, -2.0, 3.25, 0.0, 8.0]
    );
    assert_eq!(text(patch, "seed_id"), ["NT.ABC.10.HSF"]);
}

#[test]
fn an_arrow_patch_reads_from_its_file_and_in_place_from_a_message() {
    let format = Some(("DASARROW".into(), "1".into()));
    assert_eq!(get_format(ARROW).unwrap(), format);
    let message = std::fs::read(ARROW).unwrap();
    let held = message.as_ptr_range();
    let stored = read(ARROW).unwrap().remove(0);
    let sent = read_bytes("", message).unwrap().remove(0);
    for patch in [&stored, &sent] {
        assert_eq!(patch.dims(), ["time", "distance"]);
        assert_eq!(patch.dtype().name(), "float32");
        assert_eq!(times(patch), (MSEED_START, 976_562));
        assert_eq!(patch.attrs().get("station"), Some(&Value::from("STA1")));
        assert!(patch.attrs().is_complete());
        let view = patch.view::<f32>().unwrap();
        let expected: Vec<f32> = (0..12u8).map(|x| f32::from(x) / 2.0).collect();
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), expected);
    }
    let samples = sent.view::<f32>().unwrap().as_ptr().cast();
    assert!(held.contains(&samples));
    // the ids the patch was sent with
    let id = |patch: &Patch| patch.attrs().get("origin_id").cloned();
    assert_eq!(id(&stored), id(&sent));
}

#[test]
fn a_damaged_message_says_why_it_is_not_read() {
    let message = std::fs::read(ARROW).unwrap();
    let why = |bytes: Vec<u8>| read_bytes("message", bytes).unwrap_err().to_string();
    let short = why(message[..message.len() - 60].to_vec());
    assert_eq!(short, "message was not read: an Arrow message cut short.");
    let stated = br#""version": "1.0""#;
    let at = message.windows(stated.len()).position(|w| w == stated);
    let mut later = message.clone();
    later[at.unwrap() + 12] = b'2';
    assert!(why(later).contains("version 2.0 of DASCore's Arrow patch format"));
}

#[test]
fn a_file_declined_over_the_engines_refusal_says_why_filled() {
    // its last sample is past what datetime64[ns] holds
    let path = written("rate.mseed");
    past_the_times_held(&path);
    let error = read(&path).unwrap_err();
    assert!(matches!(error, Error::Declined { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        format!(
            "{} was not read: Coord: A grid of 3 samples with step \
             5000000000000000000/1 ticks from 1700000000000000000 exceeds the \
             datetime64[ns] range.",
            path.display()
        )
    );
}
