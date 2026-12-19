//! Files read with no Python: a miniSEED file of the test data, and SAC
//! and miniSEED files this test writes, as a caller who only links the
//! crate reads them.
#![cfg(feature = "readers")]

use std::path::{Path, PathBuf};

use dasrust::{Coord, Data, Error, Patch, Value, get_format, read, scan};
use dasrust_core::values::num::Num;
use libmseed::{FormatVersion, NsTime, PackOptions, Record, Samples};

/// `tests/data/mseed_small.py` writes it: two stations of 300 Steim-2
/// samples at 100 Hz from 2024-01-02T03:04:05.5.
const MSEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/mseed_small.mseed"
);
const MSEED_START: i64 = 1_704_164_645_500_000_000;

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

/// A miniSEED 3 trace of 100,000 samples at 99.99923456789012 Hz, a rate
/// measured in double precision, from 2023-11-14T22:13:20 (DASDAE/dasrust#30).
fn measured_rate(path: &Path) {
    let start = NsTime::from_nanos(1_700_000_000_000_000_000);
    let mut record = Record::new("FDSN:XX_STA_00_H_H_Z", start);
    record.sample_rate = 99.99923456789012;
    record.samples = Some(Samples::Int32((0..100_000).collect()));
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
    assert_eq!(patch.dims(), ["channel", "time"]);
    assert_eq!(patch.shape(), [2, 300]);
    assert_eq!(patch.dtype().name(), "int32");
    assert_eq!(text(patch, "station"), ["STA1", "STA2"]);
    assert_eq!(text(patch, "seed_channel"), ["HHZ", "HHZ"]);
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
    assert_eq!(
        patch.attrs().get("tag"),
        Some(&Value::Str("XX.00.HHZ".into()))
    );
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
    assert_eq!(patch.dims(), ["channel", "time"]);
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
    assert_eq!(
        patch.attrs().get("tag"),
        Some(&Value::Str("NT.ABC.10.HSF".into()))
    );
}

#[test]
fn a_file_declined_over_the_engines_refusal_says_why_filled() {
    // the step is the reciprocal of the rate's shortest decimal, so its
    // grid's arithmetic passes what datetime64[ns] holds
    let path = written("rate.mseed");
    measured_rate(&path);
    let error = read(&path).unwrap_err();
    assert!(matches!(error, Error::Declined { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        format!(
            "{} was not read: Coord: A grid of 100000 samples with step \
             100000000000000000000000/9999923456789011 ticks from 1700000000000000000 \
             exceeds the datetime64[ns] range.",
            path.display()
        )
    );
}
