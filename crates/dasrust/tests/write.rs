//! Patches and spools written to miniSEED and SAC with no Python, and read
//! back: what a file gives is what it was given, or it is not written.
#![cfg(feature = "readers")]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dasrust::{
    Attrs, Coord, Data, Element, Error, Label, Labels, Mseed, MseedEncoding, Num, Patch, Ratio,
    Sac, Samples, exact_time, labels, manager, range, read,
};
use dasrust_core::coords::build;
use dasrust_core::values::{Column, Frac, TimeTy, TimeUnit};
use libmseed::{MsReader, ParseFlags, Record};

/// 2024-01-02T03:04:05.5.
const START: i64 = 1_704_164_645_500_000_000;
const SECOND: i64 = 1_000_000_000;

/// A folder of a test's own, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "write-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(&path).unwrap();
        Dir(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// The names of the files in it.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = (std::fs::read_dir(&self.0).unwrap())
            .map(|f| f.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Network, station, location and channel.
type Nslc<'a> = [&'a str; 4];

const A: Nslc = ["XX", "STA", "00", "HHZ"];
const B: Nslc = ["XX", "STB", "00", "HHZ"];

/// `(seed_id, time)` samples from `start`, `step` ns apart, a trace for
/// each of `codes`, its coordinates as a read makes them.
fn traces<T: Element>(samples: Vec<T>, codes: &[Nslc], start: i64, step: Ratio<i128>) -> Patch {
    let count = samples.len() / codes.len();
    timed(samples, codes, exact_time(start, step, count).unwrap())
}

fn timed<T: Element>(samples: Vec<T>, codes: &[Nslc], time: Coord) -> Patch {
    let shape = vec![codes.len(), samples.len() / codes.len()];
    let along = |at: usize| {
        let column: Vec<&str> = codes.iter().map(|c| c[at]).collect();
        labels(&column).unwrap()
    };
    let ids: Vec<_> = codes.iter().map(|c| c.join(".")).collect();
    let ids: Vec<_> = ids.iter().map(String::as_str).collect();
    let coords = vec![
        ("seed_id", None, labels(&ids).unwrap()),
        ("time", None, time),
        ("network", Some("seed_id"), along(0)),
        ("station", Some("seed_id"), along(1)),
        ("location", Some("seed_id"), along(2)),
        ("channel", Some("seed_id"), along(3)),
    ];
    let coords = manager(&["seed_id", "time"], coords).unwrap();
    Patch::new(
        Data::from_vec(samples, shape).unwrap(),
        coords,
        Attrs::new(),
    )
    .unwrap()
}

/// `time` samples named by attrs.
fn trace<T: Element>(samples: Vec<T>, codes: Nslc, start: i64, step: Ratio<i128>) -> Patch {
    let time = exact_time(start, step, samples.len()).unwrap();
    let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
    let attrs: Attrs = (["network", "station", "location", "channel"].into_iter())
        .zip(codes)
        .collect();
    let shape = vec![samples.len()];
    Patch::new(Data::from_vec(samples, shape).unwrap(), coords, attrs).unwrap()
}

/// A walk of small steps, with a jump now and then.
fn walk(count: usize) -> Vec<i32> {
    let mut at = 7i32;
    (0..count as i32)
        .map(|i| {
            at += (i * 7919) % 201 - 100 + if i % 97 == 0 { 70_000 } else { 0 };
            at
        })
        .collect()
}

/// A step of so many Hz, in ns.
fn hz(rate: i128) -> Ratio<i128> {
    Ratio::new(1_000_000_000, rate)
}

fn values<T: Element>(patch: &Patch) -> Vec<T> {
    patch.view::<T>().unwrap().iter().copied().collect()
}

fn times(patch: &Patch) -> Vec<i64> {
    match patch.coordinate("time").unwrap().labels().unwrap() {
        Some(Labels::Time(ns) | Labels::Duration(ns)) => ns,
        other => panic!("not times: {other:?}"),
    }
}

fn text(patch: &Patch, name: &str) -> Vec<String> {
    match patch.coordinate(name).unwrap().labels().unwrap() {
        Some(Labels::Text(text)) => text,
        other => panic!("not text: {other:?}"),
    }
}

/// Why a patch was not written.
fn why(out: dasrust::Result<()>) -> String {
    match out {
        Err(Error::Unwritable { why, .. }) => why,
        other => panic!("not refused: {other:?}"),
    }
}

/// The one patch of a file.
fn lone(path: &PathBuf) -> Patch {
    let mut patches = read(path).unwrap_or_else(|e| {
        let head = std::fs::read(path).unwrap();
        panic!("{e}: {:?}", &head[..head.len().min(400)])
    });
    assert_eq!(patches.len(), 1, "{patches:?}");
    patches.remove(0)
}

/// Write, read and compare a patch of one network, location and channel
/// code, its stations in order.
fn round_trip<T: Element + PartialEq>(patch: &Patch, options: &Mseed) -> Patch {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    patch.write_mseed(&path, options).unwrap();
    let back = lone(&path).load().unwrap();
    assert_eq!(values::<T>(&back), values::<T>(patch));
    assert_eq!(times(&back), times(patch));
    assert_eq!(dir.names(), ["out.mseed"]);
    back
}

#[test]
fn both_versions_give_back_samples_times_and_codes() {
    for version in [2, 3] {
        let options = Mseed::default().version(version);
        let ints: Vec<i32> = [walk(20_000), walk(20_000).iter().map(|x| -x).collect()].concat();
        let patch = traces(ints.clone(), &[A, B], START, hz(100));
        let back = round_trip::<i32>(&patch, &options);
        assert_eq!(back.shape(), [2, 20_000]);
        assert_eq!(text(&back, "station"), ["STA", "STB"]);
        let ids = ["FDSN:XX_STA_00_H_H_Z", "FDSN:XX_STB_00_H_H_Z"];
        assert_eq!(text(&back, "source_id"), ids);
        let floats: Vec<f32> = ints.iter().map(|&x| x as f32 * 0.1).collect();
        round_trip::<f32>(&traces(floats, &[A, B], START, hz(250)), &options);
        let doubles: Vec<f64> = ints.iter().map(|&x| f64::from(x) / 3.0).collect();
        round_trip::<f64>(&traces(doubles, &[A, B], START, hz(50)), &options);
    }
}

#[test]
fn a_patch_read_is_written_as_it_was() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );
    let patch = &read(path).unwrap()[0];
    let back = round_trip::<i32>(patch, &Mseed::default());
    for name in ["source_id", "network", "station", "location", "channel"] {
        assert_eq!(text(&back, name), text(patch, name));
    }
    let publication = "mseed_publication_version";
    assert_eq!(
        back.attrs().get(publication),
        patch.attrs().get(publication)
    );
}

#[test]
fn either_order_of_dimensions_and_one_alone_are_written() {
    let samples = [walk(900), walk(900)].concat();
    let patch = traces(samples.clone(), &[A, B], START, hz(100));
    let dir = Dir::new();
    let path = dir.file("turned.mseed");
    let turned = patch.transpose(&["time", "seed_id"]).unwrap();
    turned.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(values::<i32>(&lone(&path)), samples);
    let path = dir.file("alone.mseed");
    trace(walk(900), B, START, hz(100))
        .write_mseed(&path, &Mseed::default())
        .unwrap();
    let back = lone(&path);
    assert_eq!(back.shape(), [1, 900]);
    assert_eq!(values::<i32>(&back), walk(900));
    assert_eq!(text(&back, "station"), ["STB"]);
}

#[test]
fn a_leap_second_moves_no_record() {
    // ten seconds before the end of 2016, whose last minute had 61 seconds
    let start = 1_483_228_790 * SECOND;
    for version in [2, 3] {
        let patch = traces(walk(40_000), &[A], start, hz(100));
        round_trip::<i32>(&patch, &Mseed::default().version(version));
    }
}

#[test]
fn version_two_starts_records_on_the_microsecond() {
    // 7812.5, 976.5625 and 3333.3 recurring microseconds apart
    for rate in [128, 1024, 300] {
        let patch = traces(walk(30_000), &[A], START, hz(rate));
        round_trip::<i32>(&patch, &Mseed::default());
    }
}

#[test]
fn version_three_holds_nanoseconds_and_long_codes() {
    let long = ["NETWORK1", "STATION9", "LOC", "HH_SS_FF"];
    let patch = traces(walk(9_000), &[long], START + 123, hz(128));
    let back = round_trip::<i32>(&patch, &Mseed::default().version(3));
    assert_eq!(text(&back, "station"), ["STATION9"]);
    assert_eq!(text(&back, "channel"), ["HH_SS_FF"]);
}

#[test]
fn times_version_two_does_not_hold_are_written_near_them() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    // a start between two microseconds, and 99.99923456 Hz, no ratio a
    // record holds
    let odd = Ratio::new(1_000_000_000i128 * 100_000_000, 9_999_923_456);
    for (start, step) in [(START + 123, hz(100)), (START, odd)] {
        let patch = traces(walk(9_000), &[A], start, step);
        patch.write_mseed(&path, &Mseed::default()).unwrap();
        let back = lone(&path);
        assert_eq!(values::<i32>(&back), walk(9_000));
        assert!(apart(&times(&back), &times(&patch)) < 10_000);
        round_trip::<i32>(&patch, &Mseed::default().version(3));
    }
    // stated as 100 Hz, 100.00009 Hz is a hundredth of a step off after
    // 11,111 samples, where a record of this length has room for 100,000
    let long = fast(0, 100_000);
    long.write_mseed(&path, &Mseed::default().record_length(65_536))
        .unwrap();
    let most = records(&path, 65_536).iter().map(|r| r.1).max();
    assert!((10_000..11_111).contains(&most.unwrap()), "{most:?}");
    // at 1 MHz, a start between two microseconds is half a step off either
    let half = trace(vec![1i32, 2, 3], A, START + 500, Ratio::from(1_000));
    half.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(values::<i32>(&lone(&path)), [1, 2, 3]);
    // at 2 MHz, a microsecond is two steps
    let round = Mseed::default().round_times(true);
    let quick = trace(vec![0i32; 9], A, START + 499, Ratio::from(500));
    let refused = why(quick.write_mseed_to(&mut vec![], &round));
    assert!(
        refused.contains("off the microsecond version 2 holds by more than half a step; version 3"),
        "{refused}"
    );
    round_trip::<i32>(&quick, &Mseed::default().version(3));
    let fast = traces(walk(90), &[A], START, Ratio::new(2_000_000_000, 100_001));
    let refused = why(fast.write_mseed_to(&mut vec![], &round));
    assert!(
        refused.contains("version 2 does not hold it, where 3 may: "),
        "{refused}"
    );
    round_trip::<i32>(&fast, &Mseed::default().version(3));
}

#[test]
fn round_steps_and_measured_rates_are_held() {
    let second = i128::from(SECOND);
    for (num, den) in [(86_400, 1), (60, 1), (7, 1), (3, 1), (15, 1000), (3, 1000)] {
        let patch = trace(walk(10_000), A, START, Ratio::new(num * second, den));
        for version in [2, 3] {
            round_trip::<i32>(&patch, &Mseed::default().version(version));
        }
    }
    // version 3 states a step past a second as it is
    for (num, den) in [(123_457, 1), (600_000, 1), (1_234_567, 1000)] {
        let patch = trace(walk(10_000), A, START, Ratio::new(num * second, den));
        round_trip::<i32>(&patch, &Mseed::default().version(3));
    }
    // version 2 states a rate of no ratio in single precision
    for (num, den) in [(142_857, 1000), (199_999, 1000), (33_333, 1000)] {
        let patch = trace(walk(300), A, START, Ratio::new(den * second, num));
        round_trip::<i32>(&patch, &Mseed::default());
    }
    // some 99.9992345679 Hz, of as many digits as a double has
    let measured = Ratio::new(1_000_007_654_379, 100_000);
    let patch = trace(walk(100_000), A, START, measured);
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    patch
        .write_mseed(&path, &Mseed::default().version(3))
        .unwrap();
    assert!(apart(&times(&lone(&path)), &times(&patch)) <= 1);
}

/// `count` samples at 100.00009 Hz, the first sample `from` of a trace.
/// Written as 100 Hz, they are half a step off after 555,556.
fn fast(from: i64, count: usize) -> Patch {
    let step = Ratio::new(i128::from(SECOND) * 100_000, 10_000_009);
    let start = START + (step * i128::from(from)).round().to_integer() as i64;
    trace(vec![0i32; count], A, start, step)
}

/// Each record of a version 2 file, all of one length: its start, and its samples and rate.
fn records(path: &Path, length: usize) -> Vec<(i64, u64, f64)> {
    let raw = std::fs::read(path).unwrap();
    (raw.chunks(length))
        .map(|raw| {
            let record = Record::parse(raw, ParseFlags::empty()).unwrap();
            let rate = record.sample_rate_hz();
            (record.start_time.as_nanos(), record.sample_count, rate)
        })
        .collect()
}

#[test]
fn a_drifting_clock_is_written_by_its_records() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let drifts = |rate, count, parts: i128| {
        let step = hz(rate) * Ratio::new(1_000_000 + parts, 1_000_000);
        trace(vec![0i32; count], A, START, step)
    };
    for patch in [
        // far from the rate stated by its end, and near it
        fast(0, 600_000),
        fast(0, 100_000),
        // an hour or more of clocks that lose some parts in a million
        drifts(100, 360_000, 20),
        drifts(20, 72_000, 4),
        drifts(1, 40_000, 10),
    ] {
        let given = times(&patch);
        let step = (given[1] - given[0]) as u64;
        patch.write_mseed(&path, &Mseed::default()).unwrap();
        let mut at = 0;
        for (start, count, rate) in records(&path, 4096) {
            let last = at + count as usize - 1;
            let ends = start + ((count - 1) as f64 / rate * 1e9) as i64;
            let off = start.abs_diff(given[at]).max(ends.abs_diff(given[last]));
            assert!(off <= step / 100, "{off} ns at {at}");
            at = last + 1;
        }
        assert_eq!(at, given.len());
        // the reader keeps the rate stated where that is within a fifth of a
        // step by the end
        assert!(apart(&times(&lone(&path)), &given) <= step / 5 + step / 100);
        patch
            .write_mseed(&path, &Mseed::default().version(3))
            .unwrap();
        assert_eq!(times(&lone(&path)), given);
    }
}

/// The patch with the rate its recorder stated.
fn stating(patch: Patch, rate: f64) -> Patch {
    let mut attrs = patch.attrs().clone();
    attrs.insert("sample_rate", rate);
    Patch::new(patch.data().clone(), patch.coords().clone(), attrs).unwrap()
}

/// 100 Hz by a clock that loses some parts in a million.
fn losing(parts: i128, start: i64, count: usize) -> Patch {
    let step = hz(100) * Ratio::new(1_000_000 + parts, 1_000_000);
    stating(trace(walk(count), A, start, step), 100.0)
}

fn stated(patch: &Patch) -> f64 {
    match patch.attrs().get("sample_rate") {
        Some(dasrust::Value::Float(rate)) => *rate,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_drifting_clock_keeps_the_rate_its_recorder_stated() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let step = 10_000_000;
    // some minutes, whose labels the reader leaves on the rate stated, and
    // recordings long enough to have a step fitted
    for (parts, count) in [
        (20, 5_000),
        (20, 200_000),
        (-20, 200_000),
        (114, 60_000),
        (-190, 60_000),
        (0, 2_000),
    ] {
        let patch = losing(parts, START, count);
        let given = times(&patch);
        for version in [2, 3] {
            let options = Mseed::default().version(version);
            patch.write_mseed(&path, &options).unwrap();
            let raw = std::fs::read(&path).unwrap();
            let mut reader = MsReader::new(&raw[..], ParseFlags::empty());
            let mut at = 0;
            while let Some(record) = reader.next_record().unwrap() {
                assert_eq!(record.sample_rate_hz(), 100.0);
                let start = record.start_time.as_nanos();
                for k in 0..record.sample_count as usize {
                    let off = (start + k as i64 * step).abs_diff(given[at + k]);
                    assert!(off <= step as u64 / 5, "{off} ns at {}", at + k);
                }
                at += record.sample_count as usize;
            }
            assert_eq!(at, count);
            // where the step is fitted again, however often it is written
            let fitted = parts.unsigned_abs() as usize * count > 200_000;
            let most = if fitted { step / 1000 } else { step / 5 };
            let mut back = lone(&path);
            for _ in 0..3 {
                assert_eq!(stated(&back), 100.0);
                assert_eq!(values::<i32>(&back), values::<i32>(&patch));
                assert!(apart(&times(&back), &given) <= most as u64);
                back.write_mseed(&path, &options).unwrap();
                back = lone(&path);
            }
        }
    }
    // a file is hardly larger than that of a clock that kept its rate, of
    // samples that vary little, whose records hold the most
    let quiet: Vec<i32> = walk(200_000).iter().map(|x| x % 5).collect();
    for version in [2, 3] {
        let [drifted, kept] = [114, 0].map(|parts| {
            let step = hz(100) * Ratio::new(1_000_000 + parts, 1_000_000);
            let patch = stating(trace(quiet.clone(), A, START, step), 100.0);
            let options = Mseed::default().version(version);
            patch.write_mseed(&path, &options).unwrap();
            std::fs::metadata(&path).unwrap().len()
        });
        assert!(drifted < kept * 11 / 10, "{drifted} and {kept} bytes");
    }
    // a rate that is not that of the labels, or far from any clock's
    for rate in [100.2, 100.03, 50.0, f64::NAN] {
        let patch = stating(losing(20, START, 1_000), rate);
        patch
            .write_mseed(&path, &Mseed::default().version(3))
            .unwrap();
        assert!((stated(&lone(&path)) - 99.998).abs() < 1e-5);
    }
    // clocks that kept the rate stated, one in single precision
    let single = Ratio::new(100_000_000_000, 9_998);
    for (rate, step) in [
        (1.0 / 3.0, Ratio::new(3_000_000_000, 1)),
        (f64::from(99.98f32), single),
    ] {
        let patch = stating(trace(walk(100_000), A, START, step), rate);
        patch
            .write_mseed(&path, &Mseed::default().version(3))
            .unwrap();
        assert_eq!(times(&lone(&path)), times(&patch));
    }
}

#[cfg(feature = "spool")]
#[test]
fn neighbours_that_drift_apart_are_not_joined() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let count = 200_000;
    let first = losing(20, START, count);
    let ends = |patch: &Patch, step: i64| times(patch).last().unwrap() + step;
    let second = losing(60, ends(&first, 10_000_200), count);
    let members = [&first, &second];
    for order in [[0, 1], [1, 0]] {
        for version in [2, 3] {
            let spool = dasrust::Spool::new(order.map(|k| members[k].clone())).unwrap();
            let options = Mseed::default().version(version).record_length(512);
            spool.write_mseed(&path, &options).unwrap();
            let mut back = read(&path).unwrap();
            back.sort_by_key(|p| times(p)[0]);
            assert_eq!(back.len(), 2);
            for (back, given) in std::iter::zip(&back, members) {
                let most = if version == 2 { 2_100_000 } else { 100_000 };
                assert!(apart(&times(back), &times(given)) <= most);
            }
            assert!(back.iter().any(|p| stated(p) == 100.0));
        }
    }
    // the pieces of one recording are one again, at the rate stated, though
    // the last is too short to have a step fitted alone
    let pieces = [0..5_000, 5_000..199_000, 199_000..count].map(|part| {
        let part = Samples::Range(Some(part.start as i64), Some(part.end as i64));
        first.iselect(&[("time", part)]).unwrap()
    });
    let spool = dasrust::Spool::new(pieces).unwrap();
    spool.write_mseed(&path, &Mseed::default()).unwrap();
    let back = lone(&path);
    assert_eq!(stated(&back), 100.0);
    assert!(apart(&times(&back), &times(&first)) <= 10_000);
}

#[cfg(feature = "spool")]
#[test]
fn members_of_one_recorder_are_read_back_alike_in_any_order() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let count = 200_000;
    let drifted = losing(20, START, count);
    // a clock set right where the other ends, which cannot state another rate
    let ends = times(&drifted).last().unwrap() + 10_000_200;
    let kept = losing(0, ends, count);
    // a recording and its end, which alone has no step fitted, of samples
    // that all fit one record
    let step = hz(100) * Ratio::new(1_000_020, 1_000_000);
    let flat = stating(trace(vec![7i32; count], A, START, step), 100.0);
    let part = |from, to| {
        let part = Samples::Range(Some(from), Some(to));
        flat.iselect(&[("time", part)]).unwrap()
    };
    // the rate of labels, which one of the first states, is of seven digits in
    // version 2
    let pieces = [part(0, 199_000), part(199_000, count as i64)];
    for (members, version, most) in [
        (&[drifted.clone(), kept.clone()], 2, 200_000),
        (&[drifted, kept], 3, 1_000),
        (&pieces, 2, 1_000),
        (&pieces, 3, 1_000),
    ] {
        let given = members.each_ref().map(times).concat();
        let [there, back] = [[0, 1], [1, 0]].map(|order| {
            let spool = dasrust::Spool::new(order.map(|k| members[k].clone())).unwrap();
            let options = Mseed::default().version(version).record_length(4096);
            spool.write_mseed(&path, &options).unwrap();
            let mut read = read(&path).unwrap();
            read.sort_by_key(|p| times(p)[0]);
            read.iter().flat_map(times).collect::<Vec<i64>>()
        });
        assert_eq!(there, back);
        let off = apart(&there, &given);
        assert!(off <= most, "{off} ns off in version {version}");
    }
}

#[cfg(feature = "spool")]
#[test]
fn members_of_a_rounded_rate_keep_their_place_joined() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let write = |members: [Patch; 2]| {
        let spool = dasrust::Spool::new(members).unwrap();
        (spool.write_mseed(&path, &Mseed::default().round_times(true))).unwrap();
    };
    // by the rounded rate half a step or more off at their last samples, and
    // within it by the step the reader takes to the end: two members in no
    // order, and one sample that is six milliseconds early
    let early = trace(vec![0i32], A, START - 6_000_000, hz(100));
    for members in [
        [fast(0, 300_000), fast(300_000, 300_000)],
        [early, fast(0, 300_000)],
    ] {
        let given = members.each_ref().map(times).concat();
        let [first, second] = members;
        write([second, first]);
        let off = std::iter::zip(times(&lone(&path)), given).map(|(a, b)| a.abs_diff(b));
        assert!(off.max().unwrap() <= 5_000_000);
    }
    write([fast(0, 200_000), fast(200_000, 200_000)]);
    // ten samples missing: not joined
    write([fast(0, 300_000), fast(300_010, 300_000)]);
    assert_eq!(read(&path).unwrap().len(), 2);
}

#[cfg(feature = "spool")]
#[test]
fn patches_read_back_as_one_are_on_one_grid() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let write = |off: i64, options: &Mseed| {
        let ends = START + 3 * SECOND + off;
        let first = traces(walk(300), &[A], START, hz(100));
        let next = traces(walk(200), &[A], ends, hz(100));
        let spool = dasrust::Spool::new([first, next]).unwrap();
        spool.write_mseed(&path, options)
    };
    let shapes = || -> Vec<usize> {
        let patches = read(&path).unwrap();
        patches.iter().map(|p| p.shape()[1]).collect()
    };
    let exact = Mseed::default();
    write(0, &exact).unwrap();
    assert_eq!(shapes(), [500]);
    // four of the ten milliseconds of a step
    let refused = why(write(4_000_000, &exact));
    assert!(
        refused.contains(
            "FDSN:XX_STA_00_H_H_Z: its samples from 2024-01-02 03:04:05.500000 on and others of \
             the source within half a step of them would be read back in one patch, -2392000 ns \
             off their times; round_times takes up to half a step, or write the patches to files \
             of their own"
        ),
        "{refused}"
    );
    // a hundredth of a step, in either version
    for version in [2, 3] {
        let options = exact.clone().version(version);
        for off in [2_000, -100_000] {
            write(off, &options).unwrap();
            assert_eq!(shapes(), [500]);
        }
        let refused = why(write(101_000, &options));
        assert!(refused.contains(", 101000 ns off their times"), "{refused}");
    }
    write(4_000_000, &exact.clone().round_times(true)).unwrap();
    assert_eq!(shapes(), [500]);
    // samples two microseconds apart, the second 1.5 late: judged by its
    // time, not by the microsecond it is written at
    let single = |ns: i64| trace(vec![1i32], A, START + ns, Ratio::from(2_000));
    let spool = dasrust::Spool::new([0, 3_499, 4_000].map(single)).unwrap();
    let refused = why(spool.write_mseed(&path, &exact));
    assert!(refused.contains(", 1499 ns off their times"), "{refused}");
    // members further apart than an i64 counts in nanoseconds
    let long = Ratio::from(1_000_000_000_000_000_000);
    let first = trace(vec![1i32; 10], A, -5_000_000_000_000_000_000, long);
    let next = trace(vec![2i32], A, 5_000_000_000_000_000_000, long);
    let spool = dasrust::Spool::new([first, next]).unwrap();
    spool.write_mseed(&path, &exact.clone().version(3)).unwrap();
    assert_eq!(shapes(), [11]);
    // a gap, and an overlap
    for off in [6_000_000, -6_000_000] {
        write(off, &exact).unwrap();
        assert_eq!(shapes(), [300, 200]);
    }
}

#[test]
fn integers_go_to_32_bits_where_they_fit() {
    let dir = Dir::new();
    let path = dir.file("out.mseed");
    let wide: Vec<i64> = walk(500).iter().map(|&x| x.into()).collect();
    let patch = trace(wide, A, START, hz(100));
    patch.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(values::<i32>(&lone(&path)), walk(500));
    let small = trace(vec![0u8, 255, 3], A, START, hz(100));
    small.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(values::<i32>(&lone(&path)), [0, 255, 3]);
    let past = trace(vec![1u32, 3_000_000_000], A, START, hz(100));
    let refused = why(past.write_mseed(&path, &Mseed::default()));
    let said = "its sample 1 is 3000000000, past the 32-bit integers miniSEED holds; float64, ";
    assert!(refused.contains(said), "{refused}");
    let wider = trace(vec![(1i64 << 53) + 1], A, START, hz(100));
    let refused = why(wider.write_mseed(&path, &Mseed::default()));
    assert!(
        refused.ends_with("holds, and past those of float64"),
        "{refused}"
    );
}

#[test]
fn differences_past_steim_two_are_written_as_integers() {
    // 2^29 is past 30 bits, as is a difference that wraps around i32
    for samples in [vec![0, 1 << 29, 5], vec![i32::MAX, i32::MIN, 0]] {
        let patch = trace(samples.clone(), A, START, hz(100));
        let dir = Dir::new();
        let path = dir.file("out.mseed");
        patch.write_mseed(&path, &Mseed::default()).unwrap();
        let back = lone(&path);
        assert_eq!(values::<i32>(&back), samples);
        assert_eq!(encoding(&path), 3);
        let steim = Mseed::default().encoding(MseedEncoding::Steim2);
        assert!(
            why(patch.write_mseed(&path, &steim))
                .contains("past the 30 bits of Steim2; the encoding Int32 holds it")
        );
    }
    let edge = trace(vec![0, (1 << 29) - 1, -1], A, START, hz(100));
    for (asked, code) in [
        (MseedEncoding::Auto, 11),
        (MseedEncoding::Steim1, 10),
        (MseedEncoding::Int32, 3),
    ] {
        for version in [2, 3] {
            let dir = Dir::new();
            let path = dir.file("out.mseed");
            let options = Mseed::default().version(version).encoding(asked);
            edge.write_mseed(&path, &options).unwrap();
            assert_eq!(values::<i32>(&lone(&path)), [0, (1 << 29) - 1, -1]);
            assert_eq!(encoding(&path), code);
        }
    }
}

/// The encoding a file's first record states: in its header in version 3, in
/// its blockette 1000, the first, in version 2.
fn encoding(path: &Path) -> u8 {
    let raw = std::fs::read(path).unwrap();
    match raw.starts_with(b"MS") {
        true => raw[15],
        false => raw[52],
    }
}

#[test]
fn a_channel_of_up_to_three_characters_is_read_back() {
    let dir = Dir::new();
    for (channel, sid) in [
        ("Z", "FDSN:XX_STA_00_Z__"),
        ("HZ", "FDSN:XX_STA_00_H_Z_"),
        ("HHZ", "FDSN:XX_STA_00_H_H_Z"),
        ("", "FDSN:XX_STA_00___"),
    ] {
        for version in [2, 3] {
            let options = Mseed::default().version(version);
            let patch = traces(walk(700), &[["XX", "STA", "00", channel]], START, hz(100));
            let path = dir.file("one.mseed");
            patch.write_mseed(&path, &options).unwrap();
            let raw = std::fs::read(&path).unwrap();
            if version == 2 {
                assert_eq!(&raw[8..20], format!("STA  00{channel:<3}XX").as_bytes());
            }
            let back = &read(&path).unwrap()[0];
            assert_eq!(text(back, "channel"), [channel]);
            assert_eq!(text(back, "source_id"), [sid]);
            assert_eq!(text(back, "seed_id"), [format!("XX.STA.00.{channel}")]);
            assert_eq!(values::<i32>(back), walk(700));
            // and written as it was read
            let mut again = vec![];
            back.write_mseed_to(&mut again, &options).unwrap();
            assert_eq!(again, raw);
            // and as SAC, whose reader spells an id of its own
            let path = dir.file("one.sac");
            let floats = back.with_data(
                Data::from_vec(
                    walk(700).into_iter().map(|v| v as f32).collect(),
                    vec![1, 700],
                )
                .unwrap(),
            );
            floats.unwrap().write_sac(&path, &Sac::default()).unwrap();
            let sac = &read(&path).unwrap()[0];
            assert_eq!(text(sac, "channel"), [channel]);
        }
    }
}

#[test]
fn codes_not_read_back_are_refused() {
    let write = |codes: Nslc, version| {
        let patch = trace(vec![1i32, 2], codes, START, hz(100));
        patch.write_mseed_to(&mut vec![], &Mseed::default().version(version))
    };
    for (codes, version, said) in [
        (
            ["XX", "LONGER", "00", "HHZ"],
            2,
            "version 2 holds 5 characters of station, not \"LONGER\"; version 3 holds it",
        ),
        (
            ["XX", "STA", "00", "HH_SS_FF"],
            2,
            "version 2 holds 3 characters of channel, not \"HH_SS_FF\"",
        ),
        (
            ["XX", "STA", "00", "H:"],
            3,
            "channel \"H:\" is neither up to three characters other than _ and :, nor",
        ),
        (["XX", "STA", "00", "H_Z"], 3, "channel \"H_Z\" is neither"),
        (
            ["XX", "S_A", "00", "HHZ"],
            3,
            "its station \"S_A\" holds an",
        ),
        (
            ["XX", "STA", "0:", "HHZ"],
            3,
            "its location \"0:\" holds an",
        ),
        (["XX", "S A", "00", "HHZ"], 3, "not plain ASCII"),
        (["XX", "STÉ", "00", "HHZ"], 2, "not plain ASCII"),
        (
            ["XX", "ASTATIONOFSEVENTEEN", "00", "HHZ"],
            3,
            "its station \"ASTATIONOFSEVENTEEN\" would be read back as \"ASTATIONOFSEVEN\"",
        ),
    ] {
        let refused = why(write(codes, version));
        assert!(refused.contains(said), "{refused}");
    }
    // a network and a station may be blank, as a file's often are
    write(["", "", "", "HHZ"], 2).unwrap();
    let twice = traces(vec![1i32, 2], &[A, A], START, hz(100));
    assert_eq!(
        why(twice.write_mseed_to(&mut vec![], &Mseed::default())),
        "traces 0 and 1 are both FDSN:XX_STA_00_H_H_Z"
    );
    // two ids whose codes joined by dots are alike are told apart
    let dotted = [["A", "STA", ".B", "HHZ"], ["A.", "STB", "B", "HHZ"]];
    let dotted = traces(vec![1i32, 2], &dotted, START, hz(100));
    (dotted.write_mseed_to(&mut vec![], &Mseed::default())).unwrap();
    let mut attrs = trace(vec![1i32], A, START, hz(1)).attrs().clone();
    attrs.insert("source_id", "FDSN:XX_OTHER_00_H_H_Z");
    let patch = trace(vec![1i32], A, START, hz(1));
    let patch = Patch::new(patch.data().clone(), patch.coords().clone(), attrs).unwrap();
    assert_eq!(
        why(patch.write_mseed_to(&mut vec![], &Mseed::default())),
        "trace 0: its station \"STA\" would be read back as \"OTHER\" from the source id \
         \"FDSN:XX_OTHER_00_H_H_Z\"; change the source_id with the codes, or drop it"
    );
}

#[test]
fn patches_that_are_no_traces_are_refused() {
    let distance = || range(0i64, 1, 2, None).unwrap();
    let time = || exact_time(START, hz(100), 2).unwrap();
    let grid = || Data::from_vec(vec![1i32, 2, 3, 4], vec![2, 2]).unwrap();
    let coords = vec![("distance", None, distance()), ("time", None, time())];
    let coords = manager(&["distance", "time"], coords).unwrap();
    let das = Patch::new(grid(), coords, Attrs::new()).unwrap();
    let default = Mseed::default();
    assert_eq!(
        why(das.write_mseed_to(&mut vec![], &default)),
        "its dimensions are (distance, time), where traces have time, or seed_id and time"
    );
    let coords = manager(&["time"], vec![("time", None, distance())]).unwrap();
    let data = Data::from_vec(vec![1i32, 2], vec![2]).unwrap();
    let numbers = Patch::new(data, coords, Attrs::new()).unwrap();
    assert!(why(numbers.write_mseed_to(&mut vec![], &default)).contains("its time holds int64"),);
    let back = traces(vec![1i32, 2], &[A], START, -hz(100));
    assert!(why(back.write_mseed_to(&mut vec![], &default)).contains("does not run forward"));
    // labels cut to the millisecond, off the grid of 3 Hz they came of
    let unit = TimeTy {
        delta: false,
        unit: TimeUnit::Ms,
        ..TimeTy::ns(false)
    };
    let ms = Column::times(vec![0, 333, 666, 1000, 1333, 1666], unit);
    let cut = timed(
        vec![1i32; 6],
        &[A],
        build::labelled(&ms, None, 256).unwrap(),
    );
    assert!(
        why(cut.write_mseed_to(&mut vec![], &default)).contains("its time is not evenly sampled"),
    );
    let none = traces(Vec::<i32>::new(), &[A], START, hz(100));
    assert!(why(none.write_mseed_to(&mut vec![], &default)).contains("holds no samples"));
    for (options, said) in [
        (Mseed::default().version(4), "no version 4"),
        (Mseed::default().record_length(1000), "not a power of two"),
        (Mseed::default().record_length(64), "not from 256 to 131072"),
        (
            Mseed::default().publication_version(9),
            "version 2 has no quality for its publication version 9",
        ),
    ] {
        let patch = trace(vec![1i32, 2], A, START, hz(100));
        let refused = why(patch.write_mseed_to(&mut vec![], &options));
        assert!(refused.contains(said), "{refused}");
    }
}

#[test]
fn a_refused_write_leaves_the_file_there() {
    let dir = Dir::new();
    let path = dir.file("kept.mseed");
    std::fs::write(&path, b"kept").unwrap();
    // refused at its second trace, after the first is written
    let codes = [A, ["XX", "STB", "00", "HHZ"]];
    let samples: Vec<i64> = vec![1, 2, 3, 1 << 40];
    let patch = traces(samples, &codes, START, hz(100));
    assert!(why(patch.write_mseed(&path, &Mseed::default())).starts_with("trace 1, "));
    assert_eq!(std::fs::read(&path).unwrap(), b"kept");
    assert_eq!(dir.names(), ["kept.mseed"]);
    let patch = trace(vec![1i32, 2], A, START, hz(100));
    patch.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(values::<i32>(&lone(&path)), [1, 2]);
    // a folder is no file to write over, and none is made
    assert!(matches!(
        patch.write_mseed(&dir.0, &Mseed::default()),
        Err(Error::Io(_))
    ));
    let missing = dir.file("none").join("out.mseed");
    let error = patch.write_mseed(&missing, &Mseed::default()).unwrap_err();
    assert!(error.to_string().contains("out.mseed"), "{error}");
}

#[cfg(unix)]
#[test]
fn links_and_permissions_stay() {
    use std::fs::{metadata, read_link, set_permissions};
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = Dir::new();
    let patch = trace(vec![1.0f32, 2.0], A, START, hz(100));
    // one link to a file there, one to none yet
    let (there, link) = (dir.file("there"), dir.file("link"));
    std::fs::write(&there, b"old").unwrap();
    set_permissions(&there, PermissionsExt::from_mode(0o600)).unwrap();
    symlink("there", &link).unwrap();
    patch.write_sac(&link, &Sac::default()).unwrap();
    assert_eq!(
        metadata(&there).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let (absent, dangling) = (dir.file("absent"), dir.file("dangling"));
    symlink("absent", &dangling).unwrap();
    patch.write_sac(&dangling, &Sac::default()).unwrap();
    for (link, to) in [(&link, &there), (&dangling, &absent)] {
        assert!(read_link(link).is_ok());
        assert_eq!(values::<f32>(&lone(to)), [1.0, 2.0]);
    }
    // a file kept from writes is not replaced
    set_permissions(&there, PermissionsExt::from_mode(0o400)).unwrap();
    let error = patch.write_sac(&there, &Sac::default()).unwrap_err();
    assert!(error.to_string().contains("read-only"), "{error}");
    assert_eq!(dir.names(), ["absent", "dangling", "link", "there"]);
    // two traces' files that are one
    let both = Dir::new();
    for name in ["XX.STA.00.HHZ.sac", "XX.STB.00.HHZ.sac"] {
        symlink("one", both.file(name)).unwrap();
    }
    let patch = traces(vec![1.0f32, 2.0, 3.0, 4.0], &[A, B], START, hz(100));
    let Err(Error::Unwritable { why, .. }) = patch.write_sac_files(&both.0, &Sac::default()) else {
        panic!("written");
    };
    assert_eq!(why, "trace 1: its file is a link to that of trace 0");
    assert!(!both.file("one").exists());
}

#[test]
fn a_file_is_kept_whatever_its_name() {
    let dir = Dir::new();
    let patch = trace(vec![1.0f32, 2.0], A, START, hz(100));
    for n in 0..100 {
        // the names files are written under before they are in place
        patch
            .write_sac(dir.file(&format!(".dasrust-{n}.tmp")), &Sac::default())
            .unwrap();
    }
    assert_eq!(dir.names().len(), 100);
}

#[test]
fn a_lazy_patch_is_written_over_its_own_file() {
    let dir = Dir::new();
    let path = dir.file("own.mseed");
    let patch = traces(walk(5_000), &[A], START, hz(100));
    patch.write_mseed(&path, &Mseed::default()).unwrap();
    let lazy = lone(&path);
    lazy.write_mseed(&path, &Mseed::default().version(3))
        .unwrap();
    assert!(!lazy.is_loaded());
    assert_eq!(values::<i32>(&lone(&path)), walk(5_000));
}

#[cfg(feature = "spool")]
#[test]
fn a_spool_is_written_to_one_file() {
    use dasrust::Spool;
    let ms = 10_000_000;
    let later = |start, codes| traces(walk(700), &[codes], start, hz(100));
    let spool = Spool::new([
        later(START, A),
        later(START + 700 * ms, A),
        later(START + 2_000 * ms, A),
        later(START, B),
        trace(vec![0.5f32; 10], ["YY", "C", "", "BHE"], START, hz(20)),
    ])
    .unwrap();
    let dir = Dir::new();
    let path = dir.file("spool.mseed");
    spool.write_mseed(&path, &Mseed::default()).unwrap();
    let mut back: Vec<(Vec<String>, i64, usize)> = (read(&path).unwrap().iter())
        .map(|p| (text(p, "station"), times(p)[0], p.shape()[1]))
        .collect();
    back.sort();
    let touching = (read(&path).unwrap().into_iter()).find(|p| p.shape()[1] == 1400);
    let joined = touching.unwrap();
    assert_eq!(values::<i32>(&joined), [walk(700), walk(700)].concat());
    let grid = traces(walk(1400), &[A], START, hz(100));
    assert_eq!(times(&joined), times(&grid));
    // the two that touch are one stretch
    let sta = |s: &str| vec![s.to_string()];
    assert_eq!(
        back,
        [
            (sta("C"), START, 10),
            (sta("STA"), START, 1400),
            (sta("STA"), START + 2_000 * ms, 700),
            (sta("STB"), START, 700),
        ]
    );
    let none = Spool::new([]).unwrap();
    let refused = why(none.write_mseed(&path, &Mseed::default()));
    assert_eq!(refused, "the spool has no members");
    let long = later(START, ["XX", "STATION", "00", "HHZ"]);
    let bad = Spool::new([later(START, A), long]).unwrap();
    let refused = why(bad.write_mseed(&path, &Mseed::default()));
    assert!(refused.starts_with("member 1: trace 0: "), "{refused}");
    assert_eq!(read(&path).unwrap().len(), 4);
    // a rate of 3.3333333333333335 Hz, as a double, is 10/3 Hz joined too
    let slow = |start, count| trace(walk(count), A, start, Ratio::from(300_000_000));
    let members = [slow(START, 1_000), slow(START + 300 * SECOND, 1_000)];
    let joined = Spool::new(members).unwrap();
    joined.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(times(&lone(&path)), times(&slow(START, 2_000)));
}

#[cfg(feature = "index")]
#[test]
fn a_member_whose_file_changed_is_not_passed_over() {
    use dasrust::{Kind, Range, Spool};
    let dir = Dir::new();
    for (name, codes) in [("a.mseed", A), ("b.mseed", B)] {
        let patch = trace(walk(50), codes, START, hz(100));
        patch
            .write_mseed(dir.file(name), &Mseed::default())
            .unwrap();
    }
    let out = Dir::new();
    let path = out.file("out.mseed");
    let spool = Spool::open(&dir.0).unwrap();
    spool.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(text(&lone(&path), "station"), ["STA", "STB"]);
    // a selection of some members writes those
    let picked = Range::times(START, START + SECOND / 10).into();
    let picked = spool.select(&[("time", picked)]).unwrap();
    picked.write_mseed(&path, &Mseed::default()).unwrap();
    assert_eq!(lone(&path).shape(), [2, 11]);
    // two patches now, under other keys than the one indexed
    let other = ["ZZ", "STB", "00", "HHN"];
    let apart = traces(vec![1i32, 2, 3, 4], &[B, other], START, hz(50));
    apart
        .write_mseed(dir.file("b.mseed"), &Mseed::default())
        .unwrap();
    let error = spool.write_mseed(&path, &Mseed::default()).unwrap_err();
    assert_eq!(error.kind(), Some(Kind::Patch), "{error}");
    let error = error.to_string();
    assert!(error.contains("b.mseed changed after"), "{error}");
    assert!(error.contains("`update()`"), "{error}");
    assert_eq!(lone(&path).shape(), [2, 11]);
}

#[test]
fn sac_gives_back_samples_times_and_codes() {
    let samples: Vec<f32> = walk(3_000).iter().map(|&x| x as f32 * 0.1).collect();
    let dir = Dir::new();
    for version in [6, 7] {
        for (rate, start) in [
            (100, START),
            (128, START + 123_456_789),
            (1000, -5 * SECOND - 1),
        ] {
            let patch = traces(samples.clone(), &[A], start, hz(rate));
            let path = dir.file("out.sac");
            let options = Sac::default().version(version);
            patch.write_sac(&path, &options).unwrap();
            let back = lone(&path);
            assert_eq!(values::<f32>(&back), samples);
            assert_eq!(times(&back), times(&patch));
            assert_eq!(text(&back, "source_id"), ["FDSN:XX_STA_00_H_H_Z"]);
            assert_eq!(text(&back, "location"), ["00"]);
        }
    }
    // times from a reference unknown, and no codes
    let time = range(0i64, 1, 4, None).unwrap();
    let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
    let data = Data::from_vec(vec![0.5f32; 4], vec![4]).unwrap();
    let numbers = Patch::new(data, coords, Attrs::new()).unwrap();
    assert!(why(numbers.write_sac_to(&mut vec![], &Sac::default())).contains("not times"));
    let bare = trace(vec![1.0f32, 2.0], ["", "", "", ""], START, hz(10));
    let path = dir.file("bare.sac");
    bare.write_sac(&path, &Sac::default()).unwrap();
    assert_eq!(text(&lone(&path), "station"), [""]);
}

#[test]
fn a_step_float32_does_not_hold_goes_to_version_seven() {
    // 5 parts in 10^8 off: a hundredth of a step after 200,000 samples
    let patch = |count: usize| trace(vec![0.5f32; count], A, START, hz(30));
    let dir = Dir::new();
    let path = dir.file("out.sac");
    let off = |patch: &Patch| apart(&times(&lone(&path)), &times(patch));
    let (short, long) = (patch(50), patch(300_000));
    short.write_sac(&path, &Sac::default()).unwrap();
    assert!(off(&short) < 100);
    assert_eq!(
        why(long.write_sac(&path, &Sac::default())),
        "trace 0, XX.STA.00.HHZ: its step of 0.03333333333333333 s would be read back as \
         0.033333335 s; version 7 holds it in double precision, or round_times rounds it"
    );
    long.write_sac(&path, &Sac::default().version(7)).unwrap();
    assert_eq!(off(&long), 0);
    long.write_sac(&path, &Sac::default().round_times(true))
        .unwrap();
    assert!((333_333..16_666_666).contains(&off(&long)));
}

#[test]
fn a_begin_time_float32_moves_goes_to_version_seven() {
    let relative = |start: i64, step: i64, count: usize| {
        let step = build::Step::Frac(Frac::new(step.into(), SECOND.into()));
        let time = build::sampled(Num::ns(start, true), step, count, None).unwrap();
        let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
        let data = Data::from_vec(vec![0.5f32; count], vec![count]).unwrap();
        Patch::new(data, coords, Attrs::new()).unwrap()
    };
    let dir = Dir::new();
    let path = dir.file("out.sac");
    let (milli, v7) = (SECOND / 1000, Sac::default().version(7));
    let late = relative(86_400 * SECOND + 10 * milli, milli, 100);
    for options in [Sac::default(), Sac::default().round_times(true)] {
        assert_eq!(
            why(late.write_sac(&path, &options)),
            "trace 0: its first sample is 86400.01 s from its reference, 86400.0078125 s as \
             single precision holds it, more than half a step off; version 7 holds it"
        );
    }
    late.write_sac(&path, &v7).unwrap();
    assert_eq!(times(&lone(&path)), times(&late));
    let undefined = relative(-12_345 * SECOND, 10 * milli, 100);
    let refused = why(undefined.write_sac(&path, &v7));
    assert!(
        refused.contains("SAC's mark for a time not known"),
        "{refused}"
    );
}

#[test]
fn sac_takes_a_source_id_its_codes_make() {
    let written = |channel: &str, id: &str| {
        let patch = trace(vec![0f32; 4], ["XX", "STA", "00", channel], START, hz(100));
        let patch = patch.update_attrs([("source_id", id)]).unwrap();
        patch.write_sac_to(&mut vec![], &Sac::default())
    };
    // as SAC's reader spells it, and miniSEED's
    written("HHZ", "FDSN:XX_STA_00_H_H_Z").unwrap();
    written("HZ", "FDSN:XX_STA_00_HZ").unwrap();
    written("HZ", "FDSN:XX_STA_00_H_Z_").unwrap();
    // another of the same codes
    for (channel, id) in [
        ("HHZ", "FDSN:custom:XX_STA_00_H_H_Z"),
        ("HZ", "FDSN:custom:XX_STA_00_H_Z_"),
    ] {
        let refused = why(written(channel, id));
        assert!(refused.contains("SAC holds the codes alone"), "{refused}");
    }
}

#[test]
fn sac_takes_counts_float32_holds() {
    let dir = Dir::new();
    let path = dir.file("out.sac");
    let counts = [0, -(1 << 24), 1 << 24, 1 << 25];
    let patch = trace(counts.to_vec(), A, START, hz(100));
    patch.write_sac(&path, &Sac::default()).unwrap();
    assert_eq!(values::<f32>(&lone(&path)), counts.map(|x| x as f32));
    let past = trace(vec![1, (1 << 24) + 1], A, START, hz(100));
    let refused = why(past.write_sac(&path, &Sac::default()));
    assert!(
        refused.contains("its sample 1 is 16777217, which float32, SAC's type, does not hold"),
        "{refused}"
    );
    let largest = trace(vec![i64::MAX], A, START, hz(100));
    assert!(why(largest.write_sac(&path, &Sac::default())).contains("round_samples"));
    let round = Sac::default().round_samples(true);
    past.write_sac(&path, &round).unwrap();
    assert_eq!(values::<f32>(&lone(&path)), [1.0, 16_777_216.0]);
    let doubles = trace(vec![0.1f64, f64::NAN], A, START, hz(100));
    let refused = why(doubles.write_sac(&path, &Sac::default()));
    assert!(refused.contains("its samples are float64, and SAC holds float32; round_samples"));
    doubles.write_sac(&path, &round).unwrap();
    let back = values::<f32>(&lone(&path));
    assert!(back[0] == 0.1 && back[1].is_nan());
    let huge = trace(vec![0.0, 1e300], A, START, hz(100));
    assert!(why(huge.write_sac(&path, &round)).contains("its sample 1 is 1e300, past"));
}

#[test]
fn each_trace_has_a_sac_file() {
    let patch = traces(vec![1.0f32, 2.0, 3.0, 4.0], &[A, B], START, hz(100));
    let refused = why(patch.write_sac_to(&mut vec![], &Sac::default()));
    assert!(refused.contains("it holds 2 traces"), "{refused}");
    let dir = Dir::new();
    let paths = patch.write_sac_files(&dir.0, &Sac::default()).unwrap();
    assert_eq!(dir.names(), ["XX.STA.00.HHZ.sac", "XX.STB.00.HHZ.sac"]);
    assert_eq!(
        paths,
        [dir.file("XX.STA.00.HHZ.sac"), dir.file("XX.STB.00.HHZ.sac")]
    );
    assert_eq!(values::<f32>(&lone(&paths[1])), [3.0, 4.0]);
    let other = Dir::new();
    for (codes, said) in [
        ([A, A], "its file would be that of trace 0"),
        ([A, ["XX", "../STA", "", "HHZ"]], "cannot name a file"),
        ([A, ["nul", "STA", "00", "HHZ"]], "cannot name a file"),
        ([A, ["COM1", "STA", "00", "HHZ"]], "cannot name a file"),
        ([A, ["", "", "", ""]], "no code names its file"),
        (
            [A, ["XX", "NINECHARS", "", "HHZ"]],
            "up to 8 ASCII characters",
        ),
    ] {
        let patch = traces(vec![1.0f32, 2.0, 3.0, 4.0], &codes, START, hz(100));
        let Err(Error::Unwritable { why, .. }) = patch.write_sac_files(&other.0, &Sac::default())
        else {
            panic!("{codes:?} written");
        };
        assert!(why.starts_with("trace 1: ") && why.contains(said), "{why}");
    }
    assert!(other.names().is_empty());
}

/// SplitMix64: seeded, so every failure names its case.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn one<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

/// A patch of any step, start and length, and samples of any size.
fn any(rng: &mut Rng) -> Patch {
    let steps = [
        hz(100),
        hz(128),
        hz(30),
        hz(1),
        hz(8192),
        Ratio::from(1),
        Ratio::from(300_000_000),
        Ratio::from(10 * SECOND as i128),
        Ratio::new(1_000_000_000_000, 24_390),
        Ratio::new(
            1 + rng.below(1 << 40) as i128,
            1 + rng.below(1 << 20) as i128,
        ),
    ];
    let starts = [
        0,
        START,
        START + 1_000,
        START + 500,
        -1,
        i64::MAX / 2,
        i64::MIN / 2,
    ];
    let (step, start) = (rng.one(&steps), rng.one(&starts) + rng.below(3) as i64);
    let count = 1 + rng.below(2_000);
    let bits = rng.one(&[1, 8, 20, 29, 31]);
    let samples = (0..count)
        .map(|_| (rng.next() as i32) >> (31 - bits))
        .collect();
    let codes = rng.one(&[A, B, ["N", "X", "", "BH1"], ["N", "S", "--", "ABC"]]);
    let patch = trace(samples, codes, start, step);
    // a window of it, whose first label may be past its grid's point
    let from = rng.below(count.min(9));
    let window = Samples::Range(Some(from as i64), None);
    patch.iselect(&[("time", window)]).unwrap()
}

/// How far apart times are, at the most.
fn apart(read: &[i64], given: &[i64]) -> u64 {
    assert_eq!(read.len(), given.len());
    let each = read.iter().zip(given).map(|(a, b)| a.abs_diff(*b));
    each.max().unwrap()
}

#[test]
fn what_is_written_reads_back_whatever_it_is() {
    let dir = Dir::new();
    let path = dir.file("any");
    let mut written = [[0; 2]; 2];
    for seed in 0..400 {
        let mut rng = Rng(seed);
        let patch = any(&mut rng);
        let (ints, given) = (values::<i32>(&patch), times(&patch));
        let Ok(Some(Label::Duration(step))) = patch.coordinate("time").unwrap().step() else {
            panic!("no step");
        };
        let step = step as u64;
        // what a sample may be off as its record states it, or as SAC does
        let hundredth = (step / 100).max(1_000) + 2;
        for round in [false, true] {
            let version = rng.one(&[2, 3]);
            let options = Mseed::default()
                .version(version)
                .record_length(rng.one(&[256, 512, 4096, 65_536]))
                .round_times(round);
            // version 2 is read by the rate stated within a fifth of a step
            let most = match version {
                2 => step / 5 + hundredth,
                _ => 1,
            };
            // a new file each time: one written over is flushed to the disk
            let _ = std::fs::remove_file(&path);
            match patch.write_mseed(&path, &options) {
                Ok(()) => {
                    written[0][usize::from(round)] += 1;
                    let back = lone(&path);
                    assert_eq!(values::<i32>(&back), ints, "seed {seed}");
                    let off = apart(&times(&back), &given);
                    assert!(off <= most, "seed {seed}: {off} ns of {step}, {options:?}");
                }
                Err(Error::Unwritable { .. }) => {}
                Err(e) => panic!("seed {seed}: {e}"),
            }
            let version = rng.one(&[6, 7]);
            let options = Sac::default()
                .version(version)
                .round_samples(true)
                .round_times(round);
            let most = match (version, round) {
                (7, _) => 1,
                (_, true) => step / 2 + 2,
                (_, false) => hundredth,
            };
            let _ = std::fs::remove_file(&path);
            match patch.write_sac(&path, &options) {
                Ok(()) => {
                    written[1][usize::from(round)] += 1;
                    let back = lone(&path);
                    let singles: Vec<f32> = ints.iter().map(|&x| x as f32).collect();
                    assert_eq!(values::<f32>(&back), singles, "seed {seed}");
                    let off = apart(&times(&back), &given);
                    assert!(off <= most, "seed {seed}: {off} ns of {step}, {options:?}");
                }
                Err(Error::Unwritable { .. }) => {}
                Err(e) => panic!("seed {seed}: {e}"),
            }
        }
    }
    // none is refused as a matter of course
    assert!(written.iter().flatten().all(|&n| n > 130), "{written:?}");
}

#[test]
fn labels_start_where_they_should() {
    // the helper's own grid, so the tests above compare what they mean to
    let patch = trace(vec![1i32, 2, 3], A, START, hz(3));
    let time = patch.coordinate("time").unwrap();
    assert_eq!(time.start().unwrap(), Some(Label::Time(START)));
    assert_eq!(times(&patch)[1], START + 333_333_333);
}
