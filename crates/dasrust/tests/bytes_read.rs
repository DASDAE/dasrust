//! What is read of a recording's file, as Linux counts the bytes a process
//! reads: the one test of its process.
#![cfg(all(target_os = "linux", feature = "readers"))]

use dasrust::{Backend, Samples, read};
use libmseed::{FormatVersion, NsTime, PackOptions, Record, Samples as Counts};

/// The bytes this process has read.
fn so_far() -> u64 {
    let io = std::fs::read_to_string("/proc/self/io").unwrap();
    io.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[test]
fn a_window_reads_the_records_that_hold_it_and_a_patch_its_file_once() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dasrust-bytes-read");
    std::fs::create_dir_all(&dir).unwrap();
    let count = 500_000;
    // on whole microseconds, and drifting from them
    let files = [100.0, 99.98].map(|rate| {
        let mut record = Record::new("FDSN:XX_STA_00_H_H_Z", NsTime::from_nanos(0));
        record.sample_rate = rate;
        record.samples = Some(Counts::Int32((0..count).map(|i| i * 7 % 1000).collect()));
        let options = PackOptions {
            format: Some(FormatVersion::V2),
            record_length: Some(512),
            flush: true,
            ..Default::default()
        };
        let raw = record.pack(&options).unwrap().concat();
        let path = dir.join(format!("{rate}.mseed"));
        std::fs::write(&path, &raw).unwrap();
        (rate, raw, path)
    });
    // a file changed in the last three seconds is not kept for the next read
    std::thread::sleep(std::time::Duration::from_millis(3100));
    for (rate, raw, path) in files {
        let patches = read(&path).unwrap();
        let [patch] = &patches[..] else {
            panic!("{} patches at {rate} Hz", patches.len());
        };
        assert_eq!(patch.shape(), [1, count as usize]);
        // the first load opens the file, and finds its records
        let window = |from: i64| {
            let range = Samples::Range(Some(from), Some(from + 100));
            let window = patch.iselect(&[("time", range)]).unwrap();
            let expected: Vec<i32> = (from as i32..).take(100).map(|i| i * 7 % 1000).collect();
            assert_eq!(window.view::<i32>().unwrap().as_slice().unwrap(), expected);
        };
        window(0);
        for from in [1, 250_000, 499_900] {
            let before = so_far();
            window(from);
            let read = so_far() - before;
            // two records, and the count itself
            assert!(
                read <= 2 * 512 + 512,
                "{read} of {} at {rate} Hz",
                raw.len()
            );
        }
        // the methods after the first read nothing, only what says how many
        // threads there are
        let whole = read(&path).unwrap().remove(0);
        whole.demean("time").unwrap();
        let before = so_far();
        whole.standardize("time").unwrap();
        let again = so_far() - before;
        assert!(again < 3 * 512, "{again} of {}", raw.len());
        // the parts of a part in memory read none of their records, only what
        // says how many threads there are
        let lazy = patch.set_backend(Backend::Lazy);
        let every_other = Samples::Positions((0..20_000).step_by(2).collect());
        let part = lazy.iselect(&[("time", every_other)]).unwrap();
        let window = |from: i64| {
            let range = Samples::Range(Some(from), Some(from + 100));
            part.iselect(&[("time", range)]).unwrap()
        };
        let windows = [0, 5000, 9900].map(window);
        part.load().unwrap();
        let before = so_far();
        windows.iter().for_each(|w| drop(w.load().unwrap()));
        let read = so_far() - before;
        assert!(read < 3 * 512, "{read} for windows of a part in memory");
        assert_eq!(windows[1].view::<i32>().unwrap()[[0, 1]], 10_002 * 7 % 1000);
    }
}
