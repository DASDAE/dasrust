//! What creating a patch and selecting from it cost, against seis's targets
//! (10 µs to create, 40 µs to select): an hour of 100 Hz float32 samples,
//! as a 1-D patch with one time coordinate and as the `(channel, time)`
//! patch the miniSEED reader makes, with its NSLC text coordinates.
//!
//! `cargo run --release -p dasrust --example cost` prints each case's best
//! and median time per call over batches of calls.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use dasrust::{
    Attrs, Coord, CoordManager, Data, Patch, Query, Range, Region, exact_time, labels, manager,
    range,
};
use num_rational::Ratio;

const SAMPLES: usize = 360_000;
const STEP_NS: i64 = 10_000_000;
const T0: i64 = 1_700_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;

const BATCHES: usize = 41;
const CALLS: usize = 500;

/// The caller's samples, shared with the patches.
struct Samples(Vec<f32>);

// SAFETY: the Vec is neither resized nor written once shared.
unsafe impl Region for Samples {
    fn start(&self) -> *const u8 {
        self.0.as_ptr().cast()
    }

    fn size(&self) -> usize {
        size_of_val(self.0.as_slice())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Microseconds per call: the best and the median batch.
fn timed<T>(mut call: impl FnMut() -> T) -> (f64, f64) {
    let mut each: Vec<f64> = (0..BATCHES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..CALLS {
                black_box(call());
            }
            start.elapsed().as_secs_f64() * 1e6 / CALLS as f64
        })
        .collect();
    each.sort_by(f64::total_cmp);
    (each[0], each[BATCHES / 2])
}

fn data(samples: &Arc<Samples>, shape: Vec<usize>) -> Data {
    let strides = vec![(SAMPLES * 4) as isize, 4][2 - shape.len()..].to_vec();
    // SAFETY: nothing writes the samples.
    unsafe { Data::in_place::<f32>(samples.clone(), 0, shape, strides) }.unwrap()
}

fn time() -> Coord {
    exact_time(T0, Ratio::from(STEP_NS as i128), SAMPLES).unwrap()
}

fn one_d(samples: &Arc<Samples>) -> Patch {
    let coords = manager(&["time"], vec![("time", None, time())]).unwrap();
    Patch::new(data(samples, vec![SAMPLES]), coords, Attrs::new()).unwrap()
}

/// The coordinates the miniSEED reader gives one trace.
fn trace_coords() -> Vec<(&'static str, Option<&'static str>, Coord)> {
    let along = |name, label: &str| (name, Some("channel"), labels(&[label]).unwrap());
    vec![
        ("channel", None, range(0i64, 1, 1, None).unwrap()),
        ("time", None, time()),
        along("source_id", "FDSN:IU_ANMO_00_B_H_Z"),
        along("network", "IU"),
        along("station", "ANMO"),
        along("location", "00"),
        along("seed_channel", "BHZ"),
    ]
}

fn trace_manager(coords: Vec<(&str, Option<&str>, Coord)>) -> CoordManager {
    manager(&["channel", "time"], coords).unwrap()
}

fn trace(samples: &Arc<Samples>) -> Patch {
    let coords = trace_manager(trace_coords());
    Patch::new(data(samples, vec![1, SAMPLES]), coords, Attrs::new()).unwrap()
}

/// Five minutes from ten minutes in.
fn five_minutes() -> [(&'static str, Query); 1] {
    let start = T0 + 10 * MINUTE;
    [("time", Range::times(start, start + 5 * MINUTE).into())]
}

fn main() {
    let samples = Arc::new(Samples(vec![0.5; SAMPLES]));
    let (flat, traced) = (one_d(&samples), trace(&samples));
    let selected = traced.select(&five_minutes()).unwrap();
    assert_eq!(selected.shape(), [1, 30_001]);
    let rows: Vec<(&str, (f64, f64), &str)> = vec![
        (
            "(a) create, 1-D, 1 coordinate",
            timed(|| one_d(&samples)),
            "10",
        ),
        (
            "(b) select 5 min, 1-D",
            timed(|| flat.select(&five_minutes()).unwrap()),
            "40",
        ),
        (
            "(c) create, (1, n), 7 coordinates",
            timed(|| trace(&samples)),
            "10",
        ),
        ("  (c1) the 7 coordinates", timed(trace_coords), ""),
        (
            "  (c2) the coordinates and their manager",
            timed(|| trace_manager(trace_coords())),
            "",
        ),
        (
            "  (c3) the data and the patch",
            timed(|| {
                let coords = traced.coords().clone();
                Patch::new(data(&samples, vec![1, SAMPLES]), coords, Attrs::new()).unwrap()
            }),
            "",
        ),
        (
            "(d) select 5 min, (1, n)",
            timed(|| traced.select(&five_minutes()).unwrap()),
            "40",
        ),
    ];
    println!("| case | best µs | median µs | target µs |");
    println!("|---|---:|---:|---:|");
    for (case, (best, median), target) in rows {
        println!("| {case} | {best:.2} | {median:.2} | {target} |");
    }
}
