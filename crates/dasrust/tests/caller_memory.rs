//! A patch over memory its caller owns, as seis holds a numpy array: read
//! in place, by the patch and by its selections, never copied.

use std::cell::UnsafeCell;
use std::sync::Arc;

use dasrust::{Attrs, Data, End, Patch, Range, Ratio, Region, exact_time, labels, manager};

/// Samples the caller owns and shares with the patch.
struct Samples(Vec<f32>);

// SAFETY: the Vec is neither resized nor written once shared, and it lives
// as long as the value.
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

const T0: i64 = 1_700_000_000_000_000_000;
const STEP: i64 = 10_000_000;

/// A `(seed_id, time)` patch of two rows of 100 Hz samples, named by NSLC
/// codes, over the caller's memory.
fn patch(samples: Arc<dyn Region>) -> Patch {
    let n = samples.size() / 8;
    let coords = manager(
        &["seed_id", "time"],
        vec![
            (
                "seed_id",
                None,
                labels(&["IU.ANMO.00.BHZ", "IU.COLA.10.BHZ"]).unwrap(),
            ),
            (
                "time",
                None,
                exact_time(T0, Ratio::from(STEP as i128), n).unwrap(),
            ),
            ("network", Some("seed_id"), labels(&["IU", "IU"]).unwrap()),
            (
                "station",
                Some("seed_id"),
                labels(&["ANMO", "COLA"]).unwrap(),
            ),
            ("location", Some("seed_id"), labels(&["00", "10"]).unwrap()),
            ("channel", Some("seed_id"), labels(&["BHZ", "BHZ"]).unwrap()),
        ],
    )
    .unwrap();
    let strides = vec![(n * 4) as isize, 4];
    // SAFETY: nothing writes the samples.
    let data = unsafe { Data::in_place::<f32>(samples, 0, vec![2, n], strides) }.unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

#[test]
fn the_patch_reads_the_callers_memory() {
    let samples = Arc::new(Samples((0..200).map(|v| v as f32).collect()));
    let at = samples.0.as_ptr();
    let patch = patch(samples);
    assert!(patch.is_loaded());
    let view = patch.view::<f32>().unwrap();
    assert_eq!(view.as_ptr(), at);
    assert_eq!(view[[1, 0]], 100.0);
}

#[test]
fn a_selection_reads_the_callers_memory() {
    let samples = Arc::new(Samples((0..200).map(|v| v as f32).collect()));
    let at = samples.0.as_ptr();
    let patch = patch(samples);
    let time = Range::times(T0 + 20 * STEP, T0 + 29 * STEP);
    let channel = Range::new(End::Int(1), End::Int(1));
    let out = patch
        .select(&[("time", time.into()), ("channel", channel.into())])
        .unwrap();
    assert_eq!(out.shape(), [1, 10]);
    let view = out.view::<f32>().unwrap();
    // SAFETY: the 120th sample lies in the caller's Vec.
    assert_eq!(view.as_ptr(), unsafe { at.add(120) });
    assert_eq!(view[[0, 9]], 129.0);
    let station = out.coords().coord("station").unwrap();
    assert_eq!(station.shape(), [1]);
}

#[test]
fn the_memory_is_let_go_with_the_last_patch_made_from_it() {
    let samples = Arc::new(Samples((0..200).map(|v| v as f32).collect()));
    let whole = patch(samples.clone());
    let time = Range::times(T0 + 20 * STEP, T0 + 29 * STEP);
    let part = whole.select(&[("time", time.into())]).unwrap();
    let turned = part.transpose(&[]).unwrap();
    assert_eq!(turned.view::<f32>().unwrap()[[5, 1]], 125.0);
    drop((whole, part));
    assert!(Arc::strong_count(&samples) > 1);
    drop(turned);
    assert_eq!(Arc::strong_count(&samples), 1);
}

/// Samples whose owner goes on writing them.
struct Written(Vec<UnsafeCell<f32>>);

// SAFETY: the tests write it on one thread, between reads.
unsafe impl Sync for Written {}

// SAFETY: the Vec is not resized, and lives as long as the value; it is
// written between reads only.
unsafe impl Region for Written {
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

#[test]
fn samples_written_between_reads_are_read_anew() {
    let samples = Arc::new(Written(
        (0..200).map(|v| UnsafeCell::new(v as f32)).collect(),
    ));
    let whole = patch(samples.clone());
    let time = Range::times(T0 + 20 * STEP, T0 + 29 * STEP);
    let part = whole.select(&[("time", time.into())]).unwrap();
    let turned = part.transpose(&[]).unwrap();
    // SAFETY: no view of the samples lives, and no other thread reads.
    unsafe { *samples.0[125].get() = -1.0 };
    assert_eq!(whole.view::<f32>().unwrap()[[1, 25]], -1.0);
    assert_eq!(part.view::<f32>().unwrap()[[1, 5]], -1.0);
    assert_eq!(turned.view::<f32>().unwrap()[[5, 1]], -1.0);
}
