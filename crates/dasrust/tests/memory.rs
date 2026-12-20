//! What a method holds at its largest, beside what it was given.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use dasrust::{
    Attrs, Correlate, Data, Detrend, Normalize, PassFilter, Patch, Sources, manager, range,
};

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

/// The system's allocator, which counts the bytes held.
struct Counted;

#[global_allocator]
static COUNTED: Counted = Counted;

// SAFETY: every call is the system allocator's.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), SeqCst) + layout.size();
        MOST.fetch_max(held, SeqCst);
        // SAFETY: the caller's layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), SeqCst);
        // SAFETY: `alloc` gave the pointer for this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// A patch of `traces` of `n` samples, 10 ms apart.
fn patch(traces: usize, n: usize) -> Patch {
    let coords = vec![
        ("distance", None, range(0.0, 1.0, traces, None).unwrap()),
        ("time", None, range(0.0, 0.01, n, None).unwrap()),
    ];
    let coords = manager(&["distance", "time"], coords).unwrap();
    let samples = (0..traces * n).map(|i| (i as f64 * 0.7).sin()).collect();
    let data = Data::from_vec::<f64>(samples, vec![traces, n]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

/// The most bytes held while `made` runs, over those of its result.
fn most(name: &str, made: impl Fn() -> Patch) -> f64 {
    let before = HELD.load(SeqCst);
    MOST.store(before, SeqCst);
    let result = made().shape().iter().product::<usize>() * 8;
    let most = (MOST.load(SeqCst) - before) as f64 / result as f64;
    println!("{name}: {most:.2} of the result");
    most
}

// one test, as the bytes of another beside it would count
#[test]
fn a_result_is_held_once() {
    let few = patch(40, 2000);
    let lags = || (few.correlate("distance", Sources::All, &Correlate::default())).unwrap();
    assert!(most("correlate", lags) < 1.25);

    let long = patch(4, 200_000);
    let band = || (long.pass_filter("time", (1.0, 10.0), &PassFilter::default())).unwrap();
    assert!(most("pass_filter", band) < 1.25);
    let line = || long.detrend("time", &Detrend::default()).unwrap();
    assert!(most("detrend", line) < 1.25);
    // beside it, a lane for each thread
    let gain = || (long.normalize("time", &Normalize::default().window(1.0))).unwrap();
    assert!(most("normalize", gain) < 2.25);
}
