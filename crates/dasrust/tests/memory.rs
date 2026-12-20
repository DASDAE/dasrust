//! What a method holds at its largest, beside what it was given.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use dasrust::{Attrs, Correlate, Data, Patch, Sources, manager, range};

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

#[test]
fn a_correlation_is_held_once() {
    let (traces, n) = (40, 2000);
    let coords = vec![
        ("distance", None, range(0.0, 1.0, traces, None).unwrap()),
        ("time", None, range(0.0, 0.01, n, None).unwrap()),
    ];
    let coords = manager(&["distance", "time"], coords).unwrap();
    let samples = (0..traces * n).map(|i| (i as f64 * 0.7).sin()).collect();
    let data = Data::from_vec::<f64>(samples, vec![traces, n]).unwrap();
    let patch = Patch::new(data, coords, Attrs::new()).unwrap();

    let before = HELD.load(SeqCst);
    MOST.store(before, SeqCst);
    let lags = (patch.correlate("distance", Sources::All, &Correlate::default())).unwrap();
    let result = lags.shape().iter().product::<usize>() * 8;
    let most = MOST.load(SeqCst) - before;
    assert!(
        most < result * 5 / 4,
        "{most} bytes for a result of {result}"
    );
}
