//! What a chain of methods on the lazy backend holds at its peak, counted
//! by the allocator: a file of its own, so nothing else allocates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use dasrust::{Attrs, Backend, Data, Decimate, Patch, Ratio, Result, exact_time, manager, range};

/// The system's allocator, counting the bytes held and the most ever held.
struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn grown(by: usize) {
    MOST.fetch_max(HELD.fetch_add(by, Relaxed) + by, Relaxed);
}

// SAFETY: every call is the system allocator's, whose contract the caller
// keeps; only numbers are kept beside them.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grown(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        grown(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const SAMPLES: usize = 1 << 20;

/// The most bytes held while `run` runs, over those held before it, in
/// arrays of float64 as long as the patch.
fn peak(run: impl FnOnce()) -> f64 {
    let before = HELD.load(Relaxed);
    MOST.store(before, Relaxed);
    run();
    (MOST.load(Relaxed) - before) as f64 / (8 * SAMPLES) as f64
}

fn chain(patch: &Patch) -> Result<Patch> {
    (patch.detrend("time", &Default::default())?)
        .taper("time", 0.001, &Default::default())?
        .pass_filter("time", (1.0, 10.0), &Default::default())
}

/// `channels` of integers, `samples` in all.
fn recording(channels: usize, samples: usize) -> Patch {
    let every = exact_time(0, Ratio::from_integer(10_000_000), samples / channels).unwrap();
    let rows = range(0, 1, channels, None).unwrap();
    let named = vec![("channel", None, rows), ("time", None, every)];
    let coords = manager(&["channel", "time"], named).unwrap();
    let values = (0..samples).map(|k| (k % 1000) as i32).collect();
    let data = Data::from_vec(values, vec![channels, samples / channels]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

/// A chain of three methods holds two arrays at a time, what a step takes
/// and what it makes; a call that computes nothing holds none.
#[test]
fn a_chain_holds_a_step_at_a_time() {
    let patch = recording(1, SAMPLES);
    let mut made = None;
    let call = peak(|| made = Some(chain(&patch.set_backend(Backend::Lazy)).unwrap()));
    assert!(call < 0.05, "{call} arrays at the call");
    let made = made.unwrap();
    let run = peak(|| drop(made.load().unwrap()));
    assert!(run < 2.2, "{run} arrays at the peak");
    let again = peak(|| drop(made.load().unwrap()));
    assert!(again < 0.01, "{again} arrays for what is held");
    for (name, step) in heavy() {
        let held = HELD.load(Relaxed);
        let made = step(&patch.set_backend(Backend::Lazy)).unwrap();
        assert!(made.is_pending(), "{name}");
        let waits = (HELD.load(Relaxed) - held) as f64 / (8 * SAMPLES) as f64;
        assert!(waits < 0.01, "{name}: {waits} arrays while it waits");
    }
    // one sample of a step does not keep the others
    let held = HELD.load(Relaxed);
    let one = {
        let all = patch.set_backend(Backend::Lazy).demean("time").unwrap();
        let whole = Decimate::default().filter(None);
        all.decimate("time", SAMPLES, &whole).unwrap()
    };
    one.load().unwrap();
    let keeps = (HELD.load(Relaxed) - held) as f64 / (8 * SAMPLES) as f64;
    assert!(keeps < 0.01, "{keeps} arrays kept for one sample");
}

type Method = (&'static str, fn(&Patch) -> Result<Patch>);

/// Methods that work with weights, positions or a window as long as the
/// patch, which none is to hold until it runs.
fn heavy() -> Vec<Method> {
    vec![
        ("interpolate", |p| p.interpolate("time", None)),
        ("resample", |p| {
            p.resample("time", (0.0123, "s"), &Default::default())
        }),
        ("decimate", |p| {
            p.decimate("time", 2, &Decimate::default().filter(None))
        }),
        ("taper", |p| p.taper("time", 0.5, &Default::default())),
    ]
}

/// The peaks that `docs/design/rust-api.md` (2.11) states.
#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn a_day() {
    for channels in [1, 3] {
        let patch = recording(channels, 8_640_000 * channels);
        let arrays = channels as f64 * 8_640_000.0 / SAMPLES as f64;
        let lazy = chain(&patch.set_backend(Backend::Lazy)).unwrap();
        let run = peak(|| drop(lazy.load().unwrap())) / arrays;
        drop(lazy);
        let at_once = peak(|| drop(chain(&patch).unwrap())) / arrays;
        println!("{channels} channels: lazy {run:.2}, at once {at_once:.2} arrays");
    }
}
