//! What a method holds at its largest, beside what it was given.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use dasrust::{
    Attrs, Backend, Correlate, Data, Detrend, Labels, Normalize, PassFilter, Patch, PhaseShift,
    Ratio, Sources, Whiten, exact_time, manager, range,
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
    // whose shares of 32 traces are not of one size, on any machine
    dasrust_core::pool::set_threads(Some(3));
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

    what_is_held_is_counted();

    #[cfg(feature = "readers")]
    for stations in [1, 4] {
        a_files_bytes_are_let_go(stations);
    }
}

/// What a transform holds at its largest is no more than it asked for before
/// it began, all at once, and not much less.
fn what_is_held_is_counted() {
    // the samples of a trace apart in memory, as a recording has them
    let across = |n: usize, traces: usize, whole: bool| {
        let time = exact_time(0, Ratio::from_integer(10_000_000), n).unwrap();
        let coords = vec![
            ("time", None, time),
            ("distance", None, range(0.0, 1.0, traces, None).unwrap()),
        ];
        let coords = manager(&["time", "distance"], coords).unwrap();
        let samples = (0..n * traces).map(|i| ((i * 7919) % 1013) as i16 - 500);
        let shape = vec![n, traces];
        let data = match whole {
            true => Data::from_vec::<i16>(samples.collect(), shape),
            false => Data::from_vec::<f64>(samples.map(f64::from).collect(), shape),
        };
        let patch = Patch::new(data.unwrap(), coords, Attrs::new()).unwrap();
        patch.set_backend(Backend::Lazy)
    };
    let (floats, few) = (across(1 << 15, 32, false), across(4096, 4, false));
    let integers = across(1 << 18, 4, true);
    let lags = Correlate::default().max_lag(0.05);
    let coarse = PhaseShift::default()
        .approx_resolution(1)
        .approx_freq(10, 20);
    let image = |patch: &Patch, options: &PhaseShift| {
        let velocities = Labels::Float(vec![100.0, 200.0]);
        patch.dispersion_phase_shift(&velocities, options).unwrap()
    };
    let calls: [(&str, &dyn Fn() -> Patch); 5] = [
        ("whiten", &|| {
            floats.whiten("time", &Whiten::default()).unwrap()
        }),
        ("lags", &|| {
            floats.correlate("distance", 1.0, &lags).unwrap()
        }),
        ("image", &|| image(&floats, &coarse)),
        ("image of integers", &|| image(&integers, &coarse)),
        ("small image", &|| image(&few, &PhaseShift::default())),
    ];
    for (name, call) in calls {
        call().load().unwrap(); // the threads are there, and plans
        let most = |step: &dyn Fn()| {
            let before = HELD.load(SeqCst);
            MOST.store(before, SeqCst);
            step();
            (MOST.load(SeqCst) - before) as f64
        };
        let counted = most(&|| drop(call()));
        let lazy = call();
        let held = most(&|| drop(lazy.load().unwrap()));
        println!("{name}: {counted} bytes counted, {held} held");
        assert!(held <= counted * 1.02, "{name}: {held} of {counted}");
        assert!(held > counted / 4.0, "{name}: {held} of {counted}");
    }
}

/// A read of a file's bytes holds them once, and its patch not at all.
#[cfg(feature = "readers")]
fn a_files_bytes_are_let_go(stations: usize) {
    use dasrust::{Mseed, exact_time, labels, read_bytes};
    let count = 400_000 / stations;
    let named =
        |start: &str| -> Vec<String> { (0..stations).map(|k| format!("{start}{k}")).collect() };
    let text = |names: Vec<String>| labels(&names.iter().map(String::as_str).collect::<Vec<_>>());
    let coords = vec![
        ("seed_id", None, text(named("id")).unwrap()),
        ("station", Some("seed_id"), text(named("ST")).unwrap()),
        (
            "time",
            None,
            exact_time(0, 10_000_000.into(), count).unwrap(),
        ),
    ];
    let coords = manager(&["seed_id", "time"], coords).unwrap();
    let samples = (0..400_000).map(|i| (i as f64 * 0.7).sin()).collect();
    let data = Data::from_vec::<f64>(samples, vec![stations, count]).unwrap();
    let codes = [("network", "XX"), ("location", "00"), ("channel", "HHZ")];
    let patch = Patch::new(data, coords, codes.into_iter().collect()).unwrap();
    let mut raw = vec![];
    patch.write_mseed_to(&mut raw, &Mseed::default()).unwrap();
    // (what the first read makes for the process is not this one's)
    read_bytes("day.mseed", raw.clone()).unwrap();
    // the samples, as many bytes as the file: on Linux in a mapping of their
    // own (the core's `lazy/output.rs`), which this allocator does not see
    let samples = if cfg!(target_os = "linux") { 0.0 } else { 1.0 };
    let size = raw.len() as f64;
    let others = (HELD.load(SeqCst) - raw.capacity()) as f64;
    let raw = std::cell::Cell::new(raw);
    let read = std::cell::Cell::new(None);
    let day = || {
        let patch = read_bytes("day.mseed", raw.take()).unwrap().remove(0);
        read.set(Some(patch.clone()));
        patch
    };
    // they are read into their place, not into a buffer and copied
    assert!(most("read_bytes", day) < samples + 0.25);
    let kept = (HELD.load(SeqCst) as f64 - others) / size;
    println!("read_bytes of {stations}: {kept:.2} of the file kept");
    assert!(read.take().is_some() && kept < samples + 0.25);
}
