//! The lazy backend: what a method gives at the call, when its samples are
//! computed, and what is held meanwhile.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
#[cfg(feature = "spool")]
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use dasrust::{
    Attrs, Backend, CoordChange, Data, Error, Kind, Patch, Query, Ratio, Region, Result, Samples,
    exact_time, labels, manager, range,
};
#[cfg(feature = "readers")]
use dasrust::{Differentiate, Integrate};

/// 3 channels, each at a station, of `n` samples 10 ms apart, sample `k` of
/// channel `c` `100 c + k`.
fn patch(n: usize) -> Patch {
    let time = exact_time(0, Ratio::from_integer(10_000_000), n).unwrap();
    let channel = range(0, 1, 3, None).unwrap();
    let station = labels(&["A", "C", "B"]).unwrap();
    let coords = vec![
        ("channel", None, channel),
        ("time", None, time),
        ("station", Some("channel"), station),
    ];
    let samples = (0..3 * n).map(|i| (100 * (i / n) + i % n) as i32);
    let data = Data::from_vec(samples.collect(), vec![3, n]).unwrap();
    let coords = manager(&["channel", "time"], coords).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

/// The patch's samples as float64, plus one, each run of it counted.
fn counted(patch: &Patch, runs: &Arc<AtomicUsize>) -> Patch {
    let runs = runs.clone();
    let (coords, attrs) = (patch.coords().clone(), patch.attrs().clone());
    let f64s = Data::from_vec(vec![0f64], vec![1]).unwrap().dtype().clone();
    let made = patch.computed("plus one", coords, attrs, f64s, move |data| {
        runs.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(5));
        let more = data.view::<i32>()?.mapv(|v| f64::from(v) + 1.0);
        Data::from_vec(more.iter().copied().collect(), data.shape().to_vec())
    });
    made.unwrap()
}

fn listed(patch: &Patch) -> Vec<f64> {
    patch.view::<f64>().unwrap().iter().copied().collect()
}

#[test]
fn a_patch_computes_at_the_call_unless_it_is_set_lazy() {
    let runs = Arc::new(AtomicUsize::new(0));
    let patch = patch(4);
    assert_eq!(patch.backend(), Backend::Memory);
    let made = counted(&patch, &runs);
    assert!(made.is_loaded() && !made.is_pending());
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let lazy = counted(&patch.set_backend(Backend::Lazy), &runs);
    assert!(lazy.is_pending() && !lazy.is_loaded());
    assert_eq!((lazy.shape(), lazy.dtype()), (made.shape(), made.dtype()));
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert_eq!(listed(&lazy), listed(&made));
    // once: what it made is kept
    assert_eq!(listed(&lazy), listed(&lazy.clone()));
    assert_eq!(runs.load(Ordering::SeqCst), 2);
    assert!(lazy.is_loaded() && !lazy.is_pending());
}

#[test]
fn what_is_made_of_a_lazy_patch_is_lazy() {
    let lazy = patch(8).set_backend(Backend::Lazy);
    let few = [("time", Samples::Range(Some(2), Some(6)))];
    // the first and last channel, which no run of them is
    let apart = [("station", Query::Glob("[AB]".into()))];
    let made = [
        lazy.iselect(&few),
        lazy.select(&apart),
        lazy.transpose(&["time", "channel"]),
        lazy.update_attrs([("tag", "x")]),
        lazy.update_coords(&[("station", CoordChange::Drop)]),
        lazy.demean("time"),
        lazy.with_data(Data::from_vec(vec![0f32; 24], vec![3, 8]).unwrap()),
    ];
    for made in made {
        assert_eq!(made.unwrap().backend(), Backend::Lazy);
    }
    // but not what is loaded, nor what is set back
    assert_eq!(lazy.load().unwrap().backend(), Backend::Memory);
    let back = lazy.demean("time").unwrap().set_backend(Backend::Memory);
    assert!(back.is_pending());
    assert!(back.demean("time").unwrap().is_loaded());
}

#[test]
fn parts_of_a_waiting_patch_wait() {
    let runs = Arc::new(AtomicUsize::new(0));
    let made = counted(&patch(8), &runs);
    let waiting = counted(&patch(8).set_backend(Backend::Lazy), &runs);
    let station = Query::Glob("[AB]".into());
    let parts = |patch: &Patch| -> Vec<Patch> {
        let few = [("time", Samples::Range(Some(2), Some(6)))];
        let few = patch.iselect(&few).unwrap();
        vec![
            few.transpose(&["time", "channel"]).unwrap(),
            few,
            patch.transpose(&["time", "channel"]).unwrap(),
            // the first and last channel, which no run of them is
            patch.select(&[("station", station.clone())]).unwrap(),
        ]
    };
    let (made, lazy) = (parts(&made), parts(&waiting));
    assert!(lazy.iter().all(Patch::is_pending));
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    for (made, lazy) in made.iter().zip(&lazy) {
        assert_eq!(made.shape(), lazy.shape());
        assert_eq!(listed(made), listed(lazy));
    }
    // the parts share the one run of the patch they are of, which is held
    assert_eq!(runs.load(Ordering::SeqCst), 2);
    assert!(waiting.is_loaded());
}

/// A part of a part is a part of the patch where no step is to make that,
/// whose other samples are not held for it; what waits is named.
#[test]
fn parts_of_a_part_are_taken_of_the_patch() {
    let lazy = patch(1000).set_backend(Backend::Lazy);
    let few = |patch: &Patch, from, to| {
        let few = [("time", Samples::Range(Some(from), Some(to)))];
        patch.iselect(&few).unwrap()
    };
    let station = [("station", Query::Glob("[AB]".into()))];
    let twice = |patch: &Patch| {
        let stations = patch.select(&station).unwrap();
        few(&few(&stations, 10, 60), 5, 8)
    };
    let part = twice(&lazy);
    assert_eq!(part.pending_steps(), ["select"]);
    // (two arrays of two channels and three samples, not of a thousand)
    assert_eq!(
        part.working_bytes(),
        twice(&patch(1000)).working_bytes() * 5 / 2
    );
    let held = |patch: &Patch| patch.view::<i32>().unwrap().to_owned();
    assert_eq!(held(&part), held(&twice(&patch(1000))));
    let made = twice(&lazy.demean("time").unwrap());
    assert_eq!(made.pending_steps(), ["demean", "select", "select"]);
    assert_eq!(
        listed(&made),
        listed(&twice(&patch(1000).demean("time").unwrap()))
    );
    assert!(patch(8).pending_steps().is_empty());
}

/// Samples that tell whether something holds them still.
struct Held(Vec<f64>);

// SAFETY: the Vec is never resized or written once shared.
unsafe impl Region for Held {
    fn start(&self) -> *const u8 {
        self.0.as_ptr().cast()
    }
    fn size(&self) -> usize {
        8 * self.0.len()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Parts of a part that waits hold no more than that part does: neither
/// what a step made, once the part they are of is computed, nor the memory
/// of a patch computed since they were made.
#[test]
fn parts_of_a_part_let_the_whole_go() {
    let of = patch(1000).set_backend(Backend::Lazy);
    let f64s = of.demean("time").unwrap().dtype().clone();
    let few = |patch: &Patch, from, to| {
        let few = [("time", Samples::Range(Some(from), Some(to)))];
        patch.iselect(&few).unwrap()
    };
    for computed in [false, true] {
        let held = Arc::new(Held((0..3000).map(f64::from).collect()));
        let given = held.clone();
        let (coords, attrs) = (of.coords().clone(), of.attrs().clone());
        let whole = of.computed("given", coords, attrs, f64s.clone(), move |_| {
            // SAFETY: nothing writes the samples.
            unsafe { Data::in_place::<f64>(given.clone(), 0, vec![3, 1000], vec![8000, 8]) }
        });
        let whole = whole.unwrap();
        let hour = few(&whole, 100, 200);
        let minutes: Vec<Patch> = (0..4).map(|k| few(&hour, 10 * k, 10 * k + 10)).collect();
        match computed {
            true => whole.load().unwrap(),
            false => hour.load().unwrap(),
        };
        drop(whole);
        if computed {
            drop(hour);
            assert!(minutes.iter().all(Patch::is_pending));
            minutes
                .iter()
                .for_each(|minute| drop(minute.load().unwrap()));
        }
        assert_eq!(Arc::strong_count(&held), 1);
        for (k, minute) in minutes.iter().enumerate() {
            let from = (100 + 10 * k) as f64;
            assert_eq!(minute.view::<f64>().unwrap()[[1, 0]], 1000.0 + from);
        }
    }
}

#[test]
fn threads_asking_at_once_wait_for_one_run() {
    let runs = Arc::new(AtomicUsize::new(0));
    let lazy = counted(&patch(8).set_backend(Backend::Lazy), &runs);
    let expected = listed(&counted(&patch(8), &Arc::default()));
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let one = lazy.clone();
                start.wait();
                assert_eq!(listed(&one), expected);
            });
        }
    });
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[test]
fn a_step_that_has_run_lets_its_input_go() {
    let held = Arc::new(());
    let of = held.clone();
    let lazy = patch(8).set_backend(Backend::Lazy);
    let (coords, attrs) = (lazy.coords().clone(), lazy.attrs().clone());
    let made = lazy
        .computed("given", coords, attrs, lazy.dtype().clone(), move |data| {
            let _ = &of;
            Ok(data.clone())
        })
        .unwrap();
    let last = made
        .demean("time")
        .unwrap()
        .taper("time", 0.1, &Default::default());
    let last = last.unwrap();
    drop((lazy, made));
    assert_eq!(Arc::strong_count(&held), 2);
    last.load().unwrap();
    assert_eq!(Arc::strong_count(&held), 1);
}

#[test]
fn a_waiting_patch_says_what_computing_it_holds() {
    let bytes = |p: &Patch| p.shape().iter().product::<usize>() * p.dtype().dtype.itemsize();
    let made = patch(1000);
    assert_eq!(made.working_bytes(), bytes(&made));
    let waiting = counted(&made.set_backend(Backend::Lazy), &Arc::default());
    let few = [("time", Samples::Range(Some(0), Some(10)))];
    let part = waiting.iselect(&few).unwrap();
    let held = bytes(&made) + bytes(&waiting);
    assert_eq!(waiting.working_bytes(), held);
    assert_eq!(part.working_bytes(), held);
    waiting.load().unwrap();
    assert_eq!(waiting.working_bytes(), bytes(&waiting));
}

#[test]
fn a_refused_step_is_named() {
    let whole = range(0, 1, 4, None).unwrap();
    let coords = manager(&["x"], vec![("x", None, whole)]).unwrap();
    let data = Data::from_vec(vec![0.0, f64::INFINITY, 1.0, 2.0], vec![4]).unwrap();
    let patch = Patch::new(data, coords, Attrs::new()).unwrap();
    let said = "Value: array must not contain infs or NaNs";
    let at_once = patch.detrend("x", &Default::default()).unwrap_err();
    assert_eq!(at_once.to_string(), said);
    let lazy = patch.set_backend(Backend::Lazy);
    let lazy = lazy.detrend("x", &Default::default()).unwrap();
    // by the step that is refused, not those after it, and each time
    for made in [
        lazy.clone(),
        lazy.differentiate("x", &Default::default()).unwrap(),
        lazy,
    ] {
        let why = made.load().unwrap_err();
        assert_eq!(why.to_string(), format!("detrend: {said}"));
        assert_eq!(why.kind(), Some(Kind::Value));
        assert!(matches!(why, Error::Step { step, .. } if step == "detrend"));
    }
}

#[test]
fn what_the_shape_tells_is_refused_at_the_call() {
    let lazy = patch(8).set_backend(Backend::Lazy);
    let short = lazy.pass_filter("time", (1.0, 10.0), &Default::default());
    assert!(matches!(short, Err(Error::Core(_))));
    assert!(lazy.demean("depth").is_err());
}

#[test]
fn a_step_gives_what_was_stated_of_it() {
    fn made(patch: &Patch, of: fn(&Data) -> Result<Data>) -> Result<Patch> {
        let (coords, attrs) = (patch.coords().clone(), patch.attrs().clone());
        patch
            .computed("odd", coords, attrs, patch.dtype().clone(), of)?
            .load()
    }
    let short: fn(&Data) -> Result<Data> = |_| Data::from_vec(vec![0i32; 2], vec![2]);
    let wide: fn(&Data) -> Result<Data> =
        |data| Data::from_vec(vec![0f64; 24], data.shape().to_vec());
    let patch = patch(8);
    assert!(matches!(made(&patch, short), Err(Error::Shape { .. })));
    assert!(matches!(made(&patch, wide), Err(Error::DType { .. })));
    let lazy = patch.set_backend(Backend::Lazy);
    for of in [short, wide] {
        assert!(matches!(made(&lazy, of), Err(Error::Step { .. })));
    }
}

/// Rows that cancel but for what rounding leaves, which tells the order
/// numbers are added up in: that of a selection of a step is the one of a
/// selection of what it made.
#[test]
fn a_part_of_a_step_adds_up_as_the_step_does() {
    let x = [1e16, 1.0, -1e16, 1.0, 0.0, 0.0, 0.0, 0.0];
    let rows = x
        .iter()
        .copied()
        .chain(x.iter().map(|v| -v))
        .chain([0.0; 8]);
    let data = Data::from_vec(rows.collect(), vec![3, 8]).unwrap();
    let patch = patch(8).with_data(data).unwrap();
    let mean = |patch: &Patch| {
        let part = (patch.demean("channel").unwrap())
            .transpose(&["time", "channel"])
            .unwrap();
        let part = part.iselect(&[("channel", Samples::Range(Some(0), Some(2)))]);
        listed(&part.unwrap().demean("time").unwrap())
    };
    assert_eq!(mean(&patch), mean(&patch.set_backend(Backend::Lazy)));
}

/// Positions of a patch are gathered into an array in the order of its
/// axes; so are those of them that a second part takes, though they lie in
/// a run of the patch, whose own order another sum would follow.
#[test]
fn a_part_of_positions_adds_up_as_at_once() {
    let x = [0.0, 1e16, 1.0, -1e16, 1.0, 0.0, 0.0, 0.0];
    let rows = [vec![0.0; 8], x.to_vec(), x.map(|v| -v).to_vec()].concat();
    let data = Data::from_vec(rows, vec![3, 8]).unwrap();
    let patch = patch(8).with_data(data).unwrap();
    let mean = |patch: &Patch| {
        let part = patch.transpose(&["time", "channel"]).unwrap();
        let picked = [("time", Samples::Positions(vec![0, 2, 3, 4, 5]))];
        let part = part.iselect(&picked).unwrap();
        let part = part.iselect(&[("time", Samples::Range(Some(1), Some(4)))]);
        let part = part.unwrap().demean("channel").unwrap();
        listed(&part.demean("time").unwrap())
    };
    assert_eq!(mean(&patch), mean(&patch.set_backend(Backend::Lazy)));
}

/// What a step of a caller's gives is on the backend of the patch it is of.
#[test]
fn a_callers_step_does_not_change_the_backend() {
    let patch = patch(8);
    let waiting = patch.set_backend(Backend::Lazy).demean("time").unwrap();
    let (coords, attrs) = (patch.coords().clone(), patch.attrs().clone());
    let made = patch.computed("other", coords, attrs, waiting.dtype().clone(), move |_| {
        Ok(waiting.data().clone())
    });
    let made = made.unwrap();
    assert!(made.is_loaded() && made.backend() == Backend::Memory);
}

/// A chain of steps of any length is computed, handed on and let go on a
/// stack of any size.
#[test]
fn a_long_chain_is_computed_and_dropped() {
    const STEPS: usize = 20_000;
    let chain = || {
        let mut patch = patch(1).set_backend(Backend::Lazy);
        let dtype = patch.dtype().clone();
        for _ in 0..STEPS {
            let (coords, attrs) = (patch.coords().clone(), patch.attrs().clone());
            let more = |data: &Data| {
                let more = data.view::<i32>()?.iter().map(|v| v + 1).collect();
                Data::from_vec(more, data.shape().to_vec())
            };
            let made = patch.computed("plus one", coords, attrs, dtype.clone(), more);
            patch = made.unwrap();
        }
        patch
    };
    let small = std::thread::Builder::new().stack_size(1 << 19);
    let made = small.spawn(move || {
        drop(chain());
        let waits = chain();
        #[cfg(feature = "spool")]
        let waits = dasrust::Spool::new([waits]).unwrap().get(0).unwrap();
        waits.view::<i32>().unwrap()[[2, 0]]
    });
    assert_eq!(made.unwrap().join().unwrap(), 200 + STEPS as i32);
}

#[test]
fn istft_is_refused_windows_without_a_start_each() {
    let spectra = patch(64)
        .stft("time", (0.16, "s"), &Default::default())
        .unwrap();
    let one = CoordChange::Whole(range(0, 1, 1, None).unwrap());
    let spectra = spectra.update_coords(&[("_tile_index_time", one)]).unwrap();
    let why = spectra.istft().unwrap_err();
    assert!(
        why.to_string().contains("one start for each window"),
        "{why}"
    );
}

#[cfg(feature = "readers")]
type Method = (&'static str, fn(&Patch) -> Result<Patch>);

/// Every method, over times 10 ms apart, with arguments it takes.
#[cfg(feature = "readers")]
fn methods() -> Vec<Method> {
    vec![
        ("pass_filter", |p| {
            p.pass_filter("time", (1.0, 10.0), &Default::default())
        }),
        ("notch_filter", |p| p.notch_filter(&[("time", 10.0)], 30.0)),
        ("detrend", |p| p.detrend("time", &Default::default())),
        ("demean", |p| p.demean("time")),
        ("standardize", |p| p.standardize("time")),
        ("normalize", |p| p.normalize("time", &Default::default())),
        ("taper", |p| p.taper("time", 0.1, &Default::default())),
        ("differentiate", |p| {
            p.differentiate("time", &Differentiate::default())
        }),
        ("integrate", |p| p.integrate("time", &Integrate::default())),
        ("decimate", |p| p.decimate("time", 2, &Default::default())),
        ("interpolate", |p| p.interpolate("time", None)),
        ("resample", |p| {
            p.resample("time", (0.02, "s"), &Default::default())
        }),
        ("hilbert", |p| p.hilbert("time")),
        ("envelope", |p| p.envelope("time")),
        ("stalta", |p| {
            p.stalta("time", (0.05, 0.5), &Default::default())
        }),
        ("dft", |p| p.dft("time", &Default::default())),
        ("idft", |p| p.dft("time", &Default::default())?.idft("time")),
        ("stft", |p| p.stft("time", (0.5, "s"), &Default::default())),
        ("istft", |p| {
            p.stft("time", (0.5, "s"), &Default::default())?.istft()
        }),
        ("correlate", |p| {
            p.correlate("seed_id", 0, &dasrust::Correlate::default().samples(true))
        }),
        ("dispersion_phase_shift", |p| {
            let place = CoordChange::Own(range(0.0, 10.0, p.shape()[0], Some("m"))?);
            let line = p.update_coords(&[("seed_id", place)])?;
            let options = dasrust::PhaseShift::default().distance_dim("seed_id");
            let velocities = dasrust::Labels::Float(vec![100.0, 200.0]);
            line.dispersion_phase_shift(&velocities, &options)
        }),
    ]
}

/// The samples' bytes, whatever their dtype.
#[cfg(feature = "readers")]
fn bytes(patch: &Patch) -> String {
    use dasrust::Complex;
    let shown = |data: &Data| -> Result<String> {
        Ok(match data.dtype().name().as_str() {
            "float32" => format!("{:?}", data.view::<f32>()?.iter().collect::<Vec<_>>()),
            "float64" => format!("{:?}", data.view::<f64>()?.iter().collect::<Vec<_>>()),
            _ => format!(
                "{:?}",
                data.view::<Complex<f64>>()?.iter().collect::<Vec<_>>()
            ),
        })
    };
    shown(patch.data()).unwrap()
}

/// On the int32 samples of a miniSEED file, which most recordings hold:
/// on the lazy backend nothing is read at the call, and the file's patch
/// keeps nothing after.
#[cfg(feature = "readers")]
#[test]
fn every_method_waits_on_the_integers_of_a_file() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );
    for (name, method) in methods() {
        let read = dasrust::read(file).unwrap().remove(0);
        assert_eq!(read.dtype().name(), "int32");
        let lazy = method(&read.set_backend(Backend::Lazy)).unwrap();
        assert!(lazy.is_pending(), "{name}");
        lazy.load().unwrap();
        assert!(!read.is_loaded(), "{name}");
        let made = method(&read).unwrap();
        assert!(made.is_loaded(), "{name}");
        assert_eq!(
            (lazy.dtype(), lazy.shape()),
            (made.dtype(), made.shape()),
            "{name}"
        );
        assert_eq!(lazy.attrs(), made.attrs(), "{name}");
        assert_eq!(bytes(&lazy), bytes(&made), "{name}");
    }
}

/// A caller's step on the lazy backend leaves the patch unread, as the
/// methods do; on the default one the patch keeps what it read.
#[cfg(feature = "readers")]
#[test]
fn a_callers_step_keeps_samples_as_the_backend_does() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );
    for backend in [Backend::Memory, Backend::Lazy] {
        let read = dasrust::read(file).unwrap().remove(0).set_backend(backend);
        let runs = Arc::new(AtomicUsize::new(0));
        counted(&read, &runs).load().unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!(read.is_loaded(), backend == Backend::Memory);
    }
}

/// A file that is gone is named beside the step that asked for it.
#[cfg(feature = "readers")]
#[test]
fn a_file_gone_is_told() {
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("gone.mseed");
    let small = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );
    std::fs::copy(small, &file).unwrap();
    let patch = dasrust::scan(&file).unwrap().remove(0);
    let lazy = patch.set_backend(Backend::Lazy).demean("time").unwrap();
    std::fs::remove_file(&file).unwrap();
    let why = lazy.load().unwrap_err().to_string();
    assert!(
        why.starts_with("demean: ") && why.contains("gone.mseed"),
        "{why}"
    );
}

#[cfg(feature = "spool")]
mod spools {
    use super::*;
    use dasrust::{Concatenate, Spool};

    /// Two patches of one array of channels, the second right after the
    /// first.
    fn spool() -> Spool {
        let whole = patch(20);
        let part = |from, to| {
            let part = whole.iselect(&[("time", Samples::Range(Some(from), Some(to)))]);
            let part = part.unwrap();
            let held = part.view::<i32>().unwrap().iter().copied().collect();
            let held = Data::from_vec(held, part.shape().to_vec()).unwrap();
            Patch::new(held, part.coords().clone(), Attrs::new()).unwrap()
        };
        Spool::new([part(0, 8), part(8, 20)]).unwrap()
    }

    /// Samples of a station, 10 ms apart from `late` ns after 2024 began:
    /// the place of each, and a million more for each station before it.
    #[cfg(feature = "readers")]
    fn record(station: &str, places: std::ops::Range<i32>, late: i64) -> Vec<u8> {
        use dasrust::Mseed;
        let start = 1_704_067_200_000_000_000 + i64::from(places.start) * 10_000_000 + late;
        let time = exact_time(start, Ratio::from_integer(10_000_000), places.len()).unwrap();
        let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
        let first = i32::from(station.as_bytes()[0] - b'A') * 1_000_000;
        let samples: Vec<i32> = places.map(|place| first + place).collect();
        let shape = vec![samples.len()];
        let codes = [("network", "XX"), ("station", station), ("location", "00")];
        let codes = codes.into_iter().chain([("channel", "BHZ")]);
        let data = Data::from_vec(samples, shape).unwrap();
        let patch = Patch::new(data, coords, codes.collect()).unwrap();
        let mut out = vec![];
        patch.write_mseed_to(&mut out, &Mseed::default()).unwrap();
        out
    }

    /// Whether each sample is the one its station recorded at its time.
    #[cfg(feature = "readers")]
    fn own_samples(patch: &Patch) -> bool {
        use dasrust::Labels;
        let start = 1_704_067_200_000_000_000;
        let labels = |name| patch.coordinate(name).unwrap().labels().unwrap();
        let (Some(Labels::Time(time)), Some(Labels::Text(stations))) =
            (labels("time"), labels("station"))
        else {
            panic!("times and stations: {patch:?}");
        };
        let held = patch.view::<i32>().unwrap();
        stations.iter().enumerate().all(|(row, station)| {
            let first = i32::from(station.as_bytes()[0] - b'A') * 1_000_000;
            (time.iter().enumerate()).all(|(k, at)| {
                let place = (at - start + 5_000_000).div_euclid(10_000_000);
                held[[row, k]] == first + place as i32
            })
        })
    }

    /// Two stations in one file, whose records take turns and one of which
    /// starts a microsecond late: every patch of a lazy spool reads its own
    /// station's samples at their times, as an eager one's does.
    #[cfg(feature = "readers")]
    #[test]
    fn stations_of_one_file_keep_their_samples() {
        let folder = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("two_stations");
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("two.mseed");
        let records = [
            record("A", 0..90, 0),
            record("B", 0..90, 0),
            record("A", 90..160, 1000),
            record("B", 90..160, 0),
            record("B", 160..200, 0),
        ];
        std::fs::write(&file, records.concat()).unwrap();
        let mut spools = vec![Spool::new(dasrust::read(&file).unwrap()).unwrap()];
        #[cfg(feature = "index")]
        spools.push(Spool::open(&folder).unwrap());
        for spool in &mut spools {
            let part = [("time", Samples::Range(Some(7), Some(-4)))];
            for spool in [spool.clone(), spool.iselect(&part).unwrap()] {
                let lazy = spool.set_backend(Backend::Lazy);
                assert!(lazy.len().unwrap() > 0);
                for (waits, read) in lazy.iter().zip(spool.iter()) {
                    let (waits, read) = (waits.unwrap(), read.unwrap());
                    let made = waits.demean("time").unwrap();
                    assert!(made.is_pending());
                    assert_eq!(bytes(&made), bytes(&read.demean("time").unwrap()));
                    assert!(own_samples(&waits) && own_samples(&read));
                }
            }
        }
    }

    #[test]
    fn a_spool_hands_its_backend_on() {
        let spool = spool();
        assert_eq!(spool.backend(), None);
        assert_eq!(spool.get(0).unwrap().backend(), Backend::Memory);
        let lazy = spool.set_backend(Backend::Lazy);
        let some = [("time", Samples::Range(Some(1), Some(5)))];
        let made = [
            lazy.clone(),
            lazy.select(&[("station", Query::Glob("[AB]".into()))])
                .unwrap(),
            lazy.iselect(&some).unwrap(),
            lazy.merge("time").unwrap(),
            lazy.merge("time").unwrap().iselect(&some).unwrap(),
            lazy.update().unwrap(),
        ];
        for made in &made {
            assert_eq!(made.backend(), Some(Backend::Lazy));
            for patch in made.iter() {
                let patch = patch.unwrap();
                assert_eq!(patch.backend(), Backend::Lazy);
                assert!(patch.demean("time").unwrap().is_pending());
            }
        }
        let back = lazy.merge("time").unwrap().set_backend(Backend::Memory);
        assert_eq!(back.get(0).unwrap().backend(), Backend::Memory);
        let loaded = lazy.load_all().unwrap();
        assert!(loaded.iter().all(|p| p.backend() == Backend::Memory));
    }

    /// Each patch is computed as the loop reaches it, and again by the next
    /// loop: the spool keeps none of them.
    #[test]
    fn a_loop_keeps_nothing() {
        let runs = Arc::new(AtomicUsize::new(0));
        let lazy = spool().set_backend(Backend::Lazy);
        let made = lazy
            .iter()
            .map(|patch| counted(&patch.unwrap(), &runs).demean("time").unwrap());
        let made = Spool::new(made).unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        for round in 1..=2 {
            for patch in made.iter() {
                patch.unwrap().load().unwrap();
            }
            assert_eq!(runs.load(Ordering::SeqCst), 2 * round);
            assert!(made.iter().all(|patch| patch.unwrap().is_pending()));
        }
    }

    /// So does the spool of a merge, though what it joins is in memory.
    #[test]
    fn a_merge_is_not_kept() {
        let merged = spool().merge("time").unwrap();
        let joined = merged.get(0).unwrap();
        assert_eq!(joined.shape(), [3, 20]);
        joined.load().unwrap();
        assert!(joined.is_loaded() && !merged.get(0).unwrap().is_loaded());
    }

    /// A thread of none of the pool's makes what the pool's threads are all
    /// waiting for, with a kernel that needs them.
    #[test]
    fn loads_at_once_do_not_wait_for_each_other_for_ever() {
        let (begun, begins) = mpsc::channel();
        let begun = Mutex::new(begun);
        let many = patch(1 << 17).set_backend(Backend::Lazy);
        let f64s = Data::from_vec(vec![0f64], vec![1]).unwrap().dtype().clone();
        let (coords, attrs) = (many.coords().clone(), many.attrs().clone());
        let shared = many.computed("shared", coords, attrs, f64s.clone(), move |data| {
            let _ = begun.lock().unwrap().send(());
            std::thread::sleep(Duration::from_millis(100));
            let data = data.view::<i32>()?.iter().copied().collect();
            let copy = Data::from_vec(data, vec![3, 1 << 17])?;
            let time = exact_time(0, Ratio::from_integer(10_000_000), 1 << 17)?;
            let channel = range(0, 1, 3, None)?;
            let coords = vec![("channel", None, channel), ("time", None, time)];
            let coords = manager(&["channel", "time"], coords)?;
            let patch = Patch::new(copy, coords, Attrs::new())?;
            Ok(patch.demean("time")?.data().clone())
        });
        let shared = shared.unwrap();
        let threads = std::thread::available_parallelism().unwrap().get();
        let members = (0..2 * threads).map(|_| {
            let waits = shared.data().clone();
            let small = patch(1).set_backend(Backend::Lazy);
            let (coords, attrs) = (small.coords().clone(), small.attrs().clone());
            let one = small.computed("one", coords, attrs, f64s.clone(), move |_| {
                let first = waits.view::<f64>()?[[0, 0]];
                Data::from_vec(vec![first; 3], vec![3, 1])
            });
            one.unwrap()
        });
        let spool = Spool::new(members).unwrap();
        let (done, ends) = mpsc::channel();
        let outside = {
            let (shared, done) = (shared.clone(), done.clone());
            std::thread::spawn(move || done.send(shared.load().map(drop)).unwrap())
        };
        begins.recv().unwrap();
        std::thread::spawn(move || done.send(spool.load_all().map(drop)).unwrap());
        for _ in 0..2 {
            let ended = ends.recv_timeout(Duration::from_secs(60));
            ended.expect("a load that ends").unwrap();
        }
        outside.join().unwrap();
    }

    /// A patch set to another backend is another one, as is a loaded one; a
    /// spool hands out its own.
    #[test]
    fn a_patch_of_another_backend_is_a_member_of_its_own() {
        let lazy = patch(8).set_backend(Backend::Lazy);
        let others = [lazy.set_backend(Backend::Memory), lazy.load().unwrap()];
        let held = Spool::new([lazy.clone(), lazy].into_iter().chain(others)).unwrap();
        assert_eq!(held.len().unwrap(), 3);
        let spool = spool().set_backend(Backend::Lazy);
        let twice = [spool.get(0).unwrap(), spool.get(0).unwrap()];
        assert_eq!(Spool::new(twice).unwrap().len().unwrap(), 1);
    }

    /// What a step's input joins in memory is not kept by the spool either.
    #[test]
    fn a_spool_keeps_no_input_of_a_step() {
        let whole = spool().merge("time").unwrap().get(0).unwrap();
        assert!(!whole.is_loaded());
        let runs = Arc::new(AtomicUsize::new(0));
        let made = counted(&whole.set_backend(Backend::Lazy), &runs);
        let made = Spool::new([made]).unwrap();
        for _ in 0..2 {
            made.get(0).unwrap().load().unwrap();
            assert!(!whole.is_loaded());
        }
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn waiting_patches_merge() {
        let lazy = spool().set_backend(Backend::Lazy);
        let detrended = |spool: &Spool| {
            let made = spool
                .iter()
                .map(|patch| patch.unwrap().demean("time").unwrap());
            let merged = Spool::new(made).unwrap().merge("time").unwrap();
            assert_eq!(merged.len().unwrap(), 1);
            merged.get(0).unwrap()
        };
        let (made, waiting) = (detrended(&spool()), detrended(&lazy));
        assert!(waiting.is_pending());
        assert_eq!(made.shape(), [3, 20]);
        assert_eq!(listed(&made), listed(&waiting));
    }

    /// One of them waiting for a step that gives it another dtype.
    #[test]
    fn waiting_patches_concatenate() {
        let joined = |spool: Spool| {
            let one = spool.get(0).unwrap();
            let both = Spool::new([one.demean("time").unwrap(), one]).unwrap();
            let both = both.concatenate("channel", &Concatenate::default());
            both.unwrap().get(0).unwrap()
        };
        let (made, waiting) = (joined(spool()), joined(spool().set_backend(Backend::Lazy)));
        assert!(waiting.is_pending());
        assert_eq!(made.shape()[0], 6);
        assert_eq!(listed(&made), listed(&waiting));
    }
}
