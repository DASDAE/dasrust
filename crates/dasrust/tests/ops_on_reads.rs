//! Operations on the patches a read or a scan makes, before their data is
//! loaded: what they give still loads through the read's native readers.
#![cfg(feature = "readers")]

use std::ops::Range;

use dasrust::{
    Decimate, Differentiate, Integrate, Kind, Label, LabelKind, Labels, Patch, Samples, read, scan,
};

/// `tests/data/mseed_small.py` writes it: two stations of 300 samples.
const MSEED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/mseed_small.mseed"
);

/// Sample `k` of station `s`, as `mseed_small.py` writes it.
fn sample(s: usize, k: usize) -> i32 {
    let k = k as i32;
    if s == 0 { -400 + 3 * k } else { 1000 - 7 * k }
}

/// The unloaded patch turned to `(time, seed_id)`, still unloaded, then
/// viewed: the samples `times` of both stations.
fn transposed(patch: &Patch, times: Range<usize>) {
    assert!(!patch.is_loaded());
    let out = patch.transpose(&["time", "seed_id"]).unwrap();
    assert!(!out.is_loaded());
    let view = out.view::<i32>().unwrap();
    assert_eq!(view.shape(), [times.len(), 2]);
    for (row, k) in times.enumerate() {
        for s in 0..2 {
            assert_eq!(view[[row, s]], sample(s, k), "sample {k} of station {s}");
        }
    }
}

#[test]
fn a_read_patch_transposes_before_it_loads() {
    transposed(&read(MSEED).unwrap()[0], 0..300);
}

#[test]
fn a_scanned_patch_transposes_before_it_loads() {
    transposed(&scan(MSEED).unwrap()[0], 0..300);
}

#[test]
fn samples_of_a_read_patch_transpose_before_they_load() {
    let patch = &read(MSEED).unwrap()[0];
    let part = patch
        .iselect(&[("time", Samples::Range(Some(10), Some(20)))])
        .unwrap();
    transposed(&part, 10..20);
}

#[test]
fn new_attrs_share_the_patchs_load() {
    let patch = &scan(MSEED).unwrap()[0];
    let tagged = patch.update_attrs([("tag", "x")]).unwrap();
    patch.load().unwrap();
    assert!(tagged.is_loaded());
    let at = patch.view::<i32>().unwrap().as_ptr();
    assert_eq!(tagged.view::<i32>().unwrap().as_ptr(), at);
}

#[test]
fn a_method_that_changes_no_sample_reads_them() {
    let made = [
        |p: &Patch| p.differentiate([""; 0], &Differentiate::default()),
        |p: &Patch| p.integrate([""; 0], &Integrate::default()),
        |p: &Patch| p.decimate("time", 1, &Decimate::default().filter(None)),
    ];
    for method in made {
        assert!(method(&read(MSEED).unwrap()[0]).unwrap().is_loaded());
    }
}

#[test]
fn a_window_of_a_window_of_a_read_is_named_from_the_file() {
    let patch = &read(MSEED).unwrap()[0];
    let samples = |patch: &Patch, start, stop| {
        let asked = [("time", Samples::Range(Some(start), Some(stop)))];
        patch.iselect(&asked).unwrap()
    };
    let twice = samples(&samples(patch, 2, 298), 1, 5);
    let once = samples(patch, 3, 7);
    assert_eq!(twice.attrs().get("data_id"), once.attrs().get("data_id"));
    let turned = samples(patch, 2, 298).transpose(&[]).unwrap();
    let after = samples(&turned, 1, 5);
    assert_ne!(after.attrs().get("data_id"), once.attrs().get("data_id"));
}

#[test]
fn a_read_patchs_coordinates_read_in_plain_types() {
    let patch = &scan(MSEED).unwrap()[0];
    let time = patch.coordinate("time").unwrap();
    assert_eq!(
        (time.kind(), time.len(), time.dims()),
        (LabelKind::Time, 300, &["time".into()][..])
    );
    let Some(Label::Duration(step)) = time.step().unwrap() else {
        panic!("a step of time");
    };
    let Some(Labels::Time(times)) = time.labels().unwrap() else {
        panic!("labels of time");
    };
    assert_eq!(Some(Label::Time(times[0])), time.start().unwrap());
    assert_eq!(times[1] - times[0], step);
    let station = patch.coordinate("station").unwrap();
    let texts = Labels::Text(vec!["STA1".into(), "STA2".into()]);
    assert_eq!(station.labels().unwrap(), Some(texts));
    let names: Vec<&str> = patch.coordinates().map(|c| c.name()).collect();
    assert_eq!((names[0], names[6]), ("seed_id", "time"), "{names:?}");
    let refused = patch.coordinate("depth").unwrap_err();
    assert_eq!(refused.kind(), Some(Kind::Coord));
    assert!(!patch.is_loaded());
}
