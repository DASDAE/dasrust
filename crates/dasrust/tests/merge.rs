//! Patches merged along a dimension with no Python, as
//! `spool.chunk(time=None)` merges them: contiguous members joined
//! whatever their order, a gap starting another output, an overlap kept
//! once, one output per kind; and the merges this crate declines, refused
//! with why.

use dasrust::{
    Attrs, Data, Error, Kind, Patch, Ratio, Value, exact_time, labels, manager, merge, range,
};

const T0: i64 = 1_700_000_000_000_000_000;
const STEP: i64 = 10_000_000;

/// A one-channel `(channel, time)` trace at `station` of `n` samples from
/// sample `start` of a 100 Hz grid, valued by their sample numbers.
fn trace(station: &str, start: i64, n: usize) -> Patch {
    let time = exact_time(T0 + start * STEP, Ratio::from(STEP as i128), n).unwrap();
    let coords = manager(
        &["channel", "time"],
        vec![
            ("channel", None, range(0i64, 1, 1, None).unwrap()),
            ("time", None, time),
            ("station", Some("channel"), labels(&[station]).unwrap()),
        ],
    )
    .unwrap();
    let values: Vec<f32> = (start..start + n as i64).map(|k| k as f32).collect();
    let data = Data::from_vec(values, vec![1, n]).unwrap();
    let attrs: Attrs = [
        ("tag", Value::from(station)),
        ("data_id", format!("{station}{start}").into()),
    ]
    .into_iter()
    .collect();
    Patch::new(data, coords, attrs).unwrap()
}

/// A `(distance,)` patch of `n` samples from `start`, a metre apart, in
/// `units`.
fn along(start: i64, n: usize, units: &str) -> Patch {
    let coords = manager(
        &["distance"],
        vec![("distance", None, range(start, 1, n, Some(units)).unwrap())],
    )
    .unwrap();
    let data = Data::from_vec(vec![0f32; n], vec![n]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

fn samples(patch: &Patch) -> Vec<f32> {
    patch.view::<f32>().unwrap().iter().copied().collect()
}

fn shapes(patches: &[Patch]) -> Vec<Vec<usize>> {
    patches.iter().map(|p| p.shape().to_vec()).collect()
}

#[test]
fn contiguous_members_join_in_time_order_unread() {
    let parts = [trace("A", 100, 50), trace("A", 0, 100), trace("A", 150, 10)];
    let out = merge(&parts, "time").unwrap();
    assert_eq!(shapes(&out), [[1, 160]]);
    assert!(!out[0].is_loaded());
    let expected: Vec<f32> = (0..160).map(|k| k as f32).collect();
    assert_eq!(samples(&out[0]), expected);
}

#[test]
fn a_gap_starts_another_output() {
    let parts = [trace("A", 0, 100), trace("A", 105, 10)];
    let out = merge(&parts, "time").unwrap();
    assert_eq!(shapes(&out), [[1, 100], [1, 10]]);
}

#[test]
fn an_overlap_is_kept_once() {
    let parts = [trace("A", 0, 100), trace("A", 90, 20)];
    let out = merge(&parts, "time").unwrap();
    let expected: Vec<f32> = (0..110).map(|k| k as f32).collect();
    assert_eq!(samples(&out[0]), expected);
}

#[test]
fn each_kind_merges_apart() {
    let parts = [
        trace("A", 0, 10),
        trace("B", 0, 10),
        trace("A", 10, 10),
        trace("B", 10, 5),
    ];
    let out = merge(&parts, "time").unwrap();
    assert_eq!(shapes(&out), [[1, 20], [1, 15]]);
    let stations: Vec<_> = out.iter().map(|p| p.attrs().get("tag").cloned()).collect();
    assert_eq!(stations, [Some("A".into()), Some("B".into())]);
}

#[test]
fn attrs_in_conflict_are_refused_as_dascore_refuses_them() {
    let a = trace("A", 0, 10).update_attrs([("gain", 1.0)]).unwrap();
    let b = trace("A", 10, 10).update_attrs([("gain", 2.0)]).unwrap();
    let error = merge(&[a, b], "time").unwrap_err();
    assert_eq!(error.kind(), Some(Kind::CoordMerge), "{error}");
}

#[test]
fn mixed_dtypes_are_declined() {
    let data = Data::from_vec((10..20).map(f64::from).collect(), vec![1, 10]).unwrap();
    let parts = [
        trace("A", 0, 10),
        trace("A", 10, 10).with_data(data).unwrap(),
    ];
    let error = merge(&parts, "time").unwrap_err();
    assert!(matches!(error, Error::Unmerged { .. }), "{error}");
}

#[test]
fn units_differing_as_text_are_declined() {
    let error = merge(&[along(0, 5, "m"), along(5, 5, "meter")], "distance").unwrap_err();
    assert!(matches!(error, Error::Unmerged { .. }), "{error}");
}
