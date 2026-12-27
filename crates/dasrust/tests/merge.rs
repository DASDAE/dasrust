//! A spool merged along a dimension with no Python, as
//! `spool.chunk(time=None)` merges one: contiguous members joined
//! whatever their order, a gap starting another output, an overlap kept
//! once, one output per kind, a selection's members merged as selected;
//! and the merges this crate declines, refused with why.
#![cfg(feature = "spool")]

use dasrust::{
    Attrs, Concatenate, Conflict, Coord, Data, End, Error, Kind, Label, Labels, MAX_SHIFT, Merge,
    Missing, Patch, Query, Range, Ratio, Result, Samples, Spool, Tolerance, Value, array,
    coordinate, exact_time, labels, manager, range,
};

const T0: i64 = 1_700_000_000_000_000_000;
const STEP: i64 = 10_000_000;

/// A one-channel `(channel, time)` trace at `station` of `n` samples from
/// sample `start` of a 100 Hz grid, valued by their sample numbers.
fn trace(station: &str, start: i64, n: usize) -> Patch {
    trace_at(station, start, n, 0)
}

/// `trace`, its samples `late` nanoseconds after their grid's.
fn trace_at(station: &str, start: i64, n: usize, late: i64) -> Patch {
    let time = exact_time(T0 + start * STEP + late, Ratio::from(STEP as i128), n).unwrap();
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

/// The members of a spool of these patches merged along `dim`.
fn merge(patches: &[Patch], dim: &str) -> Result<Vec<Patch>> {
    Spool::new(patches.to_vec())?.merge(dim)?.iter().collect()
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

/// The data ids dascore gives these merges after 1.0.0b1
/// (DASDAE/dascore#1880), of patches it holds with `trace`'s data ids.
#[test]
fn a_member_a_tenth_of_a_sample_late_moves_onto_the_grid_and_into_the_id() {
    let id = |parts: &[Patch]| {
        merge(parts, "time").unwrap()[0]
            .attrs()
            .get("data_id")
            .cloned()
    };
    let on = [trace("A", 0, 100), trace("A", 100, 100)];
    assert_eq!(id(&on), Some("7fe520aa12d1cee73f65005753eaaacb".into()));
    let late = [trace("A", 0, 100), trace_at("A", 100, 100, 1_000_000)];
    assert_eq!(id(&late), Some("07b704738281db32a7faa9ed0740b6e4".into()));
}

/// A descending distance whose first label is -0.0 merges from 0.0, as
/// dascore's index gives the bound back once it writes -0.0 as 0.0
/// (DASDAE/dascore#1834), and as 1.0.0b1's does on SQLite before 3.55.0;
/// its grid starts there (`docs/deviations.md`).
#[test]
fn a_distance_down_from_negative_zero_merges_from_zero() {
    let down = |start: f64, n: usize| {
        let distance = range(-start, -1.0, n, None).unwrap();
        let coords = manager(&["distance"], vec![("distance", None, distance)]).unwrap();
        Patch::new(
            Data::from_vec(vec![0f32; n], vec![n]).unwrap(),
            coords,
            Attrs::new(),
        )
        .unwrap()
    };
    let out = merge(&[down(0.0, 11), down(11.0, 8)], "distance").unwrap();
    let first = coordinate(out[0].coords(), "distance")
        .unwrap()
        .start()
        .unwrap();
    assert!(
        matches!(first, Some(Label::Float(x)) if x == 0.0 && x.is_sign_positive()),
        "{first:?}"
    );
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

/// A range of one channel states a step, which says nothing of it: patches of
/// that channel join with a step, with another one and without.
#[test]
fn a_step_of_one_label_keeps_no_patches_apart() {
    let one = |step: i64| range(0i64, step, 1, None).unwrap();
    let alone = || array(&[0i64], &[1], None).unwrap();
    let parts = |channels: [Coord; 3]| {
        let part = |(k, channel): (usize, Coord)| {
            let (first, rows) = (100 * k as i64, channel.size());
            let time = exact_time(T0 + first * STEP, Ratio::from(STEP as i128), 100).unwrap();
            let coords = vec![("channel", None, channel), ("time", None, time)];
            let values = (0..rows * 100).map(|j| (first + j as i64) as f32).collect();
            Patch::new(
                Data::from_vec(values, vec![rows, 100]).unwrap(),
                manager(&["channel", "time"], coords).unwrap(),
                Attrs::new(),
            )
            .unwrap()
        };
        channels
            .into_iter()
            .enumerate()
            .map(part)
            .collect::<Vec<_>>()
    };
    for channels in [
        [one(1), alone(), one(2)],
        [alone(), one(1), alone()],
        [one(3), one(2), one(1)],
    ] {
        let parts = parts(channels);
        let out = merge(&parts, "time").unwrap();
        assert_eq!(shapes(&out), [[1, 300]]);
        let expected: Vec<f32> = (0..300).map(|k| k as f32).collect();
        assert_eq!(samples(&out[0]), expected);
        let joined = Spool::new(parts).unwrap();
        let joined = joined.concatenate("time", &Concatenate::default()).unwrap();
        assert_eq!(joined.len().unwrap(), 1);
    }
    // another label, and the label twice, stay apart
    let twice = array(&[0i64, 0], &[2], None).unwrap();
    let other = array(&[1i64], &[1], None).unwrap();
    let out = merge(&parts([one(1), twice, other]), "time").unwrap();
    assert_eq!(shapes(&out), [[1, 100], [2, 100], [1, 100]]);
    // as do labels that a float64 does not tell apart
    let event = |k: i64| range((1 << 53) + k, 4, 1, None).unwrap();
    let parts = parts([event(0), event(1), event(2)]);
    assert_eq!(merge(&parts, "time").unwrap().len(), 3);
    let joined = Spool::new(parts).unwrap();
    let joined = joined.concatenate("time", &Concatenate::default()).unwrap();
    assert_eq!(joined.len().unwrap(), 3);
}

/// The files of one station join after a selection, whatever other stations
/// each of them holds, numbered evenly or not.
#[test]
fn a_station_selected_merges_whatever_was_beside_it() {
    let numbered = |stations: &[&str], start: i64, numbers: &[i64]| {
        let patch = network(stations, start, 100, 0);
        let channel = array(numbers, &[numbers.len()], None).unwrap();
        let time = patch.coords().coord("time").unwrap().clone();
        let coords = vec![
            ("channel", None, channel),
            ("time", None, time),
            ("station", Some("channel"), labels(stations).unwrap()),
        ];
        let coords = manager(&["channel", "time"], coords).unwrap();
        Patch::new(patch.data().clone(), coords, Attrs::new()).unwrap()
    };
    let spool = Spool::new([
        numbered(&["A", "B"], 0, &[0, 1]),
        numbered(&["A"], 100, &[0]),
        numbered(&["A", "C", "D"], 200, &[0, 3, 7]),
    ]);
    let kept = spool
        .and_then(|spool| spool.select(&[("station", Query::Equal("A".into()))]))
        .unwrap();
    let out: Vec<Patch> = (kept.merge("time").unwrap().iter())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(held(&out), [("A".to_string(), 300, 65_000.0, 65_299.0)]);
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
    let named = |o: &Option<String>| o.as_deref() == Some("data id \"A0\"");
    assert!(
        matches!(&error, Error::Unmerged { output, .. } if named(output)),
        "{error}"
    );
}

#[test]
fn an_output_that_cannot_merge_is_refused_only_where_read() {
    let data = Data::from_vec((10..20).map(f64::from).collect(), vec![1, 10]).unwrap();
    let parts = [
        trace("A", 0, 10),
        trace("A", 10, 10).with_data(data).unwrap(),
        trace("B", 0, 10),
        trace("B", 10, 10),
    ];
    let merged = Spool::new(parts).unwrap().merge("time").unwrap();
    assert_eq!(merged.len().unwrap(), 2);
    let read: Vec<Result<Patch>> = merged.iter().collect();
    assert!(
        matches!(&read[0], Err(Error::Unmerged { .. })),
        "{:?}",
        read[0]
    );
    assert_eq!(read[1].as_ref().unwrap().shape(), [1, 20]);
    assert!(merged.get(0).is_err());
    assert_eq!(merged.get(1).unwrap().shape(), [1, 20]);
}

#[test]
fn a_merged_spool_selects_and_merges_again() {
    let parts = [trace("A", 10, 10), trace("A", 0, 10), trace("B", 0, 10)];
    let merged = Spool::new(parts).unwrap().merge("time").unwrap();
    let id = |p: &Patch| p.attrs().get("data_id").cloned();
    let outs: Vec<Patch> = merged.iter().collect::<Result<_>>().unwrap();
    let again: Vec<Patch> = (merged.merge("time").unwrap().iter())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(
        again.iter().map(id).collect::<Vec<_>>(),
        outs.iter().map(id).collect::<Vec<_>>()
    );
    let b = merged.select(&[("tag", Query::Equal("B".into()))]).unwrap();
    assert_eq!(b.len().unwrap(), 1);
    let time = Range::times(T0 + 5 * STEP, T0 + 14 * STEP);
    let cut = merged.select(&[("time", Query::Range(time))]).unwrap();
    assert_eq!(shapes(&cut.load_all().unwrap()), [[1, 10], [1, 5]]);
}

/// A merged spool selected and merged again plans over the first merge's
/// members, as dascore does (`collapse_working_df`): the member holding an
/// attr that would refuse the first output is left out, and the second
/// merge reads.
#[test]
fn a_merge_again_plans_over_the_first_merges_members() {
    let held = |start: i64, units: &str| {
        let mut attrs = trace("A", start, 3).attrs().clone();
        attrs.insert("channel_units", Value::from(units));
        let p = trace("A", start, 3);
        Patch::new(p.data().clone(), p.coords().clone(), attrs).unwrap()
    };
    let merged = Spool::new([held(0, "a"), held(3, "b")])
        .unwrap()
        .merge("time")
        .unwrap();
    assert!(merged.get(0).is_err());
    let time = Range::times(T0, T0 + 2 * STEP);
    let cut = merged.select(&[("time", Query::Range(time))]).unwrap();
    let [out] = <[Patch; 1]>::try_from(cut.merge("time").unwrap().load_all().unwrap()).unwrap();
    assert_eq!(out.shape(), [1, 3]);
}

/// A coordinate riding time in units spelled two ways joins, as dascore
/// compares the quantities, by their scale too: `Hz` beside `1/s`, but not
/// `m` beside `km`; one stating no units stays apart from one stating
/// them.
#[test]
fn riders_in_units_spelled_two_ways_join() {
    let ridden = |start: i64, units: Option<&str>| {
        let p = trace("A", start, 10);
        let time = exact_time(T0 + start * STEP, Ratio::from(STEP as i128), 10).unwrap();
        let coords = manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 1, None).unwrap()),
                ("time", None, time),
                (
                    "label",
                    Some("time"),
                    range(start as f64, 1.0, 10, units).unwrap(),
                ),
            ],
        )
        .unwrap();
        Patch::new(p.data().clone(), coords, p.attrs().clone()).unwrap()
    };
    let [out] = <[Patch; 1]>::try_from(
        merge(&[ridden(0, Some("m")), ridden(10, Some("meter"))], "time").unwrap(),
    )
    .unwrap();
    assert_eq!(out.shape(), [1, 20]);
    let label = coordinate(out.coords(), "label").unwrap();
    assert_eq!(label.units(), Some("m"));
    let apart = merge(&[ridden(0, Some("m")), ridden(10, None)], "time");
    assert!(
        matches!(&apart, Err(e) if e.kind() == Some(Kind::CoordMerge)),
        "{apart:?}"
    );
    // as dascore 1.0.0b1 joins them, or refuses them; those the core leaves
    // to pint (a magnitude, an offset) compare as text (`docs/deviations.md`)
    let pairs = [
        ("Hz", "1/s", true),
        ("1/s", "Hz", true),
        ("kHz", "1/ms", true),
        ("m/m", "dimensionless", true),
        ("radian", "dimensionless", true),
        ("m/s", "meter/second", true),
        ("ft", "foot", true),
        ("m", "km", false),
        ("m", "ft", false),
        ("mHz", "Hz", false),
        ("m", "s", false),
        ("percent", "dimensionless", false),
        ("km", "1000 m", false),
        ("2 m", "2 meter", false),
        ("degC", "celsius", false),
        ("2 m", "2 m", true),
    ];
    let mut wrong = vec![];
    for (a, b, joins) in pairs {
        let out = merge(&[ridden(0, Some(a)), ridden(10, Some(b))], "time");
        let joined = match &out {
            Ok(out) => shapes(out) == [[1, 20]],
            Err(e) if e.kind() == Some(Kind::CoordMerge) => false,
            Err(e) => panic!("{a} beside {b}: {e}"),
        };
        if joined != joins {
            wrong.push((a, b));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A grid in units spelled out joins the id as dascore spells the
/// quantity it reads again from dascore's spelling of them, `[1, "m"]` for
/// "meter", `[1, ""]` for "m/m" (spelled "dimensionless") and `[2, "m"]`
/// for "2 m": dascore 1.0.0b1's ids for these members, whose second moves
/// onto the grid.
#[test]
fn a_grid_in_units_spelled_out_joins_the_id_abbreviated() {
    let ids = [
        ("meter", "b4b4f55c65f8e73f4f3fd7ec29108147"),
        ("m/m", "0d79081fb7d3d7cfa834fee32f644aaa"),
        ("dimensionless", "0d79081fb7d3d7cfa834fee32f644aaa"),
        ("2 m", "a2968689e70896edb0ddaf4ceadd4696"),
        ("0.5 m", "2bce23abc181a3f77ac7dc826dd326a2"),
        ("m/s", "bd0f96e4634dd43954420003b6a187f4"),
        ("Hz", "a210d94a7ae19378816c6ea4fdd6361c"),
        ("1/s", "fa4b125cbd59e333002e028a6440a1ec"),
        ("m**0.5", "db608e6570a9e4291e23bbe144d34ddc"),
    ];
    let mut wrong = vec![];
    for (units, id) in ids {
        let got = regridded_id(units);
        if got.as_deref() != Some(id) {
            wrong.push((units, got));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A grid in units whose quantity only pint can say, a magnitude the
/// units make (`km/2`, `[0.5, "km"]` in dascore), is declined where its id
/// would hold it, and merges where its labels stay or the members name no
/// data.
#[test]
fn a_grid_in_units_only_pint_reads_is_declined_where_its_id_needs_them() {
    for units in ["km/2", "m*2"] {
        let Err(Error::Unmerged { why, .. }) = regridded(units, true) else {
            panic!("{units} declined");
        };
        assert!(why.contains("cannot read"), "{why}");
        assert_eq!(shapes(&regridded(units, false).unwrap()), [[10]]);
        let on_grid = [along(0, 5, units), along(5, 5, units)];
        assert_eq!(shapes(&merge(&on_grid, "distance").unwrap()), [[10]]);
    }
}

/// The data id of a merge of two distances in `units`, the second moved
/// onto the first's grid.
fn regridded_id(units: &str) -> Option<String> {
    let [out] = <[Patch; 1]>::try_from(regridded(units, true).unwrap()).unwrap();
    match out.attrs().get("data_id") {
        Some(Value::Str(id)) => Some(id.to_string()),
        _ => None,
    }
}

/// Two distances in `units` merged, the second moved onto the first's
/// grid, each naming its data where `named`.
fn regridded(units: &str, named: bool) -> Result<Vec<Patch>> {
    let at = |start: f64, k: usize| {
        let distance = range(start, 1.0, 5, Some(units)).unwrap();
        let coords = manager(&["distance"], vec![("distance", None, distance)]).unwrap();
        let attrs: Attrs = [
            ("data_id", Value::from(format!("id{k}"))),
            ("origin_id", Value::from(format!("o{k}"))),
        ]
        .into_iter()
        .filter(|_| named)
        .collect();
        Patch::new(
            Data::from_vec(vec![0f32; 5], vec![5]).unwrap(),
            coords,
            attrs,
        )
        .unwrap()
    };
    merge(&[at(0.0, 0), at(5.1, 1)], "distance")
}

#[test]
fn units_spelled_two_ways_merge_as_one() {
    let out = merge(&[along(5, 5, "meter"), along(0, 5, "m")], "distance").unwrap();
    assert_eq!(shapes(&out), [[10]]);
}

#[test]
fn only_an_output_whose_members_would_be_converted_is_declined() {
    let merged = Spool::new([along(0, 5, "m"), along(5, 5, "ft")]).unwrap();
    let read: Vec<Result<Patch>> = merged.merge("distance").unwrap().iter().collect();
    let converted =
        |r: &Result<Patch>| matches!(r, Err(Error::Unmerged { why, .. }) if why.contains("\"ft\""));
    assert_eq!(read.iter().filter(|r| converted(r)).count(), 1, "{read:?}");
    assert_eq!(
        read.iter()
            .filter_map(|r| r.as_ref().ok())
            .map(|p| p.shape().to_vec())
            .collect::<Vec<_>>(),
        [[5]]
    );
}

#[test]
fn a_selections_members_merge_as_selected() {
    let spool = Spool::new([trace("A", 0, 100), trace("A", 100, 100)]).unwrap();
    let time = Range::times(T0 + 50 * STEP, T0 + 149 * STEP);
    let selected = spool.select(&[("time", Query::Range(time))]).unwrap();
    let merged = selected.merge("time").unwrap();
    assert_eq!(merged.len().unwrap(), 1);
    let expected: Vec<f32> = (50..150).map(|k| k as f32).collect();
    assert_eq!(samples(&merged.get(0).unwrap()), expected);
}

#[test]
fn members_a_selection_empties_are_left_out() {
    let spool = Spool::new([trace("A", 0, 100), trace("A", 100, 50)]).unwrap();
    let selected = spool
        .iselect(&[("time", Samples::Range(Some(50), Some(99)))])
        .unwrap();
    let merged = selected.merge("time").unwrap();
    assert_eq!(merged.len().unwrap(), 1);
    assert_eq!(merged.get(0).unwrap().shape(), [1, 49]);
}

/// `(channel, time)` channels `first..first + 2` coded `codes` along
/// `channel`.
fn coded(first: i64, codes: [&str; 2]) -> Patch {
    coded_at(first, 0, codes)
}

/// `coded`, its ten samples from sample `start` of the grid.
fn coded_at(first: i64, start: i64, codes: [&str; 2]) -> Patch {
    let time = exact_time(T0 + start * STEP, Ratio::from(STEP as i128), 10).unwrap();
    let coords = manager(
        &["channel", "time"],
        vec![
            ("channel", None, range(first, 1, 2, None).unwrap()),
            ("time", None, time),
            ("station", Some("channel"), labels(&codes).unwrap()),
        ],
    )
    .unwrap();
    Patch::new(
        Data::from_vec(vec![0f32; 20], vec![2, 10]).unwrap(),
        coords,
        Attrs::new(),
    )
    .unwrap()
}

#[test]
fn members_a_text_selection_trims_merge_as_trimmed() {
    let parts = [coded_at(0, 10, ["A", "B"]), coded_at(0, 0, ["A", "B"])];
    let spool = Spool::new(parts).unwrap();
    let a = spool
        .select(&[("station", Query::Equal("A".into()))])
        .unwrap();
    let out: Vec<Patch> = a
        .merge("time")
        .unwrap()
        .iter()
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(shapes(&out), [[1, 20]]);
}

#[test]
fn coordinates_riding_the_dimension_join_beside_it() {
    let out = merge(&[coded(2, ["C", "DDD"]), coded(0, ["A", "B"])], "channel").unwrap();
    assert_eq!(shapes(&out), [[4, 10]]);
    let station = coordinate(out[0].coords(), "station")
        .unwrap()
        .labels()
        .unwrap();
    let expected = ["A", "B", "C", "DDD"].map(String::from).to_vec();
    assert_eq!(station, Some(Labels::Text(expected)));
}

#[test]
fn coordinates_riding_the_dimension_in_two_units_are_refused() {
    let ridden = |start: i64, units: &str| {
        let time = exact_time(T0 + start * STEP, Ratio::from(STEP as i128), 10).unwrap();
        let coords = manager(
            &["time"],
            vec![
                ("time", None, time),
                (
                    "label",
                    Some("time"),
                    range(start, 1, 10, Some(units)).unwrap(),
                ),
            ],
        )
        .unwrap();
        Patch::new(
            Data::from_vec(vec![0f32; 10], vec![10]).unwrap(),
            coords,
            Attrs::new(),
        )
        .unwrap()
    };
    let error = merge(&[ridden(0, "m"), ridden(10, "ft")], "time").unwrap_err();
    assert_eq!(error.kind(), Some(Kind::CoordMerge), "{error}");
}

/// Windows of a MiniSEED file read and merged unread: the file's samples
/// again, under ids made as dascore 1.0.0b1 makes them. A read's ids follow
/// the file's path and modification time, so the merged ones are checked
/// against each other: one id whatever order the windows come in, and an
/// overlap's that of the window its trim leaves.
#[cfg(feature = "readers")]
#[test]
fn windows_of_a_file_merge_into_its_samples() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/mseed_small.mseed"
    );
    let [whole] = <[Patch; 1]>::try_from(dasrust::read(path).unwrap()).unwrap();
    let t0 = 1_704_164_645_500_000_000;
    let merged = |bounds: &[(i64, i64)]| {
        let windows: Vec<Patch> = (bounds.iter())
            .map(|&(a, b)| {
                let range = Range::times(t0 + a * STEP, t0 + b * STEP);
                whole.select(&[("time", Query::Range(range))]).unwrap()
            })
            .collect();
        let [out] = <[Patch; 1]>::try_from(merge(&windows, "time").unwrap()).unwrap();
        out
    };
    let id = |bounds: &[(i64, i64)]| merged(bounds).attrs().get("data_id").cloned();
    let expected = whole.load().unwrap();
    for bounds in [
        [(200, 299), (0, 99), (100, 199)].as_slice(),
        &[(100, 299), (0, 149)],
    ] {
        let out = merged(bounds);
        assert!(!out.is_loaded());
        assert_eq!(out.view::<i32>().unwrap(), expected.view::<i32>().unwrap());
    }
    let ordered = id(&[(0, 99), (100, 199), (200, 299)]);
    assert!(ordered.is_some());
    assert_eq!(id(&[(200, 299), (0, 99), (100, 199)]), ordered);
    assert_eq!(id(&[(100, 299), (0, 149)]), id(&[(0, 149), (150, 299)]));
}

/// The members merged along time by these options.
fn merge_by(patches: &[Patch], options: &Merge) -> Result<Vec<Patch>> {
    Spool::new(patches.to_vec())?
        .merge_with("time", options)?
        .iter()
        .collect()
}

/// `merge` is `merge_with` dascore's defaults, which no option set changes.
#[test]
fn a_merge_is_one_by_the_default_options() {
    let parts = [trace("A", 0, 10), trace("A", 10, 10), trace("B", 20, 10)];
    let by_default = merge_by(&parts, &Merge::default()).unwrap();
    assert_eq!(shapes(&by_default), shapes(&merge(&parts, "time").unwrap()));
    let stated = Merge::default()
        .group(["tag"])
        .on_missing_dim(Missing::Raise)
        .max_shift(MAX_SHIFT.0);
    assert_eq!(
        shapes(&merge_by(&parts, &stated).unwrap()),
        [[1, 20], [1, 10]]
    );
}

/// A `(channel, time)` patch of these stations' channels, with no attrs: `n`
/// samples from sample `start` of a 100 Hz grid, `late` nanoseconds after
/// it, each valued by its sample number and its station.
fn network(stations: &[&str], start: i64, n: usize, late: i64) -> Patch {
    let time = exact_time(T0 + start * STEP + late, Ratio::from(STEP as i128), n).unwrap();
    let channel = range(0i64, 1, stations.len(), None).unwrap();
    let coords = vec![
        ("channel", None, channel),
        ("time", None, time),
        ("station", Some("channel"), labels(stations).unwrap()),
    ];
    let valued = |station: &&str| {
        let base = 1000 * i64::from(station.as_bytes()[0]);
        (start..start + n as i64).map(move |k| (base + k) as f32)
    };
    let values: Vec<f32> = stations.iter().flat_map(valued).collect();
    Patch::new(
        Data::from_vec(values, vec![stations.len(), n]).unwrap(),
        manager(&["channel", "time"], coords).unwrap(),
        Attrs::new(),
    )
    .unwrap()
}

/// The stations of each patch and the first and last of its samples.
fn held(patches: &[Patch]) -> Vec<(String, usize, f32, f32)> {
    let one = |patch: &Patch| {
        let station = patch.coordinate("station").unwrap().labels().unwrap();
        let Some(Labels::Text(names)) = station else {
            panic!("text");
        };
        let values = samples(patch);
        let n = patch.shape()[1];
        (names.concat(), n, values[0], *values.last().unwrap())
    };
    patches.iter().map(one).collect()
}

/// Stations that start within a fifth of a step of each other, or half a
/// second apart, each merge whole, as their labels tell them apart (#41).
#[test]
fn stations_merge_apart_by_their_labels() {
    let stations = [("A", 0), ("B", 2_000_000), ("C", 500_000_000)];
    let halves = [0, 100];
    let parts: Vec<Patch> = (halves.iter())
        .flat_map(|&from| stations.map(|(name, late)| network(&[name], from, 100, late)))
        .collect();
    let by = Merge::default().group(["station"]);
    let out = merge_by(&parts, &by).unwrap();
    assert!(out.iter().all(|patch| !patch.is_loaded()));
    let expected = [("A", 65_000.0), ("B", 66_000.0), ("C", 67_000.0)]
        .map(|(name, first)| (name.to_string(), 200, first, first + 199.0));
    assert_eq!(held(&out), expected);
    // and merged again, over the first merge's members
    let again = Spool::new(parts.clone())
        .and_then(|spool| spool.merge_with("time", &by)?.merge_with("time", &by))
        .unwrap();
    let again: Vec<Patch> = again.iter().collect::<Result<_>>().unwrap();
    assert_eq!(held(&again), expected);
}

/// The labels of a patch count as one: those of other stations between the
/// same first and last, in another order, or fewer, stay apart.
#[test]
fn patches_of_several_stations_merge_by_all_their_labels() {
    let by = Merge::default().group(["station"]);
    let merged = |then: &[&str]| {
        let parts = [
            network(&["A", "B", "D"], 0, 100, 0),
            network(then, 100, 100, 0),
        ];
        shapes(&merge_by(&parts, &by).unwrap())
    };
    assert_eq!(merged(&["A", "B", "D"]), [[3, 200]]);
    for other in [["A", "C", "D"], ["B", "A", "D"]] {
        assert_eq!(merged(&other), [[3, 100], [3, 100]]);
    }
    assert_eq!(merged(&["A", "D"]), [[3, 100], [2, 100]]);
    // a selection's labels are those it keeps
    let parts = [
        network(&["A", "B", "D"], 0, 100, 0),
        network(&["A", "B", "C"], 100, 100, 0),
    ];
    let spool = Spool::new(parts).unwrap();
    for (last, shape) in [(1, vec![vec![2, 200]]), (2, vec![vec![3, 100]; 2])] {
        let rows = Query::Range(Range::new(End::Int(0), End::Int(last)));
        for kept in [
            spool.select(&[("channel", rows)]),
            spool.iselect(&[("channel", Samples::Range(Some(0), Some(last + 1)))]),
        ] {
            let kept = kept.unwrap().merge_with("time", &by).unwrap();
            let kept: Vec<Patch> = kept.iter().collect::<Result<_>>().unwrap();
            assert_eq!(shapes(&kept), shape);
        }
    }
}

/// Labels and attrs may be named together; an attr that is not named is one
/// members must agree on, as ever.
#[test]
fn labels_and_attrs_group_together() {
    let shot = |patch: Patch, k: i64| patch.update_attrs([("shot", k)]).unwrap();
    let parts = [
        shot(network(&["A"], 0, 100, 0), 1),
        shot(network(&["A"], 100, 100, 0), 1),
        shot(network(&["A"], 200, 100, 0), 2),
    ];
    let out = merge_by(&parts, &Merge::default().group(["shot", "station"])).unwrap();
    assert_eq!(shapes(&out), [[1, 200], [1, 100]]);
    let out = merge_by(&parts, &Merge::default().group(["station"]));
    assert!(out.unwrap_err().to_string().contains("shot"));
    // a coordinate's labels are text, and along a dimension not merged
    for (name, why) in [
        ("channel", "do not exist"),
        ("station", "lies along 'channel'"),
    ] {
        let spool = Spool::new(parts.clone()).unwrap();
        let refused = spool.merge_with("channel", &Merge::default().group([name]));
        let refused = refused.map(|_| ()).unwrap_err();
        assert_eq!(refused.kind(), Some(Kind::InvalidSpoolQuery));
        assert!(refused.to_string().contains(why), "{refused}");
    }
}

/// A patch without the merged dimension is refused for that, or left out,
/// though a coordinate it holds by the group's name is no text.
#[test]
fn a_patch_without_the_dimension_is_asked_for_no_station() {
    let numbers = || array(&[0.0, 1.0], &[2], None).unwrap();
    let coords = vec![
        ("x", None, numbers()),
        ("time", Some("x"), numbers()),
        ("station", Some("x"), numbers()),
    ];
    let other = Patch::new(
        Data::from_vec(vec![0f32; 2], vec![2]).unwrap(),
        manager(&["x"], coords).unwrap(),
        Attrs::new(),
    );
    let parts = [
        network(&["A"], 0, 100, 0),
        network(&["A"], 100, 100, 0),
        other.unwrap(),
    ];
    let by = Merge::default().group(["station"]);
    let refused = merge_by(&parts, &by).unwrap_err().to_string();
    assert!(refused.contains("lack this dimension"), "{refused}");
    let out = merge_by(&parts, &by.on_missing_dim(Missing::Drop)).unwrap();
    assert_eq!(shapes(&out), [[1, 200]]);
}

/// A merge by stations of a merge by stations, after a selection by
/// samples, whose outputs' rows do not state the stations it keeps.
#[test]
fn stations_merge_again_after_a_selection_by_samples() {
    let parts = [
        network(&["A", "B"], 0, 100, 0),
        network(&["C", "B"], 0, 100, 2_000_000),
        network(&["A", "B"], 100, 100, 0),
    ];
    let by = Merge::default().group(["station"]);
    let spool = Spool::new(parts).unwrap();
    let first = spool
        .iselect(&[("channel", Samples::Range(Some(0), Some(1)))])
        .unwrap();
    let once = first.merge_with("time", &by).unwrap();
    for merged in [once.clone(), once.merge_with("time", &by).unwrap()] {
        let merged: Vec<Patch> = merged.iter().collect::<Result<_>>().unwrap();
        let expected = [("A", 200, 65_000.0), ("C", 100, 67_000.0)]
            .map(|(name, n, first)| (name.to_string(), n, first, first + n as f32 - 1.0));
        assert_eq!(held(&merged), expected);
    }
}

/// A seam a step and a third wide joins under a `max_shift` past a third,
/// or a tolerance of two steps; a gap of a sample needs that tolerance.
#[test]
fn seams_join_by_max_shift_and_tolerance() {
    let late = [trace("A", 0, 10), trace_at("A", 10, 10, STEP / 3)];
    assert_eq!(shapes(&merge(&late, "time").unwrap()), [[1, 10], [1, 10]]);
    let shifted = merge_by(&late, &Merge::default().max_shift(0.4)).unwrap();
    assert_eq!(shapes(&shifted), [[1, 20]]);
    let gapped = [trace("A", 0, 10), trace("A", 11, 10)];
    let tolerated = merge_by(&gapped, &Merge::default().tolerance(Tolerance::Steps(2.0)));
    assert_eq!(shapes(&tolerated.unwrap()), [[1, 20]]);
}

/// A patch of `n` samples `step` apart, of nanoseconds over `den`, from
/// `first` on.
fn stepped(first: i64, (step, den): (i64, i64), n: usize) -> Patch {
    let time = exact_time(first, Ratio::new(step.into(), den.into()), n).unwrap();
    let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
    Patch::new(
        Data::from_vec(vec![0f32; n], vec![n]).unwrap(),
        coords,
        Attrs::new(),
    )
    .unwrap()
}

/// The times of a patch in nanoseconds.
fn times(patch: &Patch) -> Vec<i64> {
    match patch.coordinate("time").unwrap().labels().unwrap() {
        Some(Labels::Time(times)) => times,
        other => panic!("{other:?}"),
    }
}

/// The spool of these patches merged under a `max_drift`, and the most its
/// patches' times are off their members', in nanoseconds, each member
/// following the one before in the order given.
fn drifted(parts: &[Patch], most: Option<f64>) -> (Spool, Vec<i64>) {
    let mut options = Merge::default();
    options.max_drift = most;
    let merged = Spool::new(parts.to_vec())
        .unwrap()
        .merge_with("time", &options)
        .unwrap();
    let own: Vec<i64> = parts.iter().flat_map(times).collect();
    let mut from = 0;
    let off = merged.iter().map(|patch| {
        let times = times(&patch.unwrap());
        let here = &own[from..from + times.len()];
        from += times.len();
        let off = times.iter().zip(here).map(|(a, b)| (a - b).abs());
        off.max().unwrap()
    });
    let off = off.collect();
    (merged, off)
}

/// Two days of one clock, each file's step fitted to its own drift: one
/// patch where a step of movement is allowed,
/// and two where less is than any one step needs.
#[test]
fn files_of_a_clock_that_drifts_join_within_a_max_drift() {
    const DAY: usize = 100_000;
    // the first gains 2 samples in a day, the second 4
    let (one, two) = ((STEP * 99_998, 100_000), (STEP * 99_996, 100_000));
    let first = stepped(T0, one, DAY);
    let then = T0 + STEP * 99_998;
    let days = [first, stepped(then, two, DAY)];
    let (merged, off) = drifted(&days, Some(1.0));
    assert_eq!(merged.len().unwrap(), 1);
    // the one even step is off most where the files meet, by half of the
    // two samples their drifts differ by
    let shift = off[0] as f64 / STEP as f64;
    assert!((0.99..1.000001).contains(&shift), "{shift}");
    // no one step keeps every label within 0.6 of a step
    let (merged, off) = drifted(&days, Some(0.6));
    assert_eq!(merged.len().unwrap(), 2);
    assert_eq!(off, [0, 0]);
    // one does within 0.8, though the even one does not
    let (merged, off) = drifted(&days, Some(0.8));
    assert_eq!(merged.len().unwrap(), 1);
    assert!(off[0] <= 8 * STEP / 10 + 1, "{off:?}");
    // dascore's rule joins them whatever it moves
    assert_eq!(drifted(&days, None).0.len().unwrap(), 1);
}

/// The bound counts over a whole patch: 99 Hz after 100 Hz joins for as
/// many samples as it lets labels move, and parts close in drift join until
/// their sum passes it.
#[test]
fn a_max_drift_counts_over_the_whole_patch() {
    let rates = |n: usize| {
        let then = T0 + STEP * n as i64;
        [
            stepped(T0, (STEP, 1), n),
            stepped(then, (1_000_000_000, 99), n),
        ]
    };
    let count = |parts: &[Patch], most| drifted(parts, most).0.len().unwrap();
    let moved = drifted(&rates(1000), None).1[0] as f64 / STEP as f64;
    assert!((5.0..5.1).contains(&moved), "{moved}");
    assert_eq!(count(&rates(1000), Some(1.0)), 2);
    assert_eq!(count(&rates(20), Some(1.0)), 1);
    // each a fifth of a step after the one before ends, all on 100 Hz
    let late = |k: i64| stepped(T0 + k * (100 * STEP + STEP / 5), (STEP, 1), 100);
    let parts: Vec<Patch> = (0..6).map(late).collect();
    for (most, sizes) in [
        (None, vec![600]),
        (Some(0.2), vec![600]),
        (Some(0.05), vec![100; 6]),
        (Some(0.0), vec![100; 6]),
        (Some(f64::INFINITY), vec![600]),
    ] {
        let (merged, off) = drifted(&parts, most);
        let found: Vec<usize> = merged.iter().map(|p| p.unwrap().shape()[0]).collect();
        assert_eq!(found, sizes, "{most:?}");
        let most = most.unwrap_or(1.0).min(1.0) * STEP as f64 + 1.0;
        assert!(off.iter().all(|&ns| ns as f64 <= most), "{off:?}");
    }
    // along numbers too, and a gap a tolerance closes is movement as well
    let far = [along(0, 10, "m"), along(11, 10, "m")];
    let gapped = |most| {
        let options = Merge::default().tolerance(Tolerance::Steps(2.0));
        let options = options.max_drift(most);
        let merged = Spool::new(far.to_vec())?.merge_with("distance", &options)?;
        merged.iter().collect::<Result<Vec<_>>>()
    };
    assert_eq!(shapes(&gapped(1.0).unwrap()), [[20]]);
    assert_eq!(shapes(&gapped(0.2).unwrap()), [[10], [10]]);
    // a member of two runs counts with both
    let marks = |text: &[&str]| ("mark", Some("time"), labels(text).unwrap());
    let time = exact_time(T0, Ratio::from(STEP as i128), 7).unwrap();
    let marked = vec![
        ("time", None, time),
        marks(&["Y", "Y", "N", "Y", "Y", "Y", "Y"]),
    ];
    let data = Data::from_vec(vec![0f32; 7], vec![7]).unwrap();
    let marked = Patch::new(data, manager(&["time"], marked).unwrap(), Attrs::new()).unwrap();
    let kept = marked
        .select(&[("mark", Query::Equal("Y".into()))])
        .unwrap();
    assert_eq!(kept.shape(), [6]);
    let options = Merge::default()
        .tolerance(Tolerance::Steps(2.0))
        .max_drift(1.0);
    let merged = Spool::new([kept.clone()])
        .unwrap()
        .merge_with("time", &options)
        .unwrap();
    let after = times(&merged.get(0).unwrap());
    let off = (times(&kept).into_iter().zip(after)).map(|(a, b)| (a - b).abs());
    // half a step of the merged grid, whose six labels cover six steps
    assert_eq!(off.max(), Some(STEP * 6 / 5 / 2));
    for wrong in [-1.0, f64::NAN] {
        let message = gapped(wrong).unwrap_err().to_string();
        assert!(message.contains("max_drift must be a number of steps"));
    }
}

/// Whatever the members' steps, lengths and seams, no label of a merged
/// patch is further from its member's than the bound.
#[test]
fn a_max_drift_holds_for_any_members() {
    let mut state = 7u64;
    let mut random = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut joined = 0;
    for _ in 0..300 {
        let most = [0.05, 0.2, 0.5, 1.0, 2.5][random(5) as usize];
        let spread = [10, 1_000, 100_000][random(3) as usize];
        let mut start = T0;
        let mut parts = vec![];
        for _ in 0..2 + random(6) {
            let step = STEP + random(2 * spread) as i64 - spread as i64;
            let n = 1 + random(400);
            // (up to a tenth of a step off where the one before it ends)
            let late = random(2_000_000) as i64 - 1_000_000;
            start += if parts.is_empty() { 0 } else { late };
            parts.push(stepped(start, (step, 1), n as usize));
            start += step * n as i64;
        }
        let (merged, off) = drifted(&parts, Some(most));
        joined += parts.len() - merged.len().unwrap();
        for (patch, off) in merged.iter().zip(off) {
            let times = times(&patch.unwrap());
            let count = (times.len() - 1).max(1) as f64;
            let step = (times.last().unwrap() - times[0]) as f64 / count;
            let step = if step > 0.0 { step } else { STEP as f64 };
            // (a label is a whole nanosecond)
            assert!(off as f64 <= most * step + 2.0, "{off} past {most}");
        }
    }
    assert!(joined > 300, "{joined}");
}

/// A section of a cable: channels at these distances, each sample saying
/// which channel it is.
fn section(at: &[f64], from: usize) -> Patch {
    let distance = array(at, &[at.len()], Some("m")).unwrap();
    let coords = manager(&["distance"], vec![("distance", None, distance)]).unwrap();
    let channels: Vec<f64> = (from..from + at.len()).map(|k| k as f64).collect();
    let data = Data::from_vec(channels, vec![at.len()]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

/// `n` channels `step` apart from `start`, the first of them number `from`.
fn cable(start: f64, step: f64, n: usize, from: usize) -> Patch {
    let at: Vec<f64> = (0..n).map(|k| start + step * k as f64).collect();
    section(&at, from)
}

/// The channels of merged patches, in their order.
fn channels(patches: &[Patch]) -> Vec<usize> {
    let of = |p: &Patch| {
        p.view::<f64>()
            .unwrap()
            .iter()
            .map(|k| *k as usize)
            .collect()
    };
    patches
        .iter()
        .flat_map(|p| -> Vec<usize> { of(p) })
        .collect()
}

/// The labels of merged patches along `distance`, in their order.
fn distances(patches: &[Patch]) -> Vec<f64> {
    let of = |p: &Patch| match coordinate(p.coords(), "distance")
        .unwrap()
        .labels()
        .unwrap()
    {
        Some(Labels::Float(at)) => at,
        Some(Labels::Int(at)) => at.into_iter().map(|x| x as f64).collect(),
        other => panic!("{other:?}"),
    };
    patches.iter().flat_map(of).collect()
}

/// Merges along `distance`, each output loaded, so that the next plans over
/// what this one made.
fn joined(patches: &[Patch], how: &Merge) -> Vec<Patch> {
    let merged = Spool::new(patches.to_vec()).unwrap();
    let merged = merged.merge_with("distance", how).unwrap();
    merged.iter().map(|p| p.unwrap().load().unwrap()).collect()
}

/// Sections of a cable whose channels lie 1 m and 1.04 m apart stay apart by
/// default, as no clock drifts there: on one grid the channel at 1,000 m
/// was said to be at 1,019.99 m.
#[test]
fn sections_of_other_spacings_stay_apart() {
    for sign in [1.0, -1.0] {
        let parts = [
            cable(0.0, sign, 1000, 0),
            cable(1000.0 * sign, 1.04 * sign, 1000, 1000),
        ];
        let own = distances(&parts);
        let mut apart = joined(&parts, &Merge::default());
        assert_eq!(shapes(&apart), [[1000], [1000]]);
        apart.sort_by_key(|p| channels(std::slice::from_ref(p))[0]);
        assert_eq!(channels(&apart), (0..2000).collect::<Vec<_>>());
        assert_eq!(distances(&apart), own);
        let one = joined(&parts, &Merge::default().max_drift(f64::INFINITY));
        assert_eq!(shapes(&one), [[2000]]);
        assert!((distances(&one)[1000] - sign * 1019.99).abs() < 1e-3);
    }
    // nearly one spacing: the even step would move the 500th by 0.25 m, and
    // is held to what moves none by more than 0.2 m
    let parts = [cable(0.0, 1.0, 1000, 0), cable(1000.0, 1.0005, 1000, 1000)];
    let one = joined(&parts, &Merge::default());
    assert_eq!(channels(&one), (0..2000).collect::<Vec<_>>());
    let off = distances(&one).into_iter().zip(distances(&parts));
    let off = off.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!((0.199..0.2002).contains(&off), "{off}");
}

/// Integers follow the same rule: channels 25 and then 26 apart stay two
/// patches, of one spacing they join.
#[test]
fn sections_of_integers_join_by_their_spacing() {
    let of = |start: i64, step: i64, from: usize| {
        let distance = range(start, step, 100, None).unwrap();
        let coords = manager(&["distance"], vec![("distance", None, distance)]).unwrap();
        let data = (from..from + 100).map(|k| k as f64).collect();
        let data = Data::from_vec(data, vec![100]).unwrap();
        Patch::new(data, coords, Attrs::new()).unwrap()
    };
    for (step, sizes) in [(25, vec![[200]]), (26, vec![[100], [100]])] {
        let parts = [of(0, 25, 0), of(2500, step, 100)];
        let made = joined(&parts, &Merge::default());
        assert_eq!(shapes(&made), sizes);
        assert_eq!(channels(&made), (0..200).collect::<Vec<_>>());
        assert_eq!(distances(&made), distances(&parts));
    }
}

/// Merging again what was merged loses no channel (`merge_random.rs` holds
/// many more cases).
#[test]
fn merging_again_keeps_every_channel_once() {
    let how = Merge::default();
    // on one grid the second's last label came 0.07 m from the third's first
    let parts = [
        cable(0.0, 1.0, 100, 0),
        cable(100.0, 0.971, 100, 100),
        cable(197.1, 0.971, 100, 200),
    ];
    let once = joined(&parts, &how);
    assert_eq!(channels(&once), (0..300).collect::<Vec<_>>());
    assert_eq!(channels(&joined(&once, &how)), (0..300).collect::<Vec<_>>());
}

/// Of a channel that two sections hold, a fifth of a step off or less, one
/// is kept, also where their spacings keep them apart.
#[test]
fn channels_held_twice_are_kept_once_where_spacings_differ() {
    let parts = [cable(0.0, 1.0, 1000, 0), cable(998.1, 1.04, 1000, 998)];
    let apart = joined(&parts, &Merge::default());
    assert_eq!(shapes(&apart), [[1000], [998]]);
    assert_eq!(channels(&apart), (0..1998).collect::<Vec<_>>());
}

/// A bound that parts two members drops only what both hold: the first of
/// the second, 0.23 of a step past the end, was lost, along times too.
#[test]
fn a_bound_loses_no_sample() {
    let parts = [cable(0.0, 1.0, 100, 0), cable(99.23, 0.96, 100, 100)];
    for how in [Merge::default(), Merge::default().max_drift(1.0)] {
        let apart = joined(&parts, &how);
        assert_eq!(channels(&apart), (0..200).collect::<Vec<_>>());
        assert_eq!(distances(&apart), distances(&parts));
    }
    let ticks = |x: f64| (x * STEP as f64) as i64;
    let days = [
        stepped(T0, (STEP, 1), 100),
        stepped(T0 + ticks(99.23), (ticks(0.96), 1), 100),
    ];
    let (merged, off) = drifted(&days, Some(1.0));
    let sizes: Vec<_> = merged.iter().map(|p| p.unwrap().shape()[0]).collect();
    assert_eq!((sizes, off), (vec![100, 100], vec![0, 0]));
}

/// Northings a metre apart, which float32 holds to half a metre in the
/// millions, merge as they are: no label passes for the next.
#[test]
fn float32_labels_in_the_millions_merge_as_they_are() {
    let line = |dim: &str, start: usize| {
        let labels: Vec<f32> = (start..start + 10).map(|k| k as f32).collect();
        let coords = vec![(dim, None, array(&labels, &[10], None).unwrap())];
        let data = (start..start + 10).map(|k| k as f64).collect();
        let data = Data::from_vec(data, vec![10]).unwrap();
        Patch::new(data, manager(&[dim], coords).unwrap(), Attrs::new()).unwrap()
    };
    for (dim, start) in [("y", 10_000), ("y", 5_000_000), ("time", 5_000_000)] {
        for (second, sizes) in [(8, vec![[18]]), (10, vec![[20]]), (12, vec![[10], [10]])] {
            let out = merge(&[line(dim, start), line(dim, start + second)], dim).unwrap();
            assert_eq!(shapes(&out), sizes, "{dim} from {start}, then {second} on");
            for patch in &out {
                let labels = coordinate(patch.coords(), dim).unwrap().labels().unwrap();
                let held: Vec<f64> = patch.view::<f64>().unwrap().iter().copied().collect();
                assert_eq!(labels, Some(Labels::Float(held)));
            }
        }
    }
}

/// Along a cable a tolerance joins no other spacing, and bridges a gap only
/// where `max_drift` allows what that moves.
#[test]
fn a_tolerance_needs_a_max_drift_along_a_cable() {
    let steps = |steps| Merge::default().tolerance(Tolerance::Steps(steps));
    let parts = [cable(0.0, 1.0, 1000, 0), cable(1000.0, 1.04, 1000, 1000)];
    for how in [steps(0.0), steps(1.5)] {
        assert_eq!(distances(&joined(&parts, &how)), distances(&parts));
    }
    let gap = [cable(0.0, 1.0, 10, 0), cable(11.0, 1.0, 10, 10)];
    assert_eq!(shapes(&joined(&gap, &steps(2.0))), [[10], [10]]);
    assert_eq!(shapes(&joined(&gap, &steps(2.0).max_drift(1.0))), [[20]]);
}

/// Options dascore refuses are refused with its message as it plans.
#[test]
fn options_dascore_refuses_are_refused_as_it_refuses_them() {
    let parts = [trace("A", 0, 10)];
    let refused = |options: Merge| match merge_by(&parts, &options) {
        Err(e) => (e.kind(), e.to_string()),
        Ok(_) => panic!("a refusal"),
    };
    let (kind, message) = refused(Merge::default().max_shift(0.5));
    assert_eq!(kind, Some(Kind::Parameter));
    assert!(
        message.ends_with("0 <= max_shift < 0.5, got 0.5."),
        "{message}"
    );
    let (_, message) = refused(Merge::default().tolerance(Tolerance::Steps(-1.0)));
    assert!(message.ends_with("The tolerance for 'time' must not be negative, got -1.0."));
    let (kind, message) = refused(Merge::default().group(["nope"]));
    assert_eq!(kind, Some(Kind::InvalidSpoolQuery));
    assert!(
        message.ends_with("group attribute(s) ['nope'] do not exist on any patch in the spool.")
    );
}

/// What members disagree on is left out, or the first one's kept.
#[test]
fn a_conflict_is_settled_by_its_policy() {
    let part = |start: i64, gain: f64| {
        let patch = trace("A", start, 10);
        patch.update_attrs([("gain", gain)]).unwrap()
    };
    let parts = [part(0, 1.0), part(10, 2.0)];
    for (policy, gain) in [
        (Conflict::Drop, None),
        (Conflict::KeepFirst, Some(&Value::Float(1.0))),
    ] {
        let merged = merge_by(&parts, &Merge::default().conflict(policy)).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].shape(), [1, 20]);
        assert_eq!(merged[0].attrs().get("gain"), gain);
    }
}

/// A tolerance in units is refused as only dascore's, naming it, before
/// anything is planned.
#[test]
fn options_only_dascore_merges_by_need_it() {
    let parts = [trace("A", 0, 10), trace("A", 10, 10)];
    let options = Merge::default().tolerance(Tolerance::Quantity("20 ms".into()));
    let Err(Error::NeedsDascore { why, .. }) = merge_by(&parts, &options) else {
        panic!("dascore needed for {options:?}");
    };
    assert!(why.contains("tolerance"), "{why}");
}

/// Windows of what joins, each reaching into the one before, and a
/// shorter one at a stretch's end where asked.
#[test]
fn windows_are_cut_of_what_joins() {
    let parts = [trace("A", 100, 50), trace("A", 0, 100), trace("A", 200, 30)];
    let windows = Merge::default().length(0.6);
    let spans = |options: &Merge| -> Vec<(f32, f32)> {
        let made = merge_by(&parts, options).unwrap();
        let ends = |patch: &Patch| {
            let held = samples(patch);
            (held[0], held[held.len() - 1])
        };
        made.iter().map(ends).collect()
    };
    assert_eq!(spans(&windows), [(0.0, 59.0), (60.0, 119.0)]);
    let reaching = windows.clone().overlap((100, "ms")).keep_partial(true);
    let held = [(0.0, 59.0), (50.0, 109.0), (100.0, 149.0), (200.0, 229.0)];
    assert_eq!(spans(&reaching), held);
    for sized in [(400, "byte"), (50, "8 byte")] {
        // (of float32)
        assert_eq!(spans(&Merge::default().length(sized)), [(0.0, 99.0)]);
    }
    assert_eq!(
        spans(&Merge::default().length((1, "0.6 s"))),
        spans(&windows)
    );
    let Err(error) = merge_by(&parts, &Merge::default().length((3, "m"))) else {
        panic!("a length in metres along time");
    };
    assert_eq!(error.kind(), Some(Kind::Unit));
    let Err(error) = merge_by(&parts, &Merge::default().length((1e11, "s"))) else {
        panic!("a length past nanoseconds");
    };
    assert_eq!(error.kind(), Some(Kind::Parameter));
}

/// The windows of three stations, one with a gap and one that starts late,
/// each of the stations that have it, unread.
#[test]
fn windows_at_shared_times_hold_the_stations_that_have_them() {
    let parts = [
        network(&["C"], 3, 247, 0),
        network(&["A"], 0, 120, 0),
        network(&["A"], 170, 80, 0),
        network(&["B"], 0, 250, 0),
    ];
    let windows = Merge::default().length(0.5).align(true).group(["station"]);
    let spool = Spool::new(parts.to_vec()).unwrap();
    let windows = spool.merge_with("time", &windows).unwrap();
    let joined = windows
        .concatenate("channel", &Concatenate::default())
        .unwrap();
    let joined: Vec<Patch> = joined.iter().collect::<Result<_>>().unwrap();
    assert!(joined.iter().all(|patch| !patch.is_loaded()));
    let mut found: Vec<(f32, String)> = held(&joined)
        .into_iter()
        .map(|(stations, n, first, _)| {
            assert_eq!(n, 50);
            // (in the order of the windows' rows)
            let mut stations: Vec<char> = stations.chars().collect();
            stations.sort_unstable();
            (first % 1000.0, stations.into_iter().collect())
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let expected = [(0.0, "AB"), (50.0, "ABC"), (100.0, "BC"), (150.0, "BC")];
    let expected = expected.into_iter().chain([(200.0, "ABC")]);
    let expected: Vec<_> = expected.map(|(at, names)| (at, names.into())).collect();
    assert_eq!(found, expected);
}

/// Members of several dtypes are promoted, and a dimension none has is left
/// to dascore.
#[test]
fn members_of_two_dtypes_concatenate() {
    let ints = network(&["A"], 0, 4, 0);
    let ints = Patch::new(
        Data::from_vec(vec![1i32, 2, 3, 1 << 24 | 1], vec![1, 4]).unwrap(),
        ints.coords().clone(),
        Attrs::new(),
    );
    let spool = Spool::new([ints.unwrap(), network(&["B"], 0, 4, 0)]).unwrap();
    let joined = spool.concatenate("channel", &Concatenate::default());
    let joined = joined.unwrap().get(0).unwrap();
    let held = joined.view::<f64>().unwrap();
    assert_eq!(held[[0, 3]], 16_777_217.0);
    assert_eq!(held[[1, 3]], 66_003.0);
    let stacked = spool.concatenate("shot", &Concatenate::default());
    assert!(matches!(stacked, Err(Error::NeedsDascore { .. })));
}

/// Samples alone, stating no step, joined down a dimension keep their
/// labels in windows too, as do the labels riding them.
#[test]
fn windows_of_single_samples_run_down_their_grid() {
    let one = |held: &[f64]| {
        let names: Vec<String> = held.iter().map(|x| format!("M{x}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let coords = vec![
            ("distance", None, array(held, &[held.len()], None).unwrap()),
            ("mark", Some("distance"), labels(&names).unwrap()),
        ];
        let coords = manager(&["distance"], coords).unwrap();
        let held: Vec<f32> = held.iter().map(|&x| x as f32).collect();
        let data = Data::from_vec(held.clone(), vec![held.len()]).unwrap();
        let attrs: Attrs = [("top", Value::from(names[0]))].into_iter().collect();
        Patch::new(data, coords, attrs).unwrap()
    };
    let spool = Spool::new([one(&[2.0]), one(&[5.0, 4.0, 3.0]), one(&[1.0])]).unwrap();
    let held = |options: &Merge| -> Vec<(Vec<f32>, Vec<f64>, String)> {
        let merged = spool.merge_with("distance", options).unwrap();
        let each = |made: Result<Patch>| {
            let patch = made.unwrap();
            let labels = |name| patch.coordinate(name).unwrap().labels().unwrap().unwrap();
            let (Labels::Float(at), Labels::Text(marks)) = (labels("distance"), labels("mark"))
            else {
                panic!("numbers and text");
            };
            (samples(&patch), at, marks.concat())
        };
        merged.iter().map(each).collect()
    };
    let down = |labels: &[f64]| {
        let marks = labels.iter().map(|x| format!("M{x}")).collect();
        let held = labels.iter().map(|&x| x as f32).collect();
        (held, labels.to_vec(), marks)
    };
    let whole = [down(&[5.0, 4.0, 3.0, 2.0, 1.0])];
    let joined = Merge::default().conflict(Conflict::KeepFirst);
    assert_eq!(held(&joined), whole);
    let windows = joined.clone().length(2.0).overlap(1.0);
    let cut = [[5.0, 4.0], [4.0, 3.0], [3.0, 2.0], [2.0, 1.0]].map(|x| down(&x));
    assert_eq!(held(&windows), cut);
    // the first member, whose attrs are kept, is the top one where none
    // states a step; where some do, the lowest one, as dascore's
    let first = |options: &Merge| -> Vec<Value> {
        let merged = spool.merge_with("distance", options).unwrap();
        let top = |p: Result<Patch>| p.unwrap().attrs().get("top").unwrap().clone();
        merged.iter().map(top).collect()
    };
    assert_eq!(first(&joined), ["M1"].map(Value::from));
    assert_eq!(first(&windows), ["M5", "M5", "M2", "M2"].map(Value::from));
}

/// Text is refused as the planner refuses it, not cut by its labels.
#[test]
fn windows_along_text_are_refused() {
    let codes = vec![("channel", None, labels(&["A", "B"]).unwrap())];
    let coords = manager(&["channel"], codes).unwrap();
    let data = Data::from_vec(vec![0f32; 2], vec![2]).unwrap();
    let patch = Patch::new(data, coords, Attrs::new()).unwrap();
    let spool = Spool::new([patch]).unwrap();
    let windows = Merge::default().length(1);
    assert!(spool.merge_with("channel", &windows).is_err());
}

/// The labels only patches that a selection dropped had are no name to
/// group those left by, which hold none, as in a spool of these alone.
#[test]
fn a_group_by_labels_no_member_left_holds_is_refused() {
    let plain = |start: i64| {
        let time = exact_time(T0 + start * STEP, Ratio::from(STEP as i128), 10).unwrap();
        let data = Data::from_vec(vec![0f32; 10], vec![10]).unwrap();
        let attrs: Attrs = [("tag", Value::from("plain"))].into_iter().collect();
        let coords = manager(&["time"], vec![("time", None, time)]).unwrap();
        Patch::new(data, coords, attrs).unwrap()
    };
    let by = Merge::default().group(["station"]);
    let refused = |spool: &Spool| match spool.merge_with("time", &by) {
        Err(why) => why.to_string(),
        Ok(out) => panic!("merged into {} patches", out.len().unwrap()),
    };
    let alone = Spool::new([plain(0), plain(10)]).unwrap();
    let mixed = Spool::new([trace("A", 0, 10), plain(0), plain(10)]).unwrap();
    let left = mixed
        .select(&[("tag", Query::Glob("plain".into()))])
        .unwrap();
    assert_eq!(left.len().unwrap(), 2);
    assert_eq!(refused(&left), refused(&alone));
}
