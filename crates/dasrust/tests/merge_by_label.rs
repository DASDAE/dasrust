//! A spool merged label by label (`Merge::by_label`): each station joins
//! with its own next piece, whichever stations the members hold beside it.
#![cfg(feature = "spool")]

use std::collections::BTreeMap;

use dasrust::{
    Attrs, Backend, Data, Kind, Labels, Merge, Patch, Query, Ratio, Result, Samples, Spool,
    Tolerance, exact_time, labels, manager,
};

const T0: i64 = 1_700_000_000_000_000_000;
const STEP: i64 = 10_000_000;

/// A `(station, time)` patch: `n` samples of each station from sample
/// `start` of a grid `step` nanoseconds apart, each valued by its station
/// and its sample number.
fn stepped(stations: &[&str], start: i64, n: usize, step: Ratio<i128>) -> Patch {
    let time = exact_time(T0 + start * STEP, step, n).unwrap();
    let coords = vec![
        ("station", None, labels(stations).unwrap()),
        ("time", None, time),
    ];
    let valued = |station: &&str| {
        let base = 1000 * i64::from(station.as_bytes()[0]);
        (start..start + n as i64).map(move |k| (base + k) as f32)
    };
    let values: Vec<f32> = stations.iter().flat_map(valued).collect();
    Patch::new(
        Data::from_vec(values, vec![stations.len(), n]).unwrap(),
        manager(&["station", "time"], coords).unwrap(),
        Attrs::new(),
    )
    .unwrap()
}

fn patch(stations: &[&str], start: i64, n: usize) -> Patch {
    stepped(stations, start, n, Ratio::from(STEP as i128))
}

/// What a merge of these by the labels of their stations gives.
fn merged(patches: &[Patch], options: Merge) -> Result<Vec<Patch>> {
    let by = options.by_label("station");
    let spool = Spool::new(patches.to_vec())?.merge_with("time", &by)?;
    spool.iter().collect()
}

fn stations(patch: &Patch) -> Vec<String> {
    match patch.coordinate("station").unwrap().labels().unwrap() {
        Some(Labels::Text(names)) => names,
        _ => panic!("text"),
    }
}

/// The stations of each patch, its first sample's number and how many.
fn held(patches: &[Patch]) -> Vec<(String, i64, usize)> {
    let mut out: Vec<_> = (patches.iter())
        .map(|patch| {
            let names = stations(patch);
            let view = patch.view::<f32>().unwrap();
            let base = |name: &String| 1000.0 * f32::from(name.as_bytes()[0]);
            let first = view.first().unwrap() - base(&names[0]);
            for (name, row) in names.iter().zip(view.outer_iter()) {
                let own = (0..).map(|k| base(name) + first + k as f32);
                assert!(row.iter().copied().zip(own).all(|(x, own)| x == own));
            }
            (names.concat(), first as i64, patch.shape()[1])
        })
        .collect();
    out.sort();
    out
}

fn expected(of: &[(&str, i64, usize)]) -> Vec<(String, i64, usize)> {
    of.iter()
        .map(|(names, first, n)| (names.to_string(), *first, *n))
        .collect()
}

/// A station goes on past a file that lacks the other, and in files that
/// hold it in another place; those that go on together stay together.
#[test]
fn each_station_joins_its_own_next_piece() {
    let parts = [
        patch(&["A", "B"], 0, 100),
        patch(&["A"], 100, 100),
        patch(&["A", "B"], 200, 100),
    ];
    let out = merged(&parts, Merge::default()).unwrap();
    let each = expected(&[("A", 0, 300), ("B", 0, 100), ("B", 200, 100)]);
    assert_eq!(held(&out), each);
    let moved = [
        patch(&["A", "B", "C"], 0, 100),
        patch(&["C", "A", "B"], 100, 100),
        patch(&["A", "B"], 200, 100),
    ];
    let out = merged(&moved, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("AB", 0, 300), ("C", 0, 200)]));
    // of the files as a whole, none goes on in the next
    let whole = Merge::default().group(["station"]);
    let whole = Spool::new(moved)
        .unwrap()
        .merge_with("time", &whole)
        .unwrap();
    assert_eq!(whole.len().unwrap(), 3);
}

/// Where all stations go on together the members are not cut, and a merge
/// plans over the members of a first one again.
#[test]
fn stations_that_go_on_together_are_not_cut() {
    let parts = [patch(&["A", "B"], 0, 100), patch(&["A", "B"], 100, 100)];
    let out = merged(&parts, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("AB", 0, 200)]));
    let by = Merge::default().by_label("station");
    let spool = Spool::new(parts).unwrap().merge_with("time", &by).unwrap();
    let again = spool.merge_with("time", &by.length(0.5)).unwrap();
    assert_eq!(again.len().unwrap(), 4);
}

/// Stations that went on together before a gap stay together there, though
/// one alone goes on after it, and a tolerance closes the gap for each.
#[test]
fn a_gap_ends_what_goes_on_together() {
    let parts = [
        patch(&["A", "B"], 0, 100),
        patch(&["A", "B"], 100, 100),
        patch(&["B"], 205, 100),
    ];
    let out = merged(&parts, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("AB", 0, 200), ("B", 205, 100)]));
    let wide = Merge::default().tolerance(Tolerance::Steps(8.0));
    let out = merged(&parts, wide).unwrap();
    let mut shapes: Vec<_> = out.iter().map(|p| (stations(p), p.shape()[1])).collect();
    shapes.sort();
    let names = |x: &str| vec![x.to_string()];
    assert_eq!(shapes, [(names("A"), 200), (names("B"), 300)]);
}

/// The stations of three files in every arrangement: each has the patches
/// it has where it is selected first and merged alone.
#[test]
fn each_station_merges_as_it_does_alone() {
    let some: [&[&str]; 8] = [
        &["A"],
        &["B"],
        &["C"],
        &["A", "B"],
        &["B", "C"],
        &["C", "A"],
        &["A", "B", "C"],
        &["B", "A", "C"],
    ];
    for first in some {
        for second in some {
            for third in some {
                let parts = [
                    patch(first, 0, 20),
                    patch(second, 20, 20),
                    patch(third, 38, 22),
                ];
                let mut found: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
                for (names, start, n) in held(&merged(&parts, Merge::default()).unwrap()) {
                    for name in names.chars() {
                        found.entry(name.to_string()).or_default().push((start, n));
                    }
                }
                for (name, mut patches) in found {
                    let alone = Spool::new(parts.clone())
                        .and_then(|s| {
                            s.select(&[("station", Query::Equal(name.clone()))])?
                                .merge("time")
                        })
                        .unwrap();
                    let alone: Vec<Patch> = alone.iter().collect::<Result<_>>().unwrap();
                    let alone: Vec<_> = held(&alone).iter().map(|x| (x.1, x.2)).collect();
                    patches.sort();
                    assert_eq!(patches, alone, "{name} of {first:?}, {second:?}, {third:?}");
                }
            }
        }
    }
}

/// What tells members apart whatever their stations does so here: steps
/// that no one grid holds, an attr grouped by, and a member whose labels do
/// not tell its samples apart, which merges whole.
#[test]
fn what_else_keeps_members_apart() {
    let fast = stepped(&["B", "A"], 100, 100, Ratio::from(STEP as i128 - 1000));
    let parts = [patch(&["A", "B"], 0, 100), fast];
    let count = |options| merged(&parts, options).unwrap().len();
    assert_eq!(count(Merge::default()), 2);
    assert_eq!(count(Merge::default().max_drift(0.001)), 4);

    let tagged = |patch: Patch, tag: &str| patch.update_attrs([("tag", tag)]).unwrap();
    let parts = [
        tagged(patch(&["A", "B"], 0, 100), "x"),
        tagged(patch(&["A"], 100, 100), "y"),
    ];
    let out = merged(&parts, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("A", 100, 100), ("AB", 0, 100)]));

    let twice = [patch(&["A", "A"], 0, 100), patch(&["A", "A"], 100, 100)];
    let out = merged(&twice, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("AA", 0, 200)]));
}

/// A name that no member holds, one whose labels are numbers and one along
/// the merged dimension are refused, as grouping by them is.
#[test]
fn names_that_tell_no_labels_apart_are_refused() {
    let parts = [patch(&["A", "B"], 0, 100), patch(&["A"], 100, 100)];
    let spool = Spool::new(parts).unwrap();
    for (dim, name, why) in [
        ("time", "network", "no patch of the spool holds"),
        ("station", "time", "holds no text"),
        ("station", "station", "lies along 'station'"),
    ] {
        let refused = spool.merge_with(dim, &Merge::default().by_label(name));
        let refused = refused.map(|_| ()).unwrap_err();
        assert_eq!(refused.kind(), Some(Kind::InvalidSpoolQuery), "{refused}");
        assert!(refused.to_string().contains(why), "{refused}");
    }
}

/// The pieces of patches that wait are made when they are used, and a
/// member cut by samples is cut where its labels lie now.
#[test]
fn pieces_wait_for_their_use() {
    let parts = [
        patch(&["Z", "A", "B"], 0, 100),
        patch(&["Z", "A"], 100, 100),
    ];
    let spool = Spool::new(parts).unwrap().set_backend(Backend::Lazy);
    let kept = spool.iselect(&[("station", Samples::Range(Some(1), None))]);
    let by = Merge::default().by_label("station");
    let out = kept.unwrap().merge_with("time", &by).unwrap();
    let out: Vec<Patch> = out.iter().collect::<Result<_>>().unwrap();
    // (station B is a part of a patch in memory, as it stands)
    let joined = out.iter().find(|patch| patch.shape()[1] == 200);
    assert!(!joined.unwrap().is_loaded());
    assert!(out.iter().all(|patch| patch.backend() == Backend::Lazy));
    assert_eq!(held(&out), expected(&[("A", 0, 200), ("B", 0, 100)]));
}

/// One station of several samples a time tells none apart, before a
/// selection and after it.
#[test]
fn one_station_of_several_rows() {
    let parts = [patch(&["A", "A"], 0, 100), patch(&["A", "B"], 100, 100)];
    let out = merged(&parts, Merge::default()).unwrap();
    assert_eq!(held(&out), expected(&[("AA", 0, 100), ("AB", 100, 100)]));
    let spool = Spool::new(parts).unwrap();
    let first = [("station", Samples::Range(None, Some(1)))];
    let by = Merge::default().by_label("station");
    let out = spool
        .iselect(&first)
        .unwrap()
        .merge_with("time", &by)
        .unwrap();
    let out: Vec<Patch> = out.iter().collect::<Result<_>>().unwrap();
    assert_eq!(held(&out), expected(&[("A", 0, 200)]));
}
