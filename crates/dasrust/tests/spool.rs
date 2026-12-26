//! Memory spools with no Python: patches gathered, selected by their attrs,
//! their coordinates and their samples, and their members made and loaded
//! as a caller who only links the crate makes them.
#![cfg(feature = "spool")]

use dasrust::Coord;
use dasrust::{
    Attrs, Concatenate, Data, End, Kind, Labels, Merge, Patch, Query, Range, Ratio, Samples, Spool,
    Value, exact_time, labels, manager, range,
};
use dasrust_core::coords::build;
use dasrust_core::coords::concat::concat;
use dasrust_core::values::column::Column;

const T0: i64 = 1_700_000_000_000_000_000;
const STEP: i64 = 10_000_000;
const SECOND: i64 = 1_000_000_000;

/// A one-channel `(channel, time)` trace of 100 Hz samples counting from
/// `first`, starting `start_s` seconds after T0, its codes as text
/// coordinates along `channel` and as attrs.
fn trace(network: &str, station: &str, start_s: i64, n: usize, first: f32) -> Patch {
    let coords = manager(
        &["channel", "time"],
        vec![
            ("channel", None, range(0i64, 1, 1, None).unwrap()),
            (
                "time",
                None,
                exact_time(T0 + start_s * SECOND, Ratio::from(STEP as i128), n).unwrap(),
            ),
            ("component", Some("channel"), labels(&["HHZ"]).unwrap()),
        ],
    )
    .unwrap();
    let samples: Vec<f32> = (0..n).map(|k| first + k as f32).collect();
    let data = Data::from_vec(samples, vec![1, n]).unwrap();
    let attrs: Attrs = [("network", network), ("station", station)]
        .into_iter()
        .collect();
    Patch::new(data, coords, attrs).unwrap()
}

/// Six traces: two networks, three stations each, a minute apart.
fn traces() -> Vec<Patch> {
    let mut out = vec![];
    for (k, (network, station)) in [
        ("IU", "ANMO"),
        ("IU", "COLA"),
        ("UW", "SEP"),
        ("UW", "ANTO"),
        ("IU", "AN01"),
        ("XX", "B01"),
    ]
    .into_iter()
    .enumerate()
    {
        out.push(trace(
            network,
            station,
            60 * k as i64,
            100,
            1000.0 * k as f32,
        ));
    }
    out
}

fn stations(spool: &Spool) -> Vec<String> {
    let station = |p: Patch| match p.attrs().get("station") {
        Some(Value::Str(s)) => s.to_string(),
        other => panic!("{other:?}"),
    };
    spool.iter().map(|p| station(p.unwrap())).collect()
}

fn times(patch: &Patch) -> Vec<i64> {
    match patch.coordinate("time").unwrap().labels().unwrap() {
        Some(Labels::Time(t)) => t,
        other => panic!("{other:?}"),
    }
}

fn refusal<T: std::fmt::Debug>(out: dasrust::Result<T>) -> (Kind, String) {
    match out.unwrap_err() {
        dasrust::Error::Select { kind, message, .. } => (kind, message),
        dasrust::Error::Core(e) => (e.kind(), e.message()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn members_are_the_patches_in_order() {
    let patches = traces();
    let spool = Spool::new(patches.clone()).unwrap();
    assert_eq!(spool.len().unwrap(), 6);
    assert!(!spool.is_empty().unwrap());
    assert_eq!(stations(&spool)[..2], ["ANMO", "COLA"]);
    let first = spool.get(0).unwrap();
    assert_eq!(first.view::<f32>().unwrap()[[0, 1]], 1.0);
    // the samples given, not a copy
    let at = |patch: &Patch| patch.view::<f32>().unwrap().as_ptr();
    assert_eq!(at(&first), at(&patches[0]));
    let (kind, message) = refusal(spool.get(6));
    assert_eq!(kind, Kind::Index);
    assert_eq!(message, "index of [6] is out of bounds for spool.");
}

#[test]
fn a_patch_given_again_is_the_member_it_is() {
    let patch = traces().remove(0);
    let other = patch.update_attrs([("tag", "x")]).unwrap();
    let spool = Spool::new([patch.clone(), patch.clone(), other, patch]).unwrap();
    assert_eq!(spool.len().unwrap(), 2);
    // patches of equal content are two instances
    let twins = [
        trace("IU", "ANMO", 0, 10, 0.0),
        trace("IU", "ANMO", 0, 10, 0.0),
    ];
    assert_eq!(Spool::new(twins).unwrap().len().unwrap(), 2);
}

#[test]
fn attrs_select_by_label_glob_membership_and_value() {
    let spool = Spool::new(traces()).unwrap();
    let selected = |queries: &[(&str, Query)]| stations(&spool.select(queries).unwrap());
    assert_eq!(
        selected(&[("station", Query::Glob("AN*".into()))]),
        ["ANMO", "ANTO", "AN01"]
    );
    assert_eq!(
        selected(&[("network", Query::In(vec!["UW".into(), "XX".into()]))]),
        ["SEP", "ANTO", "B01"]
    );
    let both = [
        ("network", Query::Equal("IU".into())),
        ("station", Query::Glob("AN*".into())),
    ];
    assert_eq!(selected(&both), ["ANMO", "AN01"]);
    assert_eq!(
        selected(&[("station", Query::Value(Value::from("SEP")))]),
        ["SEP"]
    );
    // a value of a kind the attr holds none of matches nothing
    assert!(selected(&[("station", Query::Value(Value::Int(3)))]).is_empty());
    assert_eq!(selected(&[("station", Query::Value(Value::Null))]).len(), 6);
}

#[test]
fn attrs_match_any_pattern_of_a_list() {
    let spool = Spool::new(traces()).unwrap();
    let selected = |query: Query| stations(&spool.select(&[("station", query)]).unwrap());
    let items = |items: &[&str]| Query::In(items.iter().map(|s| s.to_string()).collect());
    // ANMO COLA SEP ANTO AN01 B01
    assert_eq!(selected(items(&["SEP", "AN0*"])), ["SEP", "AN01"]);
    assert_eq!(selected(items(&["[!A]*"])), ["COLA", "SEP", "B01"]);
    assert_eq!(selected(Query::Glob("AN[!M]?".into())), ["ANTO", "AN01"]);
    let mixed = Value::List(vec![Value::from("B*"), Value::Int(3), Value::from("SEP")]);
    assert_eq!(selected(Query::Value(mixed)), ["SEP", "B01"]);
    // `Equal` is its text, and a value its text where it holds no pattern
    assert!(selected(Query::Equal("AN*".into())).is_empty());
    assert_eq!(selected(Query::Value(Value::from("SE?"))), ["SEP"]);
}

/// A `(channel, time)` patch of three samples a second apart from
/// `start_s`, a station along each channel, its samples counting from
/// `first` across channels.
fn stationed(stations: &[&str], start_s: i64, first: f32) -> Patch {
    let channels = stations.len();
    let coords = manager(
        &["channel", "time"],
        vec![
            ("channel", None, range(0i64, 1, channels, None).unwrap()),
            (
                "time",
                None,
                exact_time(T0 + start_s * SECOND, Ratio::from(SECOND as i128), 3).unwrap(),
            ),
            ("station", Some("channel"), labels(stations).unwrap()),
        ],
    )
    .unwrap();
    let samples: Vec<f32> = (0..channels * 3).map(|k| first + k as f32).collect();
    let data = Data::from_vec(samples, vec![channels, 3]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

/// Each member's stations, as its coordinate holds them.
fn coded(spool: &Spool) -> Vec<Vec<String>> {
    let station = |p: &Patch| match p.coordinate("station").unwrap().labels().unwrap() {
        Some(Labels::Text(labels)) => labels,
        other => panic!("{other:?}"),
    };
    spool.iter().map(|p| station(&p.unwrap())).collect()
}

#[test]
fn text_selects_text_coordinates_by_one_glob_rule() {
    // one-channel traces, as MiniSEED's are
    let traces: Vec<Patch> = (["AB01", "AB02", "CD01", "AB01"].iter().enumerate())
        .map(|(k, s)| stationed(&[s], 60 * k as i64, 0.0))
        .collect();
    let spool = Spool::new(traces).unwrap();
    let selected = |query: Query| {
        let out = spool.select(&[("station", query)]).unwrap();
        let stations: Vec<String> = coded(&out).into_iter().flatten().collect();
        assert_eq!(out.len().unwrap(), stations.len());
        stations
    };
    let items = |items: &[&str]| Query::In(items.iter().map(|s| s.to_string()).collect());
    assert_eq!(
        selected(Query::Glob("AB*".into())),
        ["AB01", "AB02", "AB01"]
    );
    assert_eq!(selected(Query::Equal("AB01".into())), ["AB01", "AB01"]);
    assert_eq!(selected(items(&["AB01", "CD*"])), ["AB01", "CD01", "AB01"]);
    assert_eq!(selected(Query::Glob("AB0[!1]".into())), ["AB02"]);
    assert!(selected(Query::Equal("AB*".into())).is_empty());
    // a later selection narrows the members kept
    let later = spool.select(&[("station", items(&["AB*"]))]).unwrap();
    let start = Range::new(End::Time(T0 + 60 * SECOND), End::Open);
    let later = later.select(&[("time", start.into())]).unwrap();
    assert_eq!(coded(&later), [["AB02"], ["AB01"]]);
}

#[test]
fn rows_of_several_labels_are_trimmed_to_those_matching() {
    let given = vec![
        stationed(&["AB01", "AB02", "CD01"], 0, 0.0),
        stationed(&["CD01", "CD02"], 60, 100.0),
        stationed(&["AB03"], 120, 200.0),
        stationed(&["CD03", "AB04"], 180, 300.0),
    ];
    let spool = Spool::new(given).unwrap();
    let ab = spool
        .select(&[("station", Query::Glob("AB*".into()))])
        .unwrap();
    assert_eq!(ab.len().unwrap(), 3);
    assert_eq!(
        coded(&ab),
        [vec!["AB01", "AB02"], vec!["AB03"], vec!["AB04"]]
    );
    // trimmed on load as a patch's own select trims it
    let samples = |p: &Patch| p.view::<f32>().unwrap().iter().copied().collect::<Vec<_>>();
    let first = ab.get(0).unwrap();
    assert_eq!(first.shape(), [2, 3]);
    let own = spool.get(0).unwrap();
    let own = own
        .select(&[("station", Query::Glob("AB*".into()))])
        .unwrap();
    assert_eq!(samples(&first), samples(&own));
    let loaded = ab.load_all().unwrap();
    assert_eq!(samples(&loaded[2]), [303.0, 304.0, 305.0]);
    // selections chain past the trim, a range then text again
    let later = Range::new(End::Time(T0 + 60 * SECOND), End::Open);
    let later = ab.select(&[("time", later.into())]).unwrap();
    assert_eq!(coded(&later), [vec!["AB03"], vec!["AB04"]]);
    let again = ab
        .select(&[("station", Query::Glob("*[^2]".into()))])
        .unwrap();
    assert_eq!(coded(&again), [vec!["AB01"], vec!["AB03"], vec!["AB04"]]);
    // rows whose labels all match keep their patch whole
    let cd = spool
        .select(&[("station", Query::Glob("CD*".into()))])
        .unwrap();
    assert_eq!(
        coded(&cd),
        [vec!["CD01"], vec!["CD01", "CD02"], vec!["CD03"]]
    );
}

#[test]
fn text_on_a_text_dimension_keeps_only_its_matches() {
    // patches whose one dimension is the text, each a label
    let station = |label: &str| {
        let coords = manager(
            &["station"],
            vec![("station", None, labels(&[label]).unwrap())],
        );
        let data = Data::from_vec(vec![0f32], vec![1]).unwrap();
        Patch::new(data, coords.unwrap(), Attrs::new()).unwrap()
    };
    let spool = Spool::new([station("AB"), station("CD")]).unwrap();
    let ab = spool
        .select(&[("station", Query::Equal("AB".into()))])
        .unwrap();
    assert_eq!(ab.len().unwrap(), 1);
    assert_eq!(coded(&ab), [["AB"]]);
    assert_eq!(ab.len().unwrap(), 1);
}

/// A `(channel, time)` patch as `stationed` makes, from T0, with a
/// location along each channel too.
fn located(stations: &[&str], locations: &[&str], first: f32) -> Patch {
    let channels = stations.len();
    let coords = manager(
        &["channel", "time"],
        vec![
            ("channel", None, range(0i64, 1, channels, None).unwrap()),
            (
                "time",
                None,
                exact_time(T0, Ratio::from(SECOND as i128), 3).unwrap(),
            ),
            ("station", Some("channel"), labels(stations).unwrap()),
            ("location", Some("channel"), labels(locations).unwrap()),
        ],
    );
    let samples: Vec<f32> = (0..channels * 3).map(|k| first + k as f32).collect();
    let data = Data::from_vec(samples, vec![channels, 3]).unwrap();
    Patch::new(data, coords.unwrap(), Attrs::new()).unwrap()
}

/// Each member's shape and samples.
fn contents(spool: &Spool) -> Vec<(Vec<usize>, Vec<f32>)> {
    let samples = |p: &Patch| p.view::<f32>().unwrap().iter().copied().collect();
    (spool.iter())
        .map(|p| p.unwrap())
        .map(|p| (p.shape().to_vec(), samples(&p)))
        .collect()
}

#[test]
fn selectors_of_one_call_keep_what_successive_calls_keep() {
    // A and Y share the first patch's last channel, and none of the second's
    let given = [
        located(&["A", "B", "A"], &["X", "Y", "Y"], 0.0),
        located(&["A", "B"], &["X", "Y"], 100.0),
    ];
    let spool = Spool::new(given).unwrap();
    let channels = Range::new(End::Int(1), End::Int(2));
    let selectors: [(&str, Query); 3] = [
        ("station", Query::Equal("A".into())),
        ("location", Query::In(vec!["Y".into()])),
        ("channel", channels.into()),
    ];
    let orders: [&[usize]; 9] = [
        &[0, 1],
        &[1, 0],
        &[0, 2],
        &[2, 0],
        &[0, 1, 2],
        &[0, 2, 1],
        &[1, 0, 2],
        &[1, 2, 0],
        &[2, 1, 0],
    ];
    for order in orders {
        let asked: Vec<(&str, Query)> = order.iter().map(|&k| selectors[k].clone()).collect();
        let once = spool.select(&asked).unwrap();
        let mut each = spool.clone();
        for selector in &asked {
            each = each.select(std::slice::from_ref(selector)).unwrap();
        }
        assert_eq!(once.len().unwrap(), each.len().unwrap(), "{order:?}");
        assert_eq!(contents(&once), contents(&each), "{order:?}");
        assert_eq!(once.len().unwrap(), contents(&once).len(), "{order:?}");
    }
    let both = &selectors[..2];
    let kept = spool.select(both).unwrap();
    assert_eq!(contents(&kept), [(vec![1, 3], vec![6.0, 7.0, 8.0])]);
}

#[test]
fn units_attrs_select_by_their_units() {
    // as dascore states them, and an extra attr's own text
    let stated = [("m / s", "meter/second"), ("ϵ", "m*s"), ("°C", "m")];
    let given: Vec<Patch> = (traces().into_iter().zip(stated))
        .map(|(p, (data, extra))| {
            let attrs = [("data_units", data), ("extra_units", extra)];
            p.update_attrs(attrs).unwrap()
        })
        .collect();
    let spool = Spool::new(given).unwrap();
    let selected = |name: &str, query: Query| stations(&spool.select(&[(name, query)]).unwrap());
    let text = |t: &str| Query::Equal(t.into());
    assert_eq!(selected("data_units", text("meter/second")), ["ANMO"]);
    assert_eq!(selected("data_units", text("strain")), ["COLA"]);
    assert_eq!(selected("extra_units", text("meter/second")), ["ANMO"]);
    assert!(selected("extra_units", text("m/s")).is_empty());
    // a unit with a glob's star selects as units; a glob that is no unit,
    // or has `?`, selects as a glob
    assert_eq!(selected("extra_units", Query::Glob("m*s".into())), ["COLA"]);
    assert_eq!(selected("extra_units", Query::Glob("m*".into())).len(), 3);
    assert_eq!(
        selected("data_units", Query::Glob("m / ?".into())),
        ["ANMO"]
    );
    let both = Query::In(vec!["foot".into(), "strain".into()]);
    assert_eq!(selected("data_units", both), ["COLA"]);
    // units the core leaves to pint compare as text
    assert!(selected("data_units", text("degC")).is_empty());
    assert_eq!(selected("data_units", text("°C")), ["SEP"]);
}

#[test]
fn ranges_cut_drop_and_keep_members() {
    let spool = Spool::new(traces()).unwrap();
    // from half a second into the second trace to a second into the third
    let cut = Range::times(T0 + 60 * SECOND + SECOND / 2, T0 + 121 * SECOND);
    let selected = spool.select(&[("time", cut.into())]).unwrap();
    assert_eq!(stations(&selected), ["COLA", "SEP"]);
    let (cola, sep) = (selected.get(0).unwrap(), selected.get(1).unwrap());
    assert_eq!(times(&cola)[0], T0 + 60 * SECOND + SECOND / 2);
    assert_eq!(times(&cola).len(), 50);
    assert_eq!(cola.view::<f32>().unwrap()[[0, 0]], 1050.0);
    assert_eq!(times(&sep).len(), 100);
    // a member the range holds whole is its patch
    assert_eq!(times(&sep), times(&spool.get(2).unwrap()));
    assert_eq!(
        sep.attrs().get("data_id"),
        spool.get(2).unwrap().attrs().get("data_id")
    );
    // past every trace, and open at both ends
    let late = Range::new(End::Time(T0 + 1000 * SECOND), End::Open);
    assert!(
        spool
            .select(&[("time", late.into())])
            .unwrap()
            .is_empty()
            .unwrap()
    );
    let open = Range::new(End::Open, End::Open);
    assert_eq!(
        spool
            .select(&[("time", open.into())])
            .unwrap()
            .len()
            .unwrap(),
        6
    );
}

#[test]
fn selections_chain() {
    let spool = Spool::new(traces()).unwrap();
    let iu = spool
        .select(&[("network", Query::Equal("IU".into()))])
        .unwrap();
    let late = Range::new(End::Time(T0 + 30 * SECOND), End::Open);
    let chained = iu.select(&[("time", late.into())]).unwrap();
    assert_eq!(stations(&chained), ["COLA", "AN01"]);
    let samples = chained
        .iselect(&[("time", Samples::Range(Some(-10), None))])
        .unwrap();
    for member in samples.iter() {
        assert_eq!(times(&member.unwrap()).len(), 10);
    }
    // the spools selected from are as they were
    assert_eq!(iu.len().unwrap(), 3);
    assert_eq!(spool.len().unwrap(), 6);
    let none = chained
        .select(&[("station", Query::Equal("SEP".into()))])
        .unwrap();
    assert!(none.is_empty().unwrap());
    assert_eq!(none.iter().count(), 0);
}

#[test]
fn members_load_in_order() {
    let spool = Spool::new(traces()).unwrap();
    let cut = Range::new(End::Open, End::Time(T0 + 125 * SECOND));
    let loaded = spool
        .select(&[("time", cut.into())])
        .unwrap()
        .load_all()
        .unwrap();
    assert_eq!(loaded.len(), 3);
    assert!(loaded.iter().all(Patch::is_loaded));
    let firsts: Vec<f32> = loaded
        .iter()
        .map(|p| p.view::<f32>().unwrap()[[0, 0]])
        .collect();
    assert_eq!(firsts, [0.0, 1000.0, 2000.0]);
}

#[test]
fn more_members_than_threads_load_in_order() {
    let count = 4 * std::thread::available_parallelism().map_or(1, usize::from);
    let patches: Vec<Patch> = (0..count)
        .map(|k| trace("IU", "ANMO", 60 * k as i64, 50, k as f32))
        .collect();
    let loaded = Spool::new(patches).unwrap().load_all().unwrap();
    assert!(loaded.iter().all(Patch::is_loaded));
    for (k, patch) in loaded.iter().enumerate() {
        assert_eq!(patch.view::<f32>().unwrap()[[0, 49]], k as f32 + 49.0);
    }
}

#[test]
fn selectors_are_refused_at_select_as_dascore_refuses_them() {
    let spool = Spool::new(traces()).unwrap();
    let (kind, message) = refusal(spool.select(&[("nope", Query::Equal("x".into()))]));
    assert_eq!(kind, Kind::InvalidSpoolQuery);
    assert!(message.starts_with("'nope' is neither an attribute nor a coordinate"));
    // a coordinate of no text takes a range only
    let (kind, message) = refusal(spool.select(&[("time", Query::Glob("HH*".into()))]));
    assert_eq!(kind, Kind::InvalidSpoolQuery);
    assert!(message.ends_with("Got 'HH*'."), "{message}");
    // labels, which dascore takes as a list, a range's two ends
    let (kind, message) = refusal(spool.select(&[("time", Query::In(vec!["0".into()]))]));
    assert_eq!(kind, Kind::Parameter);
    assert_eq!(
        message,
        "Coordinate range for 'time' must be a length 2 sequence."
    );
    let two = Query::In(vec!["0".into(), "1".into()]);
    assert_eq!(
        refusal(spool.select(&[("time", two)])).0,
        Kind::InvalidSpoolQuery
    );
    let open = Range::new(End::Open, End::Open);
    let (kind, message) = refusal(spool.select(&[("station", open.into())]));
    assert_eq!(kind, Kind::InvalidSpoolQuery);
    assert_eq!(message, "Range (None, None) has no usable bounds.");
    let numbers = Range::new(End::Int(0), End::Int(5));
    let (kind, _) = refusal(spool.select(&[("time", numbers.into())]));
    assert_eq!(kind, Kind::Type);
    let (kind, message) = refusal(spool.iselect(&[("station", Samples::Range(Some(0), None))]));
    assert_eq!(kind, Kind::InvalidSpoolQuery);
    assert_eq!(
        message,
        "samples=True selections are coordinate-only; got attrs ['station']."
    );
    let (kind, _) = refusal(spool.iselect(&[("time", Samples::At(3))]));
    assert_eq!(kind, Kind::InvalidSpoolQuery);
}

/// An empty spool, made of no patches or left by a selection, gives an empty
/// spool, whatever names are asked of it; one with patches refuses a name.
#[test]
fn an_empty_spool_selects_and_merges_as_an_empty_spool() {
    let full = Spool::new(traces()).unwrap();
    let left = full
        .select(&[("station", Query::Equal("NONE".into()))])
        .unwrap();
    let merged = left.merge("time").unwrap();
    let since = Range::new(End::Time(T0), End::Open);
    let grouped = Merge::default().group(["station", "nope"]);
    let joined = Concatenate::default().group(["station", "nope"]);
    for empty in [Spool::new([]).unwrap(), left, merged] {
        let outs = [
            empty.select(&[("time", since.into())]),
            empty.select(&[("nope", Query::Equal("x".into()))]),
            empty.iselect(&[("time", Samples::Range(Some(0), Some(5)))]),
            empty.merge_with("time", &grouped),
            empty.concatenate("time", &joined),
        ];
        for out in outs {
            assert!(out.unwrap().is_empty().unwrap());
        }
    }
    for out in [
        full.select(&[("nope", Query::Equal("x".into()))]),
        full.iselect(&[("nope", Samples::Range(Some(0), Some(5)))]),
        full.merge_with("time", &grouped),
        full.concatenate("time", &joined),
    ] {
        assert_eq!(refusal(out).0, Kind::InvalidSpoolQuery);
    }
}

/// One patch along `x`, from 12 by 1, with `y` riding it unevenly.
fn ridden() -> Patch {
    let y = build::labelled(&Column::f64s(vec![1.0, 3.0, 6.0, 10.0]), None, 256).unwrap();
    let coords = manager(
        &["x"],
        vec![
            ("x", None, range(12i64, 1, 4, None).unwrap()),
            ("y", Some("x"), y),
        ],
    )
    .unwrap();
    Patch::new(
        Data::from_vec(vec![0f64; 4], vec![4]).unwrap(),
        coords,
        Attrs::new(),
    )
    .unwrap()
}

fn ys(patch: &Patch) -> Vec<f64> {
    match patch.coordinate("y").unwrap().labels().unwrap() {
        Some(Labels::Float(y)) => y,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_rider_cut_with_its_dimension_selects_by_its_labels() {
    let spool = Spool::new([ridden()]).unwrap();
    let to_14 = Range::new(End::Open, End::Int(14));
    let cut = spool.select(&[("x", to_14.into())]).unwrap();
    // the cut leaves the rider's range unknown: its labels are read before
    // a range on it selects, so a range holding them keeps the member
    let wide = Range::new(End::Open, End::Float(100.0));
    let kept = cut.select(&[("y", wide.into())]).unwrap();
    assert_eq!(ys(&kept.get(0).unwrap()), [1.0, 3.0, 6.0]);
    let narrow = Range::new(End::Float(2.0), End::Float(6.0));
    let member = cut.select(&[("y", narrow.into())]).unwrap().get(0).unwrap();
    assert_eq!(ys(&member), [3.0, 6.0]);
    let samples = spool
        .iselect(&[("x", Samples::Range(Some(1), None))])
        .unwrap();
    let member = samples
        .select(&[("y", narrow.into())])
        .unwrap()
        .get(0)
        .unwrap();
    assert_eq!(ys(&member), [3.0, 6.0]);
    // the spools selected from still apply their own selections
    assert_eq!(ys(&cut.get(0).unwrap()), [1.0, 3.0, 6.0]);
}

/// One patch along `x`, its labels `runs` runs of ten, each run 100 after
/// the last.
fn holed(runs: usize) -> Patch {
    let parts: Vec<_> = (0..runs)
        .map(|r| match range(r as f64 * 100.0, 1.0, 10, None).unwrap() {
            Coord::Numeric(c) => c,
            other => panic!("{other:?}"),
        })
        .collect();
    let x = Coord::from(concat(&parts, true).unwrap());
    let n = runs * 10;
    let coords = manager(&["x"], vec![("x", None, x)]).unwrap();
    let data = Data::from_vec((0..n).map(|i| i as f64).collect(), vec![n]).unwrap();
    Patch::new(data, coords, Attrs::new()).unwrap()
}

fn xs(patch: &Patch) -> Vec<f64> {
    match patch.coordinate("x").unwrap().labels().unwrap() {
        Some(Labels::Float(x)) => x,
        other => panic!("{other:?}"),
    }
}

#[test]
fn ranges_clip_to_more_runs_than_the_index_holds() {
    let spool = Spool::new([holed(300), holed(3)]).unwrap();
    let between = |lo: f64, hi: End| Query::from(Range::new(End::Float(lo), hi));
    // across a hole: the samples either side of it
    let across = spool
        .select(&[("x", between(505.0, End::Float(602.0)))])
        .unwrap();
    let member = across.get(0).unwrap();
    assert_eq!(
        xs(&member),
        [505.0, 506.0, 507.0, 508.0, 509.0, 600.0, 601.0, 602.0]
    );
    assert_eq!(member.view::<f64>().unwrap()[[5]], 60.0);
    assert_eq!(across.len().unwrap(), 1);
    // past every run but some of the first patch's
    let late = spool
        .select(&[("x", between(27_020.0, End::Open))])
        .unwrap();
    assert_eq!(late.len().unwrap(), 1);
    assert_eq!(xs(&late.get(0).unwrap()).len(), 290);
    // in a hole, and in the hole after the last run
    let hole = spool
        .select(&[("x", between(520.0, End::Float(599.0)))])
        .unwrap();
    assert!(hole.is_empty().unwrap());
    let after = spool
        .select(&[("x", between(29_920.0, End::Open))])
        .unwrap();
    assert!(after.is_empty().unwrap());
    // a range ending in a hole ends the member at the run before it
    let twice = spool
        .select(&[("x", between(520.0, End::Float(650.0)))])
        .unwrap()
        .select(&[("x", between(615.0, End::Float(640.0)))])
        .unwrap();
    assert!(twice.is_empty().unwrap());
}

#[test]
fn a_clone_shares_its_members() {
    let spool = Spool::new(traces())
        .unwrap()
        .select(&[("network", Query::Equal("UW".into()))])
        .unwrap();
    let clone = spool.clone();
    assert_eq!(stations(&clone), stations(&spool));
    assert_eq!(format!("{spool:?}"), "Spool { .. }");
}
