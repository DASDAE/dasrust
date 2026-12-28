//! The manager's invariants, over small managers of stored labels.

use std::any::Any;
use std::sync::Arc;

use super::index::Key;
use super::*;
use crate::coords::build::{self, Snap, Step};
use crate::coords::index::Slice;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::window::Window;
use crate::values::store::Held;
use crate::values::{CoordDType, DType, Erased, Opaque, Store};

/// Labels stored as given, in a store of this dtype, byte order and shape.
fn stored(dtype: DType, big: bool, shape: Vec<usize>, bytes: Vec<u8>) -> Arc<Store> {
    Arc::new(Store::new(dtype, big, shape, bytes))
}

fn labelled(store: Arc<Store>, units: Option<&str>) -> Coord {
    let units = units.map(Arc::from);
    Coord::Numeric(Arc::new(NumericCoord::from_labels(store, units).unwrap()))
}

fn int_bytes(values: &[i64], big: bool) -> Vec<u8> {
    let order = |v: &i64| {
        if big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    values.iter().flat_map(order).collect()
}

fn ints(values: &[i64]) -> Coord {
    labelled(int_store(values, false), None)
}

fn int_store(values: &[i64], big: bool) -> Arc<Store> {
    stored(DType::I64, big, vec![values.len()], int_bytes(values, big))
}

fn floats(values: &[f64], shape: Vec<usize>) -> Coord {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    labelled(stored(DType::F64, false, shape, bytes), None)
}

fn times(ticks: &[i64]) -> Coord {
    let bytes = int_bytes(ticks, false);
    let store = stored(DType::ns(false), false, vec![ticks.len()], bytes);
    labelled(store, None)
}

/// The coordinate `get_coord(data=...)` reads these labels as.
fn inferred(store: Arc<Store>, step: Option<Step>) -> Coord {
    Coord::Numeric(build::from_data(store, step, Snap::Exact, None, None, 64).unwrap())
}

/// numpy's `<U{width}` of these strings, the width the longest one's.
fn text_store(items: &[&str], shape: Vec<usize>) -> Store {
    let width = items
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut bytes = vec![];
    for item in items {
        let points: Vec<u32> = item.chars().map(u32::from).collect();
        for k in 0..width {
            bytes.extend(points.get(k).copied().unwrap_or(0).to_le_bytes());
        }
    }
    Store::new(DType::Str(width), false, shape, bytes)
}

fn text(items: &[&str]) -> Coord {
    let store = text_store(items, vec![items.len()]);
    Coord::Text(Arc::new(StringCoord::new(Arc::new(store)).unwrap()))
}

fn int_labels(coord: &Coord) -> Vec<i128> {
    let values = coord.labels().unwrap();
    values.nums().map(|v| v.int_value().unwrap()).collect()
}

fn float_labels(coord: &Coord) -> Vec<f64> {
    coord.labels().unwrap().nums().map(|v| v.as_f64()).collect()
}

fn texts(coord: &Coord) -> (Vec<String>, DType) {
    let Coord::Text(t) = coord else {
        panic!("not a string coordinate: {coord:?}")
    };
    let n = t.values().len();
    ((0..n).map(|i| t.text(i)).collect(), t.store().dtype.clone())
}

fn numeric(coord: &Coord) -> &Arc<NumericCoord> {
    coord.numeric().expect("a numeric coordinate")
}

fn entry(name: &str, dims: &[&str], coord: Coord) -> Entry {
    Entry {
        name: name.to_string(),
        dims: dims.iter().map(|d| d.to_string()).collect(),
        coord,
    }
}

fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// time (3) and x (2), lat and alt riding x, edges on time.
fn manager() -> Arc<CoordManager> {
    let entries = vec![
        entry("time", &["time"], ints(&[0, 5, 10])),
        entry("x", &["x"], ints(&[1, 2])),
        entry("lat", &["x"], ints(&[7, 3])),
        entry("alt", &["x"], ints(&[9, 9])),
        entry("time_start", &["time"], ints(&[0, 5, 10])),
        entry("time_stop", &["time"], ints(&[5, 10, 15])),
    ];
    Arc::new(CoordManager::new(names(&["time", "x"]), entries, false).unwrap())
}

#[test]
fn validation_names_what_is_wrong() {
    let missing = CoordManager::new(names(&["time"]), vec![], false).unwrap_err();
    assert_eq!(missing.validated, Some(MODEL));
    assert_eq!(missing.args.len(), 1);
    let entries = vec![
        entry("time", &["time"], ints(&[0, 1])),
        entry("lat", &["time"], ints(&[1])),
    ];
    let shape = CoordManager::new(names(&["time"]), entries, false).unwrap_err();
    assert_eq!(shape.kind, Kind::Coord);
    let entries = vec![entry("time", &[], ints(&[0, 1]))];
    let loose = CoordManager::new(names(&["time"]), entries, false).unwrap_err();
    assert_eq!(loose.kind, Kind::Assertion);
}

#[test]
fn cell_edges_hold_each_label() {
    let entries = vec![
        entry("time", &["time"], ints(&[0, 5])),
        entry("time_start", &["time"], ints(&[1, 5])),
        entry("time_stop", &["time"], ints(&[5, 10])),
    ];
    let err = CoordManager::new(names(&["time"]), entries, false).unwrap_err();
    assert!(err.template.contains("start <= label"));
}

#[test]
fn shape_of_dimensionless_manager_is_zero() {
    let empty = CoordManager::new(vec![], vec![], false).unwrap();
    assert_eq!(empty.shape().unwrap(), vec![0]);
    let scalar = CoordManager::new(vec![], vec![], true).unwrap();
    assert!(scalar.shape().unwrap().is_empty());
    assert_eq!(manager().shape().unwrap(), vec![3, 2]);
}

#[test]
fn groups_use_each_dimension_once() {
    let cm = manager();
    let one = select::groups(&cm, &names(&["time", "x", "nope"]));
    assert_eq!(one, vec![names(&["time", "x"])]);
    let rounds = select::groups(&cm, &names(&["x", "lat", "alt"]));
    assert_eq!(
        rounds,
        vec![names(&["alt"]), names(&["lat"]), names(&["x"])]
    );
    assert!(select::groups(&cm, &names(&["nope"])).is_empty());
}

#[test]
fn renaming_a_dimension_renames_its_edges() {
    let cm = manager();
    let out = reshape::rename(&cm, &[("time".into(), "t".into())]).unwrap();
    assert_eq!(out.dims, names(&["t", "x"]));
    assert!(out.cell_edges("t").is_some());
    assert_eq!(out.entry("t_start").unwrap().dims, names(&["t"]));
}

#[test]
fn transpose_fills_in_the_ellipsis() {
    let cm = manager();
    let out = reshape::transpose(&cm, &[Some("x".into()), None]).unwrap();
    assert_eq!(out.dims, names(&["x", "time"]));
    let same = reshape::transpose(&cm, &[None]).unwrap();
    assert!(Arc::ptr_eq(&same, &cm));
    let twice = reshape::transpose(&cm, &[Some("x".into()), Some("x".into())]);
    assert_eq!(twice.unwrap_err().kind, Kind::Parameter);
}

#[test]
fn dropping_a_dimension_drops_its_riders_and_empties_its_axis() {
    let cm = manager();
    let (out, emptied) = reshape::drop_coords(&cm, &names(&["x"])).unwrap();
    assert_eq!(out.dims, names(&["time"]));
    assert_eq!(out.names(), names(&["time", "time_start", "time_stop"]));
    assert_eq!(emptied, Some(vec![false, true]));
    let (same, none) = reshape::drop_coords(&cm, &names(&["nope"])).unwrap();
    assert!(Arc::ptr_eq(&same, &cm) && none.is_none());
}

#[test]
fn indexing_a_dimension_indexes_its_riders() {
    let cm = manager();
    let keys = vec![("x".to_string(), Key::Positions(vec![1]))];
    let out = index::apply_indexers(&cm, &keys, &[], false, 64).unwrap();
    assert_eq!(out.shape().unwrap(), vec![3, 1]);
    assert_eq!(
        out.coord("lat")
            .unwrap()
            .labels()
            .unwrap()
            .get(0)
            .int_value(),
        Some(3)
    );
    let keys = vec![("x".to_string(), Key::Int(0))];
    let out = index::apply_indexers(&cm, &keys, &[], false, 64).unwrap();
    assert_eq!(out.dims, names(&["time"]));
    assert!(out.entry("lat").unwrap().dims.is_empty());
    let keys = vec![("time".to_string(), Key::Slice(Slice::new(Some(1), None)))];
    let out = index::apply_indexers(&cm, &keys, &[], false, 64).unwrap();
    assert_eq!(out.coord("time_stop").unwrap().length().unwrap(), 2);
}

#[test]
fn translation_finds_a_whole_offset() {
    let delta = update::translation_delta(&ints(&[2, 7, 13]), &ints(&[5, 10, 16])).unwrap();
    // integers translate by a Python int, as `.item()` gives them
    assert!(matches!(delta, Some(Num::PyInt(3))), "{delta:?}");
    let none = update::translation_delta(&ints(&[0, 5, 10]), &ints(&[3, 8, 14])).unwrap();
    assert!(none.is_none());
}

#[test]
fn translation_needs_like_shapes_units_and_kinds() {
    let delta = |a: &Coord, b: &Coord| update::translation_delta(a, b).unwrap();
    let units = |values: &[i64], units| labelled(int_store(values, false), units);
    assert!(delta(&ints(&[0, 5]), &ints(&[3, 8, 13])).is_none());
    assert!(delta(&ints(&[]), &ints(&[])).is_none());
    let metres = units(&[0, 5, 13], Some("m"));
    assert!(delta(&metres, &units(&[3, 8, 16], None)).is_some());
    assert!(delta(&metres, &units(&[3, 8, 16], Some("m"))).is_some());
    assert!(delta(&metres, &units(&[3, 8, 16], Some("ft"))).is_none());
    assert!(delta(&ints(&[0, 5, 13]), &times(&[3, 8, 16])).is_none());
    // booleans are no numbers to translate, though their ints would match
    let bools = labelled(stored(DType::Bool, false, vec![2], vec![0, 1]), None);
    assert!(delta(&bools, &ints(&[3, 4])).is_none());
    let moved = delta(&times(&[0, 5, 13]), &times(&[3, 8, 16]));
    assert!(
        matches!(moved, Some(Num::Time(3, t)) if t.delta),
        "{moved:?}"
    );
    let shifted = |a: &[f64], b: &[f64]| delta(&floats(a, vec![3]), &floats(b, vec![3]));
    let step = shifted(&[0.0, 0.5, 1.5], &[0.25, 0.75, 1.75]);
    assert!(
        matches!(step, Some(Num::PyFloat(x)) if x == 0.25),
        "{step:?}"
    );
}

#[test]
fn a_translation_carries_float_cell_edges() {
    let entries = vec![
        entry("time", &["time"], floats(&[0.0, 0.5, 1.5], vec![3])),
        entry("time_start", &["time"], floats(&[0.0, 0.5, 1.5], vec![3])),
        entry("time_stop", &["time"], floats(&[0.5, 1.5, 2.0], vec![3])),
    ];
    let cm = Arc::new(CoordManager::new(names(&["time"]), entries, false).unwrap());
    let new = floats(&[0.25, 0.75, 1.75], vec![3]);
    let change = update::Update::adding(vec![reshape::nested("time", names(&["time"]), new)]);
    let out = update::update(&cm, change, 64).unwrap();
    let edge = |name: &str| float_labels(out.coord(name).unwrap());
    assert_eq!(edge("time_start"), vec![0.25, 0.75, 1.75]);
    assert_eq!(edge("time_stop"), vec![0.75, 1.75, 2.25]);
}

#[test]
fn equality_ignores_dimension_order_and_privates() {
    let cm = manager();
    let turned = reshape::transpose(&cm, &[]).unwrap();
    assert!(reshape::equals(&cm, &turned).unwrap());
    let mut entries = cm.entries.clone();
    entries.push(entry("_hidden", &["x"], ints(&[0, 0])));
    let private = CoordManager::new(cm.dims.clone(), entries, false).unwrap();
    assert!(reshape::equals(&cm, &private).unwrap());
    let (fewer, _) = reshape::drop_coords(&cm, &names(&["lat"])).unwrap();
    assert!(!reshape::equals(&cm, &fewer).unwrap());
}

#[test]
fn equality_asks_for_the_same_units() {
    let held = |units: Option<&str>| {
        let coord = labelled(int_store(&[0, 1, 2], false), units);
        CoordManager::new(names(&["x"]), vec![entry("x", &["x"], coord)], false).unwrap()
    };
    for (a, b, same) in [
        (None, None, true),
        (Some("m"), Some("m"), true),
        (Some("m"), Some("meter"), true),
        (Some("degC"), Some("degC"), true),
        (Some("m"), Some("ft"), false),
        (Some("m"), Some("100 cm"), false),
        (Some("m"), None, false),
    ] {
        assert_eq!(
            reshape::equals(&held(a), &held(b)).unwrap(),
            same,
            "{a:?} {b:?}"
        );
        assert_eq!(
            reshape::equals(&held(b), &held(a)).unwrap(),
            same,
            "{b:?} {a:?}"
        );
    }
}

#[test]
fn cell_edges_ride_their_dimension_alone() {
    let entries = vec![
        entry("time", &["time"], ints(&[0, 5, 10])),
        entry("x", &["x"], ints(&[1, 2, 3])),
        entry("time_start", &["x"], ints(&[0, 5, 10])),
        entry("time_stop", &["time"], ints(&[5, 10, 15])),
    ];
    let err = CoordManager::new(names(&["time", "x"]), entries, false).unwrap_err();
    assert!(err.template.contains("1-D"), "{}", err.template);
}

#[test]
fn cell_edges_run_the_way_the_labels_run() {
    // descending labels that ascending edges would hold
    let entries = vec![
        entry("time", &["time"], ints(&[10, 5, 0])),
        entry("time_start", &["time"], ints(&[-3, -2, -1])),
        entry("time_stop", &["time"], ints(&[11, 12, 13])),
    ];
    let err = CoordManager::new(names(&["time"]), entries, false).unwrap_err();
    assert!(err.template.contains("monotone"), "{}", err.template);
    // one label has no direction to share
    let falling = inferred(int_store(&[4], false), Some(Step::Num(Num::PyInt(-1))));
    assert!(falling.reverse_sorted().unwrap());
    let entries = vec![
        entry("time", &["time"], ints(&[5])),
        entry("time_start", &["time"], falling),
        entry("time_stop", &["time"], ints(&[6])),
    ];
    assert!(CoordManager::new(names(&["time"]), entries, false).is_ok());
}

#[test]
fn datetime_labels_do_not_compare_with_integer_edges() {
    let seconds = |values: &[i64]| labelled(int_store(values, false), Some("s"));
    let entries = vec![
        entry("time", &["time"], times(&[0, 10])),
        entry("time_start", &["time"], seconds(&[0, 1])),
        entry("time_stop", &["time"], seconds(&[2, 3])),
    ];
    let err = CoordManager::new(names(&["time"]), entries, false).unwrap_err();
    assert_eq!(err.kind, Kind::Type);
    assert!(err.template.contains("'less_equal'"), "{}", err.template);
}

/// time (2) and x of these labels, with these coordinates riding x.
fn riding_x(x: &[i64], riders: Vec<(&str, Coord)>) -> CoordManager {
    let mut entries = vec![
        entry("time", &["time"], ints(&[0, 1])),
        entry("x", &["x"], ints(x)),
    ];
    entries.extend(riders.into_iter().map(|(n, c)| entry(n, &["x"], c)));
    CoordManager::new(names(&["time", "x"]), entries, false).unwrap()
}

fn on_x(cm: &CoordManager, key: Key) -> CoordManager {
    index::apply_indexers(cm, &[("x".to_string(), key)], &[], false, 64).unwrap()
}

#[test]
fn a_lone_label_is_native_and_a_grids_keeps_its_byte_order() {
    let riders = vec![
        ("lat", ints(&[7, 3, 5])),
        ("big", labelled(int_store(&[7, 3, 5], true), None)),
        ("grid", inferred(int_store(&[0, 5, 10], true), None)),
        ("name", text(&["abc", "d", "ef"])),
    ];
    let out = on_x(&riding_x(&[1, 2, 4], riders), Key::Int(1));
    for name in ["lat", "big", "grid"] {
        assert!(out.entry(name).unwrap().dims.is_empty());
    }
    assert_eq!(int_labels(out.coord("lat").unwrap()), vec![3]);
    // numpy's scalar of a stored label is native; a grid's label is computed
    let big = numeric(out.coord("big").unwrap());
    assert_eq!(
        (int_labels(&big.clone().into()), big.dtype.big_endian),
        (vec![3], false)
    );
    let grid = numeric(out.coord("grid").unwrap());
    assert_eq!(
        (int_labels(&grid.clone().into()), grid.dtype.big_endian),
        (vec![5], true)
    );
    assert_eq!(
        texts(out.coord("name").unwrap()),
        (vec!["d".into()], DType::Str(1))
    );
}

#[test]
fn text_taken_is_as_wide_as_its_longest_label() {
    let cm = riding_x(&[1, 2, 4], vec![("name", text(&["abc", "d", "ef"]))]);
    let name = |key| on_x(&cm, key).coord("name").unwrap().clone();
    let one = name(Key::Positions(vec![1]));
    assert_eq!(texts(&one), (vec!["d".into()], DType::Str(1)));
    let two = name(Key::Slice(Slice::new(Some(1), None)));
    let held = (vec!["d".into(), "ef".into()], DType::Str(2));
    assert_eq!(texts(&two), held);
}

#[test]
fn opaque_labels_are_taken_as_stored() {
    let dtype = DType::Opaque(Opaque {
        descr: "<c16".into(),
        name: "complex128".into(),
        itemsize: 16,
        kind: 'c',
    });
    let bytes: Vec<u8> = (0..6u8).flat_map(|v| f64::from(v).to_le_bytes()).collect();
    let complex = labelled(stored(dtype.clone(), false, vec![3], bytes.clone()), None);
    let cm = riding_x(&[1, 2, 4], vec![("c", complex)]);
    // from the whole store, and from a window of it
    let sliced = on_x(&cm, Key::Slice(Slice::new(Some(1), None)));
    for (cm, i) in [(&cm, 1), (&sliced, 0)] {
        let out = on_x(cm, Key::Int(i));
        let c = numeric(out.coord("c").unwrap());
        assert!(c.shape.is_empty() && *c.num_dtype() == dtype);
        assert_eq!(c.lone_window().unwrap().store.bytes(), &bytes[16..32]);
    }
}

#[test]
fn a_lone_big_endian_complex_label_is_native() {
    // numpy's `np.array([1+2j, 3+4j, 5+6j], ">c16")[1]` is the native <c16 3+4j
    let opaque = |descr: &str| {
        DType::Opaque(Opaque {
            descr: descr.into(),
            name: "complex128".into(),
            itemsize: 16,
            kind: 'c',
        })
    };
    let parts = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let bytes: Vec<u8> = parts.iter().flat_map(|v| v.to_be_bytes()).collect();
    let complex = labelled(stored(opaque(">c16"), true, vec![3], bytes), None);
    let cm = riding_x(&[1, 2, 4], vec![("c", complex)]);
    let sliced = on_x(&cm, Key::Slice(Slice::new(Some(1), None)));
    let native: Vec<u8> = [3.0f64, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    for (cm, i) in [(&cm, 1), (&sliced, 0)] {
        let out = on_x(cm, Key::Int(i));
        let c = numeric(out.coord("c").unwrap());
        let store = &c.lone_window().unwrap().store;
        assert_eq!((&store.dtype, store.big_endian), (&opaque("<c16"), false));
        assert_eq!(store.bytes(), &native[..]);
    }
}

#[test]
fn a_window_is_read_through_its_offset_and_stride() {
    let window = |values: &[i64], step| {
        let Coord::Numeric(c) = ints(values) else {
            unreachable!()
        };
        let slice = Slice {
            step: Some(step),
            ..Slice::ALL
        };
        crate::coords::index::sliced(&c, slice).unwrap()
    };
    // [5, 3, 7] read back from the end, and [7, 5, 1] every other label
    let windows = [
        (window(&[7, 3, 5], -1), 0, 5),
        (window(&[7, 3, 5], -1), 2, 7),
        (window(&[7, 3, 5, 9, 1], 2), 1, 5),
    ];
    for (rider, i, label) in windows {
        assert!(rider.lone_window().is_some_and(|w| !w.is_whole()));
        let cm = riding_x(&[1, 2, 4], vec![("lat", rider.into())]);
        let out = on_x(&cm, Key::Int(i));
        assert_eq!(int_labels(out.coord("lat").unwrap()), vec![label]);
    }
}

#[test]
fn labels_come_in_their_coordinates_dtype() {
    // a window of integers in a float coordinate, as a slice of a
    // concatenation of the two leaves one
    let window = Run::Labels(Window::whole(int_store(&[7, 3, 5], false)));
    let dtype = CoordDType::native(DType::F64);
    let mixed = NumericCoord::new(vec![window], Some(dtype), None, None).unwrap();
    let cm = riding_x(&[1, 2, 4], vec![("m", mixed.into())]);
    let out = on_x(&cm, Key::Int(1));
    let m = out.coord("m").unwrap();
    assert_eq!(*numeric(m).num_dtype(), DType::F64);
    assert_eq!(float_labels(m), vec![3.0]);
}

/// Python objects, which the engine reads no bytes of; a lone one taken is
/// the text numpy reads it as.
struct Objects(Vec<&'static str>, Vec<u8>);

// SAFETY: the bytes are owned and never written.
unsafe impl Held for Objects {
    fn bytes(&self) -> &[u8] {
        &self.1
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn taken(&self, flat: &[usize], shape: &[usize]) -> Option<std::result::Result<Store, Erased>> {
        let items: Vec<&str> = flat.iter().map(|i| self.0[*i]).collect();
        shape.is_empty().then(|| Ok(text_store(&items, vec![])))
    }
}

#[test]
fn a_lone_object_read_as_text_is_a_string_coordinate() {
    let dtype = DType::Opaque(Opaque {
        descr: "|O".into(),
        name: "object".into(),
        itemsize: 8,
        kind: 'O',
    });
    let held = Arc::new(Objects(vec!["a", "bb", "c"], vec![0; 24]));
    let objects = labelled(Arc::new(Store::hashed(dtype, false, vec![3], held)), None);
    let out = on_x(&riding_x(&[1, 2, 4], vec![("o", objects)]), Key::Int(1));
    assert_eq!(
        texts(out.coord("o").unwrap()),
        (vec!["bb".into()], DType::Str(2))
    );
}

#[test]
fn labels_collapse_to_a_grid_only_where_exact() {
    let z = [0.0, 10.0, 1.0, 11.0, 2.0 + 1e-12, 12.0, 3.0, 13.0];
    let entries = vec![
        entry("time", &["time"], ints(&[0, 1, 2, 3])),
        entry("x", &["x"], ints(&[1, 2])),
        entry("z", &["time", "x"], floats(&z, vec![4, 2])),
    ];
    let cm = CoordManager::new(names(&["time", "x"]), entries, false).unwrap();
    let column = |i| on_x(&cm, Key::Int(i)).coord("z").unwrap().clone();
    let jittered = column(0);
    assert!(!numeric(&jittered).evenly_sampled());
    assert_eq!(float_labels(&jittered), vec![0.0, 1.0, 2.0 + 1e-12, 3.0]);
    let even = column(1);
    assert!(numeric(&even).evenly_sampled());
    assert_eq!(float_labels(&even), vec![10.0, 11.0, 12.0, 13.0]);
}

#[test]
fn a_grid_rider_keeps_its_runs_when_sliced() {
    let grid = inferred(int_store(&[0, 5, 10, 15], true), None);
    let cm = riding_x(&[1, 2, 4, 9], vec![("g", grid)]);
    let out = on_x(&cm, Key::Slice(Slice::new(Some(1), None)));
    let g = out.coord("g").unwrap();
    assert!(numeric(g).evenly_sampled());
    assert_eq!(int_labels(g), vec![5, 10, 15]);
    // monotonic positions leave holes, each side its own run
    let out = on_x(&cm, Key::Positions(vec![0, 1, 3]));
    let g = out.coord("g").unwrap();
    assert_eq!(numeric(g).runs_count(), 2);
    assert_eq!(int_labels(g), vec![0, 5, 15]);
}

#[test]
fn an_emptied_rider_is_empty_labels() {
    let grid = || inferred(int_store(&[0, 5, 10], true), None);
    let cm = riding_x(&[1, 2, 4], vec![("g", grid())]);
    for key in [
        Key::Slice(Slice::new(Some(3), None)),
        Key::Positions(vec![]),
    ] {
        let out = on_x(&cm, key);
        let g = numeric(out.coord("g").unwrap());
        assert!(!g.is_blank() && g.lone_window().is_some());
        assert_eq!((g.shape.clone(), g.dtype.big_endian), (vec![0], true));
    }
}

#[test]
fn riders_left_on_no_dimension_drop_where_asked_or_blank() {
    let blank = NumericCoord::blank(vec![3], None, None, None, None, None).unwrap();
    let riders = vec![("lat", ints(&[7, 3, 5])), ("b", blank.into())];
    let cm = riding_x(&[1, 2, 4], riders);
    let keys = [("x".to_string(), Key::Int(0))];
    let kept = index::apply_indexers(&cm, &keys, &[], false, 64).unwrap();
    assert_eq!(kept.names(), names(&["time", "x", "lat"]));
    let dropped = index::apply_indexers(&cm, &keys, &[], true, 64).unwrap();
    assert_eq!(dropped.names(), names(&["time"]));
}

#[test]
fn selected_coordinates_go_in_as_given() {
    let cm = riding_x(&[1, 2, 4], vec![("lat", ints(&[7, 3, 5]))]);
    let chosen = ints(&[2]);
    let keys = [("x".to_string(), Key::Positions(vec![1]))];
    let selected = [("x".to_string(), chosen.clone())];
    let out = index::apply_indexers(&cm, &keys, &selected, false, 64).unwrap();
    assert!(out.coord("x").unwrap().same(&chosen));
    assert_eq!(int_labels(out.coord("lat").unwrap()), vec![3]);
}

#[test]
fn reducing_every_dimension_leaves_a_scalar() {
    let entries = vec![entry("time", &["time"], ints(&[0, 5]))];
    let cm = CoordManager::new(names(&["time"]), entries, false).unwrap();
    let keys = [("time".to_string(), Key::Int(1))];
    let out = index::apply_indexers(&cm, &keys, &[], false, 64).unwrap();
    assert!(out.scalar && out.shape().unwrap().is_empty());
    // the dimensionless placeholder indexed by nothing stays one
    let empty = CoordManager::new(vec![], vec![], false).unwrap();
    let out = index::apply_indexers(&empty, &[], &[], false, 64).unwrap();
    assert_eq!(out.shape().unwrap(), vec![0]);
}

#[test]
fn decimating_takes_every_step_on_the_dimension() {
    let out = reshape::decimate(&manager(), &[("time".into(), 2)], 64).unwrap();
    assert_eq!(int_labels(out.coord("time").unwrap()), vec![0, 10]);
    assert_eq!(int_labels(out.coord("time_start").unwrap()), vec![0, 10]);
    assert_eq!(int_labels(out.coord("time_stop").unwrap()), vec![5, 15]);
}

#[test]
fn flipping_reverses_the_dimension_and_its_riders() {
    let out = reshape::flip(&manager(), &names(&["x"]), 64).unwrap();
    assert_eq!(int_labels(out.coord("x").unwrap()), vec![2, 1]);
    assert_eq!(int_labels(out.coord("lat").unwrap()), vec![3, 7]);
}

#[test]
fn snapping_drops_the_dimensions_cell_edges() {
    let cm = manager();
    // the same labels as a grid: a translation by nothing
    let grid = inferred(int_store(&[0, 5, 10], false), None);
    let out = reshape::snapped(&cm, vec![("time".into(), grid)], 64).unwrap();
    assert!(out.cell_edges("time").is_none());
    assert!(numeric(out.coord("time").unwrap()).evenly_sampled());
}

#[test]
fn managers_differ_where_a_coordinate_or_the_scalar_flag_differs() {
    let cm = manager();
    let lat = vec![("lat".to_string(), ints(&[7, 4]))];
    assert!(!reshape::equals(&cm, &reshape::replaced(&cm, lat).unwrap()).unwrap());
    let empty = CoordManager::new(vec![], vec![], false).unwrap();
    let scalar = CoordManager::new(vec![], vec![], true).unwrap();
    assert!(!reshape::equals(&empty, &scalar).unwrap());
}
