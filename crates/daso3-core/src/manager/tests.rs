//! The manager's invariants, over small managers of stored integers.

use std::sync::Arc;

use super::index::Key;
use super::*;
use crate::coords::index::Slice;
use crate::coords::numeric::NumericCoord;
use crate::values::{DType, Store};

fn ints(values: &[i64]) -> Coord {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let store = Arc::new(Store::new(DType::I64, false, vec![values.len()], bytes));
    Coord::Numeric(Arc::new(NumericCoord::from_labels(store, None).unwrap()))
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
    let delta = update::translation_delta(&ints(&[0, 5, 10]), &ints(&[3, 8, 13])).unwrap();
    assert_eq!(delta.and_then(|d| d.int_value()), Some(3));
    let none = update::translation_delta(&ints(&[0, 5, 10]), &ints(&[3, 8, 14])).unwrap();
    assert!(none.is_none());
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
fn reprs_read_as_python_writes_them() {
    assert_eq!(py_repr("time"), "'time'");
    assert_eq!(py_repr("it's"), "\"it's\"");
    assert_eq!(py_repr("a'\"b"), "'a\\'\"b'");
    assert_eq!(py_repr("x\ny"), "'x\\ny'");
    assert_eq!(py_tuple(&["a"]), "('a',)");
    assert_eq!(py_tuple::<&str>(&[]), "()");
    assert_eq!(py_tuple(&["a", "b"]), "('a', 'b')");
    assert_eq!(py_ints(&[3]), "(3,)");
    assert_eq!(py_ints(&[3, 4]), "(3, 4)");
    assert_eq!(py_list(&["x"]), "['x']");
}
