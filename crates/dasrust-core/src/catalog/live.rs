//! The relation of patches held in memory, a `Resolver::Live` row each, in
//! the order given: their coordinates' definitions and envelopes, and the
//! attrs the index holds, as a memory spool's base reads them. The
//! bindings build the same columns from dascore's objects
//! (`dasrust-py`'s `spool::memory`) until they move onto this.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{BooleanArray, Float64Array, Int64Array, PrimitiveArray};

use crate::catalog::names::{Status, status};
use crate::catalog::pred::{Typed, Value};
use crate::coords::Coord;
use crate::error::{Error, Kind as ErrorKind, Result};
use crate::manager::CoordManager;
use crate::relation::defs::{Def, Defs};
use crate::relation::side::Side;
use crate::relation::{
    AttrCol, AttrValues, CoordCol, Family, Kind, Relation, Resolver, Rows, ints, strings,
};

/// The scheme of a live patch's path (`_patch_path`).
pub const SCHEME: &str = "memorypatch://";

/// One patch as its row states it.
pub struct Member<'a> {
    /// The memory scheme and the patch's instance.
    pub path: &'a str,
    /// The patch's key in the source it was read from; empty for none.
    pub key: &'a str,
    pub coords: &'a CoordManager,
    /// The data's dtype, as numpy names it.
    pub dtype: &'a str,
    /// The attrs, typed as the index types them, in the patch's order; a
    /// name the index does not hold (`names::status`) is left out.
    pub attrs: &'a [(Arc<str>, Typed)],
}

/// A coordinate column being filled.
struct Fill {
    def: Vec<Option<u32>>,
    dims: Vec<Option<Arc<str>>>,
    dtype: Vec<Option<Arc<str>>>,
}

/// The relation of these patches, a row each in the order given, their
/// numeric coordinates' runs kept up to `limit`.
pub fn relation(members: &[Member<'_>], limit: usize) -> Result<Relation> {
    let n = members.len();
    let mut defs = Defs::default();
    let mut coords: HashMap<(Arc<str>, Family), Fill> = HashMap::new();
    let mut attr_order: Vec<(Arc<str>, Kind)> = vec![];
    let mut attrs: HashMap<(Arc<str>, Kind), Vec<Option<&Value>>> = HashMap::new();
    let mut dims = Vec::with_capacity(n);
    let mut sizes = Vec::with_capacity(n);
    for (row, member) in members.iter().enumerate() {
        dims.push(Some(member.coords.dims.join(",")));
        sizes.push(Some(data_size(&member.coords.shape()?)?));
        for entry in &member.coords.entries {
            let def = definition(&entry.name, &entry.coord, limit)?;
            let (family, dtype) = (def.family, def.dtype.clone());
            let code = defs.code(def);
            let col = coords
                .entry((Arc::from(entry.name.as_str()), family))
                .or_insert_with(|| Fill {
                    def: vec![None; n],
                    dims: vec![None; n],
                    dtype: vec![None; n],
                });
            col.def[row] = Some(code);
            col.dims[row] = Some(Arc::from(entry.dims.join(",")));
            col.dtype[row] = dtype;
        }
        for (name, typed) in member.attrs {
            if status(name) != Status::Ok {
                continue;
            }
            let key = (name.clone(), typed.kind);
            let values = attrs.entry(key.clone()).or_insert_with(|| {
                attr_order.push(key);
                vec![None; n]
            });
            values[row] = Some(&typed.value);
        }
    }
    let mut keys: Vec<(Arc<str>, Family)> = coords.keys().cloned().collect();
    keys.sort();
    let coords = keys
        .into_iter()
        .map(|k| {
            let f = coords.remove(&k).expect("filled");
            CoordCol::of_defs(k.0, k.1, f.def, f.dims, f.dtype, &defs)
        })
        .collect();
    let attrs = attr_order
        .into_iter()
        .map(|k| {
            let values = column(k.1, &attrs[&k]);
            AttrCol {
                name: k.0,
                kind: k.1,
                units: None,
                values,
            }
        })
        .collect();
    let rows = Rows {
        patch_row: Int64Array::from_iter_values(1..=n as i64),
        resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::Live as u8; n]),
        ordinal: Int64Array::from_iter_values(0..n as i64),
        source_path: strings(members.iter().map(|m| Some(m.path))),
        source_format: strings(vec![Some("memory"); n]),
        source_version: strings(vec![Some(""); n]),
        source_patch_key: strings(members.iter().map(|m| Some(m.key))),
        mtime_ns: ints(vec![None; n]),
        size_bytes: ints(vec![None; n]),
        dims: strings(dims),
        dtype: strings(members.iter().map(|m| Some(m.dtype))),
        data_size: ints(sizes),
        modified: BooleanArray::from(vec![false; n]),
        forgot: BooleanArray::from(vec![false; n]),
        emptied: BooleanArray::from(vec![false; n]),
        attrs_complete: BooleanArray::from(vec![true; n]),
    };
    Ok(Relation {
        rows,
        coords,
        attrs,
        defs: Arc::new(defs),
        side: Arc::new(Side::default()),
    })
}

/// A coordinate's definition, as dascore's index records it; one of Python
/// objects has none without Python.
fn definition(name: &str, coord: &Coord, limit: usize) -> Result<Def> {
    match coord {
        Coord::Numeric(c) if c.num_dtype().kind() == 'O' => Err(Error::text(
            ErrorKind::Type,
            format!("Coordinate {name:?} holds Python objects, which no index row states."),
        )),
        Coord::Numeric(c) => Def::of_numeric(c, limit),
        Coord::Text(t) => Ok(Def::of_text(t, &t.store.descr())),
    }
}

/// A patch's samples as its row states them: refused past an i64, as
/// dascore's index refuses to store more.
fn data_size(shape: &[usize]) -> Result<i64> {
    let size = match shape.contains(&0) {
        true => Some(0),
        false => shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n)),
    };
    size.and_then(|n| i64::try_from(n).ok())
        .ok_or_else(|| Error::overflow("Python int too large to convert to SQLite INTEGER"))
}

/// One kind's values, a row each.
fn column(kind: Kind, values: &[Option<&Value>]) -> AttrValues {
    let each = values.iter();
    match kind {
        Kind::Num => AttrValues::Num(Float64Array::from_iter(each.map(|v| match v {
            Some(Value::Num(x)) => Some(*x),
            _ => None,
        }))),
        Kind::Str => AttrValues::Str(strings(each.map(|v| match v {
            Some(Value::Str(s)) => Some(&**s),
            _ => None,
        }))),
        Kind::Bool => AttrValues::Bool(BooleanArray::from_iter(each.map(|v| match v {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }))),
        Kind::Time | Kind::Dur => AttrValues::Ticks(Int64Array::from_iter(each.map(|v| match v {
            Some(Value::Ticks(t)) => Some(*t),
            _ => None,
        }))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::build::{Step, sampled};
    use crate::coords::string::StringCoord;
    use crate::manager::build::of_coords;
    use crate::relation::defs::Bound;
    use crate::values::Num;
    use arrow_array::Array;

    /// `count` channels and three samples 1 s apart from `start` seconds,
    /// a station riding the channels.
    fn coords(start: i64, stations: &[&str]) -> CoordManager {
        let count = stations.len();
        let channel = sampled(
            Num::PyInt(0.into()),
            Step::Num(Num::PyInt(1.into())),
            count,
            None,
        );
        let time = sampled(
            Num::ns(start * 1_000_000_000, false),
            Step::Num(Num::ns(1_000_000_000, true)),
            3,
            None,
        );
        let station = Coord::Text(Arc::new(StringCoord::of_labels(stations).unwrap()));
        let entries = vec![
            ("channel", None, channel.unwrap()),
            ("time", None, time.unwrap()),
            ("station", Some("channel"), station),
        ];
        of_coords(entries, &["channel", "time"], 256).unwrap()
    }

    fn text(s: &str) -> Typed {
        Typed {
            kind: Kind::Str,
            value: Value::Str(Arc::from(s)),
        }
    }

    fn number(x: f64) -> Typed {
        Typed {
            kind: Kind::Num,
            value: Value::Num(x),
        }
    }

    fn member<'a>(
        path: &'a str,
        coords: &'a CoordManager,
        attrs: &'a [(Arc<str>, Typed)],
    ) -> Member<'a> {
        Member {
            path,
            key: "",
            coords,
            dtype: "float32",
            attrs,
        }
    }

    #[test]
    fn a_row_a_patch_in_the_order_given() {
        let (a, b) = (coords(0, &["A", "B"]), coords(10, &["C"]));
        let rel = relation(
            &[
                member("memorypatch://a", &a, &[]),
                member("memorypatch://b", &b, &[]),
            ],
            256,
        )
        .unwrap();
        assert_eq!(rel.rows.patch_row.values(), &[1, 2]);
        assert_eq!(rel.rows.ordinal.values(), &[0, 1]);
        assert_eq!(rel.rows.resolver.values(), &[Resolver::Live as u8; 2]);
        let paths: Vec<_> = rel.rows.source_path.iter().flatten().collect();
        assert_eq!(paths, ["memorypatch://a", "memorypatch://b"]);
        assert_eq!(rel.rows.dims.value(0), "channel,time");
        assert_eq!(rel.rows.data_size.values(), &[6, 3]);
        assert_eq!(rel.rows.source_format.value(1), "memory");
        assert!(rel.rows.attrs_complete.value(0) && !rel.rows.modified.value(0));
    }

    #[test]
    fn coordinates_by_name_then_family_each_with_its_envelope() {
        let a = coords(0, &["A", "B"]);
        let rel = relation(&[member("memorypatch://a", &a, &[])], 256).unwrap();
        let names: Vec<_> = rel.coords.iter().map(|c| (&*c.name, c.family)).collect();
        assert_eq!(
            names,
            [
                ("channel", Family::Num),
                ("station", Family::Str),
                ("time", Family::Time)
            ]
        );
        let time = rel.coords_named("time").next().unwrap();
        assert_eq!(time.lo.get(0), Some(Bound::Ticks(0)));
        assert_eq!(time.hi.get(0), Some(Bound::Ticks(2_000_000_000)));
        assert_eq!(time.dtype.value(0), "datetime64[ns]");
        let station = rel.coords_named("station").next().unwrap();
        assert_eq!(station.dims.value(0), "channel");
        assert_eq!(station.hi.get(0), Some(Bound::Str(Arc::from("B"))));
    }

    #[test]
    fn equal_coordinates_share_a_definition() {
        let (a, b) = (coords(0, &["A"]), coords(0, &["A"]));
        let rel = relation(&[member("x", &a, &[]), member("y", &b, &[])], 256).unwrap();
        assert_eq!(rel.defs.items.len(), 3);
        let time = rel.coords_named("time").next().unwrap();
        assert_eq!(time.def.value(0), time.def.value(1));
    }

    #[test]
    fn attrs_by_name_and_kind_in_the_order_first_held() {
        let a = coords(0, &["A"]);
        let first = [
            (Arc::from("tag"), text("x")),
            (Arc::from("code"), number(1.0)),
        ];
        let second = [
            (Arc::from("code"), text("y")),
            (Arc::from("tag"), text("z")),
        ];
        let rel = relation(&[member("x", &a, &first), member("y", &a, &second)], 256).unwrap();
        let cols: Vec<_> = rel.attrs.iter().map(|c| (&*c.name, c.kind)).collect();
        assert_eq!(
            cols,
            [("tag", Kind::Str), ("code", Kind::Num), ("code", Kind::Str)]
        );
        let AttrValues::Num(code) = &rel.attrs[1].values else {
            panic!("numbers");
        };
        assert!(code.is_valid(0) && code.is_null(1));
        assert!(rel.attrs.iter().all(|c| c.units.is_none()));
    }

    #[test]
    fn names_the_index_does_not_hold_are_left_out() {
        let a = coords(0, &["A"]);
        let held = [
            (Arc::from("history"), text("x")),
            (Arc::from("_private"), text("x")),
            (Arc::from("time_min"), number(1.0)),
            (Arc::from("gain"), number(2.0)),
        ];
        let rel = relation(&[member("x", &a, &held)], 256).unwrap();
        let names: Vec<_> = rel.attrs.iter().map(|c| &*c.name).collect();
        assert_eq!(names, ["gain"]);
    }

    #[test]
    fn an_empty_patch_states_no_samples() {
        let a = coords(0, &[]);
        let rel = relation(&[member("x", &a, &[])], 256).unwrap();
        assert_eq!(rel.rows.data_size.value(0), 0);
    }
}
