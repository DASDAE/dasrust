//! The relation: one row per patch, in presentation order, held as Arrow
//! arrays. Every spool kind produces the same columns, and every operation
//! reads and writes them. Beside the rows sit the defs table of coordinate
//! definitions and the side table of load-only columns, shared by the views
//! taken of one base.

pub mod attrs;
pub mod codec;
pub mod coords;
pub mod defs;
pub mod side;
mod unknown;

use std::sync::Arc;

use arrow_array::types::{Int64Type, UInt8Type};
use arrow_array::{Array, BooleanArray, Int64Array, PrimitiveArray, StringArray, UInt32Array};

pub use attrs::{AttrCol, AttrValues, Kind};
pub use coords::{Bounds, CoordCol, Family};
pub use defs::{Def, Defs};
pub use side::Side;

/// How a row loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Resolver {
    /// Read from a file through its reader.
    File = 0,
    /// A patch held in memory, by its instance.
    Live = 1,
    /// An output of a plan, assembled from its members.
    Plan = 2,
}

/// The patch and source columns every row has.
#[derive(Clone)]
pub struct Rows {
    /// The row's id in its base.
    pub patch_row: Int64Array,
    pub resolver: PrimitiveArray<UInt8Type>,
    /// The source's order key.
    pub ordinal: Int64Array,
    /// As presented: a directory's relative path, base joined, or the
    /// memory scheme and instance id.
    pub source_path: StringArray,
    pub source_format: StringArray,
    pub source_version: StringArray,
    pub source_patch_key: StringArray,
    pub mtime_ns: Int64Array,
    pub size_bytes: Int64Array,
    pub dims: StringArray,
    pub dtype: StringArray,
    pub data_size: Int64Array,
    /// A selection cut the row.
    pub modified: BooleanArray,
    /// The row states no size or data id: a trim made them untrue.
    pub forgot: BooleanArray,
    /// A sample selection left the row's patch empty; plans and reports
    /// leave it out.
    pub emptied: BooleanArray,
    pub attrs_complete: BooleanArray,
}

/// The rows, their coordinate and attr columns, and the tables beside them.
#[derive(Clone)]
pub struct Relation {
    pub rows: Rows,
    pub coords: Vec<CoordCol>,
    pub attrs: Vec<AttrCol>,
    pub defs: Arc<Defs>,
    pub side: Arc<Side>,
}

/// A text column's value at `i`, empty where it holds none.
pub fn text_at(column: &StringArray, i: usize) -> &str {
    match column.is_null(i) {
        true => "",
        false => column.value(i),
    }
}

/// An array's rows at these positions.
pub fn take<A: Array + Clone + 'static>(array: &A, indices: &UInt32Array) -> A {
    let out = arrow_select::take::take(array, indices, None).expect("positions in range");
    out.as_any()
        .downcast_ref::<A>()
        .expect("take keeps the array's type")
        .clone()
}

impl Rows {
    fn take(&self, i: &UInt32Array) -> Rows {
        Rows {
            patch_row: take(&self.patch_row, i),
            resolver: take(&self.resolver, i),
            ordinal: take(&self.ordinal, i),
            source_path: take(&self.source_path, i),
            source_format: take(&self.source_format, i),
            source_version: take(&self.source_version, i),
            source_patch_key: take(&self.source_patch_key, i),
            mtime_ns: take(&self.mtime_ns, i),
            size_bytes: take(&self.size_bytes, i),
            dims: take(&self.dims, i),
            dtype: take(&self.dtype, i),
            data_size: take(&self.data_size, i),
            modified: take(&self.modified, i),
            forgot: take(&self.forgot, i),
            emptied: take(&self.emptied, i),
            attrs_complete: take(&self.attrs_complete, i),
        }
    }
}

impl Relation {
    /// What identifies the labels row `i` holds in a column of coordinates:
    /// their values, or a cut's mark; a summary of their ends does not.
    pub fn identity(&self, column: usize, i: usize) -> Option<Arc<str>> {
        let key = (self.defs.get(self.coords[column].def.value(i))).identity();
        (key.starts_with("fp:") || key.starts_with("cut:")).then_some(key)
    }

    pub fn len(&self) -> usize {
        self.rows.patch_row.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows at these positions, in this order; the defs and side
    /// tables are shared.
    pub fn take(&self, positions: &[usize]) -> Relation {
        let i = UInt32Array::from_iter_values(positions.iter().map(|&p| p as u32));
        Relation {
            rows: self.rows.take(&i),
            coords: self.coords.iter().map(|c| c.take(&i)).collect(),
            attrs: self.attrs.iter().map(|a| a.take(&i)).collect(),
            defs: self.defs.clone(),
            side: self.side.clone(),
        }
    }

    /// The rows a mask keeps.
    pub fn filter(&self, keep: &[bool]) -> Relation {
        let positions: Vec<usize> = (0..self.len()).filter(|&i| keep[i]).collect();
        if positions.len() == self.len() {
            return self.clone();
        }
        self.take(&positions)
    }

    /// The coordinate columns of a name, in family order.
    pub fn coords_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a CoordCol> + 'a {
        self.coords.iter().filter(move |c| &*c.name == name)
    }

    /// Whether `name` is one of row `i`'s dimensions.
    pub fn has_dim(&self, i: usize, name: &str) -> bool {
        listed(&self.rows.dims, i, name)
    }

    /// The attr columns of a name, in kind order as the index states them.
    pub fn attrs_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a AttrCol> + 'a {
        self.attrs.iter().filter(move |a| &*a.name == name)
    }

    /// Whether the presented frame has a column for an attr: some row states
    /// it (not null, NaN or ""), as the index of the patches the rows load
    /// would hold it, or it is an id every patch carries
    /// (`_without_unstated_attrs`).
    pub fn frames_attr(&self, name: &str) -> bool {
        let n = self.len();
        matches!(name, "origin_id" | "data_id")
            || self
                .attrs_named(name)
                .any(|a| (0..n).any(|i| a.values.states(i)))
    }

    /// The families the presented frame shows a name's envelopes in, by
    /// these rows (a view's candidates): `time` and `distance` show their
    /// hot family alone where any row states its envelope in it and no
    /// other row states one in another family; otherwise each row shows in
    /// its own family. Materializing and replaying a view follow the frame.
    pub fn shown(&self, name: &str) -> Vec<Family> {
        if let Some(h) = self.hot(name) {
            return vec![h];
        }
        let mut families: Vec<Family> = vec![];
        for col in self.coords_named(name) {
            if (0..self.len()).any(|i| col.held(i)) && !families.contains(&col.family) {
                families.push(col.family);
            }
        }
        families
    }

    /// The hot family of `time` or `distance`, as the index's patch table
    /// holds it, where it alone presents the name: some row states its
    /// envelope in it, and no row states one in another family.
    pub fn hot(&self, name: &str) -> Option<Family> {
        let hot = match name {
            "time" => Family::Time,
            "distance" => Family::Num,
            _ => return None,
        };
        let stated: Vec<bool> = self
            .coords_named(name)
            .filter(|c| (0..self.len()).any(|i| c.held(i) && !c.lo.is_blank(i)))
            .map(|c| c.family == hot)
            .collect();
        (stated.contains(&true) && !stated.contains(&false)).then_some(hot)
    }

    /// The families rows hold a name in, in order of the first row of each.
    pub fn families(&self, name: &str, rows: &[usize]) -> Vec<Family> {
        let mut out: Vec<Family> = vec![];
        for &i in rows {
            if let Some(c) = self.coords_named(name).find(|c| c.held(i))
                && !out.contains(&c.family)
            {
                out.push(c.family);
            }
        }
        out
    }

    /// The rows in their sources' order: by ordinal, then id.
    pub fn in_source_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by_key(|&i| (self.rows.ordinal.value(i), self.rows.patch_row.value(i)));
        order
    }

    /// Each row's position by its id.
    pub fn positions(&self) -> rustc_hash::FxHashMap<i64, usize> {
        self.rows
            .patch_row
            .values()
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, i))
            .collect()
    }
}

/// Whether row `i`'s dims, comma joined, name `dim`.
fn listed(dims: &StringArray, i: usize, dim: &str) -> bool {
    dims.is_valid(i) && dims.value(i).split(',').any(|d| d == dim)
}

/// The rows whose coordinate `name` holds more runs than the index stores,
/// which only their sources tell.
pub fn unread_runs(rel: &Relation, name: &str) -> Vec<usize> {
    (0..rel.len())
        .filter(|&i| {
            rel.coords_named(name).find(|c| c.held(i)).is_some_and(|c| {
                let def = rel.defs.get(c.def.value(i));
                def.run_count.unwrap_or(1) > 1 && def.runs.is_empty()
            })
        })
        .collect()
}

/// An Int64 array of optional values.
pub fn ints(values: impl IntoIterator<Item = Option<i64>>) -> Int64Array {
    PrimitiveArray::<Int64Type>::from_iter(values)
}

/// A string array of optional values.
pub fn strings<S: AsRef<str>>(values: impl IntoIterator<Item = Option<S>>) -> StringArray {
    StringArray::from_iter(values)
}

/// Texts sharing one allocation per distinct text.
#[derive(Default)]
pub struct Texts(std::collections::HashSet<Arc<str>>);

impl Texts {
    /// The text as the one allocation of its value.
    pub fn shared(&mut self, s: &str) -> Arc<str> {
        if let Some(found) = self.0.get(s) {
            return found.clone();
        }
        let made: Arc<str> = Arc::from(s);
        self.0.insert(made.clone());
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::codec::tests::{Held, numeric};
    use crate::relation::defs::Bound;

    /// Rows holding `name` in a family each, its envelope stated or blank,
    /// or not holding it.
    fn held(name: &str, rows: &[Option<(Family, bool)>]) -> Relation {
        let empty: &[Held<'_>] = &[];
        let ids: Vec<(i64, i64, &[Held<'_>])> =
            (0..rows.len() as i64).map(|k| (k, 0, empty)).collect();
        let mut rel = numeric(&ids);
        let mut defs = Defs::default();
        let bound = |f: Family| match f {
            Family::Num => Bound::Num(1.0),
            Family::Time | Family::Dur => Bound::Ticks(1),
            Family::Str => Bound::Str(Arc::from("a")),
        };
        let mut families: Vec<Family> = rows.iter().flatten().map(|r| r.0).collect();
        families.dedup();
        for family in families {
            let codes = rows
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let (f, stated) = (*r)?;
                    (f == family).then(|| {
                        defs.code(Def {
                            key: Arc::from(format!("sum:{k}").as_str()),
                            family,
                            dtype: None,
                            len: Some(1),
                            units: None,
                            exact: false,
                            min: stated.then(|| bound(family)),
                            max: stated.then(|| bound(family)),
                            step: None,
                            terms: None,
                            float: None,
                            run_count: Some(1),
                            direction: None,
                            runs: vec![],
                        })
                    })
                })
                .collect::<Vec<_>>();
            let on = codes.iter().map(|c| c.map(|_| Arc::from(name))).collect();
            let dtypes = codes.iter().map(|_| None).collect();
            rel.coords.push(CoordCol::of_defs(
                Arc::from(name),
                family,
                codes,
                on,
                dtypes,
                &defs,
            ));
        }
        rel.defs = Arc::new(defs);
        rel
    }

    #[test]
    fn time_and_distance_show_their_hot_family_alone() {
        use Family::*;
        let one = held("time", &[Some((Time, true)), Some((Time, false))]);
        assert_eq!(
            (one.hot("time"), one.shown("time")),
            (Some(Time), vec![Time])
        );
        // a blank envelope in another family leaves the hot one alone
        let blank = held("time", &[Some((Time, true)), Some((Num, false))]);
        assert_eq!(blank.hot("time"), Some(Time));
        let mixed = held("time", &[Some((Time, true)), Some((Num, true))]);
        assert_eq!(
            (mixed.hot("time"), mixed.shown("time")),
            (None, vec![Time, Num])
        );
        let cold = held("time", &[Some((Num, true))]);
        assert_eq!(cold.hot("time"), None);
        let distance = held("distance", &[Some((Num, true)), None]);
        assert_eq!(distance.hot("distance"), Some(Num));
        let other = held("x", &[Some((Num, true))]);
        assert_eq!((other.hot("x"), other.shown("x")), (None, vec![Num]));
        assert_eq!(held("x", &[None]).shown("x"), Vec::<Family>::new());
        // a family no row holds the name in shows nothing
        let mut idle = held("x", &[Some((Num, true)), None]);
        let mut column = idle.coords[0].clone();
        column.family = Time;
        column.def = UInt32Array::from(vec![None, None]);
        idle.coords.push(column);
        assert_eq!(idle.shown("x"), vec![Num]);
        assert_eq!(mixed.families("time", &[1, 0, 1]), vec![Num, Time]);
    }

    #[test]
    fn a_mask_keeps_its_rows_and_names_find_their_columns() {
        let x: &[Held<'_>] = &[("x", 0.0, 1.0, 1.0, 2)];
        let rel = numeric(&[(5, 0, x), (6, 0, &[]), (7, 0, x)]);
        assert_eq!(
            rel.filter(&[true, false, true]).rows.patch_row.values(),
            &[5, 7]
        );
        assert_eq!(rel.filter(&[true; 3]).len(), 3);
        assert_eq!(rel.coords_named("x").count(), 1);
        assert_eq!(rel.coords_named("y").count(), 0);
        assert_eq!(rel.positions()[&7], 2);
        let mut tagged = rel.clone();
        tagged.attrs.push(AttrCol {
            name: Arc::from("tag"),
            kind: Kind::Str,
            units: None,
            values: AttrValues::Str(StringArray::from(vec![Some(""), None, Some("a")])),
        });
        assert_eq!(tagged.attrs_named("tag").count(), 1);
        assert_eq!(tagged.attrs_named("other").count(), 0);
        assert!(tagged.frames_attr("tag") && tagged.frames_attr("data_id"));
        assert!(!tagged.filter(&[true, true, false]).frames_attr("tag"));
    }

    #[test]
    fn source_order_is_by_ordinal_then_id() {
        let x: &[Held<'_>] = &[("x", 0.0, 1.0, 1.0, 2)];
        let rel = numeric(&[(5, 2, x), (3, 0, x), (4, 2, x), (9, 1, x)]);
        assert_eq!(rel.in_source_order(), [1, 3, 2, 0]);
    }
}
