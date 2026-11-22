//! The transfer format of index writes: a source and the patches it holds,
//! each patch's typed attrs and coordinate links, each link's definition.
//! The fields are the index tables' own, so a write is a copy.

use crate::relation::defs::{Bound, Def};
use crate::relation::{Family, Kind};

/// One scan unit and its patches.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// Relative to the spool directory, POSIX; a single file's absolute.
    pub path: String,
    pub format: String,
    pub version: String,
    pub mtime_ns: Option<i64>,
    pub size_bytes: Option<i64>,
    /// The hive pairs the path states, in the order it states them.
    pub path_attrs: Option<Vec<(String, String)>>,
    pub patches: Vec<Patch>,
}

/// One patch row.
#[derive(Clone, Debug, PartialEq)]
pub struct Patch {
    pub key: String,
    pub dims: String,
    pub dtype: String,
    pub data_size: Option<i64>,
    pub attrs: Vec<Attr>,
    pub coords: Vec<Coord>,
    pub attrs_complete: bool,
    pub attr_dtypes: Option<String>,
    pub attr_defaults: Option<String>,
    pub data_offsets: Option<String>,
    pub data_chunk_rows: Option<i64>,
}

/// An attr value as the index stores it.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    Str(String),
    Bool(bool),
    /// Nanoseconds: an instant for `time`, a span for `dur`.
    Ticks(i64),
}

/// One typed attr, its units canonical (base SI) where it has any.
#[derive(Clone, Debug, PartialEq)]
pub struct Attr {
    pub name: String,
    pub kind: Kind,
    pub value: Value,
    pub units: Option<String>,
}

/// A patch's link to a coordinate definition, which the index stores as
/// its `coord_defs` and `coord_runs` rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Coord {
    pub name: String,
    pub dims: String,
    /// The dtype the patch states; definitions are shared by value.
    pub dtype: String,
    pub def: Def,
}

impl Patch {
    /// The hot time columns: an absolute `time` coordinate's ends, and its
    /// step where it is one grid.
    pub fn time_envelope(&self) -> [Option<i64>; 3] {
        let ticks = |b: &Option<Bound>| match b {
            Some(Bound::Ticks(t)) => Some(*t),
            _ => None,
        };
        match self.coord("time", Family::Time) {
            Some(d) => [
                ticks(&d.min),
                ticks(&d.max),
                ticks(&d.step).filter(|_| d.exact),
            ],
            None => [None; 3],
        }
    }

    /// The hot distance columns, as `time_envelope` for a numeric
    /// `distance`.
    pub fn distance_envelope(&self) -> [Option<f64>; 3] {
        let num = |b: &Option<Bound>| match b {
            Some(Bound::Num(x)) => Some(*x),
            _ => None,
        };
        match self.coord("distance", Family::Num) {
            Some(d) => [num(&d.min), num(&d.max), num(&d.step).filter(|_| d.exact)],
            None => [None; 3],
        }
    }

    fn coord(&self, name: &str, family: Family) -> Option<&Def> {
        let found = self.coords.iter().find(|c| c.name == name);
        found.map(|c| &c.def).filter(|d| d.family == family)
    }
}

impl Source {
    /// A source scanned without giving a patch, kept so it is not new on
    /// every update.
    pub fn unread(
        path: &str,
        mtime_ns: i64,
        size_bytes: i64,
        attrs: Vec<(String, String)>,
    ) -> Source {
        Source {
            path: path.to_string(),
            format: String::new(),
            version: String::new(),
            mtime_ns: Some(mtime_ns),
            size_bytes: Some(size_bytes),
            path_attrs: (!attrs.is_empty()).then_some(attrs),
            patches: vec![],
        }
    }

    /// The earliest patch time, the source's order key with its path.
    pub fn earliest(&self) -> Option<i64> {
        self.patches
            .iter()
            .filter_map(|p| p.time_envelope()[0])
            .min()
    }
}
