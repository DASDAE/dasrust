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
    /// Read by a native-only scan that left it for a full one: set by the
    /// update where the attrs are raw or no patch was read, and kept where a
    /// native-only host set it (`Host::native_only`); a full host's is
    /// never provisional.
    pub provisional: bool,
    /// Read by a native kernel, not by dascore's reader: the rows of only
    /// these a reader of native kernels alone reads back.
    pub native: bool,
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
    /// The hot time columns: an absolute `time` coordinate's ends.
    pub fn time_envelope(&self) -> [Option<i64>; 2] {
        let ticks = |b: &Option<Bound>| match b {
            Some(Bound::Ticks(t)) => Some(*t),
            _ => None,
        };
        let found = self.coords.iter().find(|c| c.name == "time");
        match found.map(|c| &c.def).filter(|d| d.family == Family::Time) {
            Some(d) => [ticks(&d.min), ticks(&d.max)],
            None => [None; 2],
        }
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
            provisional: false,
            native: false,
        }
    }

    /// Whether a native-only scan leaves it to a full one: a patch's attrs
    /// raw, or no patch read.
    pub fn left_to_a_full_scan(&self) -> bool {
        self.patches.is_empty() || self.patches.iter().any(|p| !p.attrs_complete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coord(name: &str, family: Family, exact: bool, ends: [Bound; 3]) -> Coord {
        let [min, max, step] = ends.map(Some);
        Coord {
            name: name.into(),
            dims: name.into(),
            dtype: "float64".into(),
            def: Def {
                key: format!("sum:{name}").into(),
                family,
                dtype: None,
                len: Some(3),
                units: None,
                exact,
                min,
                max,
                step,
                terms: None,
                float: None,
                run_count: None,
                direction: None,
                runs: vec![],
            },
        }
    }

    fn patch(coords: Vec<Coord>) -> Patch {
        Patch {
            key: String::new(),
            dims: "distance,time".into(),
            dtype: "float64".into(),
            data_size: None,
            attrs: vec![],
            coords,
            attrs_complete: false,
            attr_dtypes: None,
            attr_defaults: None,
            data_offsets: None,
            data_chunk_rows: None,
        }
    }

    #[test]
    fn the_hot_columns_copy_an_absolute_time() {
        let ticks = [Bound::Ticks(10), Bound::Ticks(30), Bound::Ticks(5)];
        for exact in [true, false] {
            let held = patch(vec![coord("time", Family::Time, exact, ticks.clone())]);
            assert_eq!(held.time_envelope(), [Some(10), Some(30)]);
        }
        // a relative time, or none held
        let relative = patch(vec![coord("time", Family::Dur, true, ticks)]);
        assert_eq!(relative.time_envelope(), [None; 2]);
        assert_eq!(patch(vec![]).time_envelope(), [None; 2]);
    }

    #[test]
    fn an_unread_source_states_its_path_attrs_only_where_it_has_some() {
        assert_eq!(Source::unread("a/x", 1, 2, vec![]).path_attrs, None);
        let pairs = vec![("k".to_string(), "v".to_string())];
        let source = Source::unread("k=v/x", 1, 2, pairs.clone());
        assert_eq!(source.path_attrs, Some(pairs));
        assert_eq!((source.mtime_ns, source.size_bytes), (Some(1), Some(2)));
    }
}
