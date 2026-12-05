//! Rows of the index into a relation: patch and source columns, attr
//! columns, coordinate envelope columns, the defs table and the side table.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{BooleanArray, Float64Array, Int64Array, PrimitiveArray};
use rusqlite::types::ValueRef;

use crate::catalog::view::AttrMeta;
use crate::coords::float_grid::{FloatTerms, Linspace};
use crate::error::{self, Error, Result};
use crate::index::conn::Conn;
use crate::index::query::{FROM, SOURCE_PATH, Where};
use crate::index::schema::quote;
use crate::relation::defs::{Bound, Def, Defs, RunRow};
use crate::relation::side::{Side, SideRow};
use crate::relation::{
    AttrCol, AttrValues, CoordCol, Family, Kind, Relation, Resolver, Rows, Texts, ints, strings,
};

fn text(v: ValueRef<'_>) -> Result<Option<Arc<str>>> {
    match v {
        ValueRef::Null => Ok(None),
        ValueRef::Text(b) => std::str::from_utf8(b)
            .map(|s| Some(Arc::from(s)))
            .map_err(|e| Error::text(error::Kind::InvalidIndex, e.to_string())),
        other => Err(Error::text(
            error::Kind::InvalidIndex,
            format!("expected text, got {other:?}"),
        )),
    }
}

/// Text read as `text` reads it, shared with the other reads of its value.
fn shared(texts: &mut Texts, v: ValueRef<'_>) -> Result<Option<Arc<str>>> {
    Ok(match v {
        ValueRef::Text(b) => Some(
            texts.shared(
                std::str::from_utf8(b)
                    .map_err(|e| Error::text(error::Kind::InvalidIndex, e.to_string()))?,
            ),
        ),
        other => text(other)?,
    })
}

fn int(v: ValueRef<'_>) -> Result<Option<i64>> {
    match v {
        ValueRef::Null => Ok(None),
        ValueRef::Integer(x) => Ok(Some(x)),
        ValueRef::Real(x) => Ok(Some(x as i64)),
        other => Err(Error::text(
            error::Kind::InvalidIndex,
            format!("expected an integer, got {other:?}"),
        )),
    }
}

fn real(v: ValueRef<'_>) -> Result<Option<f64>> {
    match v {
        ValueRef::Null => Ok(None),
        ValueRef::Real(x) => Ok(Some(x)),
        ValueRef::Integer(x) => Ok(Some(x as f64)),
        other => Err(Error::text(
            error::Kind::InvalidIndex,
            format!("expected a real, got {other:?}"),
        )),
    }
}

/// One attr column being filled.
enum AttrFill {
    Num(Vec<Option<f64>>),
    Str(Vec<Option<Arc<str>>>),
    Bool(Vec<Option<bool>>),
    Ticks(Vec<Option<i64>>),
}

impl AttrFill {
    fn new(kind: Kind) -> AttrFill {
        match kind {
            Kind::Num => AttrFill::Num(vec![]),
            Kind::Str => AttrFill::Str(vec![]),
            Kind::Bool => AttrFill::Bool(vec![]),
            Kind::Time | Kind::Dur => AttrFill::Ticks(vec![]),
        }
    }

    fn push(&mut self, v: ValueRef<'_>) -> Result<()> {
        match self {
            AttrFill::Num(x) => x.push(real(v)?),
            AttrFill::Str(x) => x.push(text(v)?),
            AttrFill::Bool(x) => x.push(int(v)?.map(|i| i != 0)),
            AttrFill::Ticks(x) => x.push(int(v)?),
        }
        Ok(())
    }

    fn finish(self) -> AttrValues {
        match self {
            AttrFill::Num(x) => AttrValues::Num(Float64Array::from(x)),
            AttrFill::Str(x) => AttrValues::Str(strings(x)),
            AttrFill::Bool(x) => AttrValues::Bool(BooleanArray::from(x)),
            AttrFill::Ticks(x) => AttrValues::Ticks(Int64Array::from(x)),
        }
    }
}

/// The patch and source columns, filled row by row.
#[derive(Default)]
struct RowFill {
    patch_row: Vec<i64>,
    ordinal: Vec<Option<i64>>,
    source_path: Vec<Option<Arc<str>>>,
    source_format: Vec<Option<Arc<str>>>,
    source_version: Vec<Option<Arc<str>>>,
    source_patch_key: Vec<Option<Arc<str>>>,
    mtime_ns: Vec<Option<i64>>,
    size_bytes: Vec<Option<i64>>,
    dims: Vec<Option<Arc<str>>>,
    dtype: Vec<Option<Arc<str>>>,
    data_size: Vec<Option<i64>>,
    attrs_complete: Vec<bool>,
}

/// The rows of candidates a WHERE clause keeps, in no order.
pub fn fetch(conn: &Conn, cond: &Where, attrs: &[AttrMeta]) -> Result<Relation> {
    let attr_cols: String = attrs
        .iter()
        .map(|m| format!(", a.{}", quote(&m.column)))
        .collect();
    let sql = format!(
        "SELECT p.patch_row, s.ordinal, {SOURCE_PATH}, s.source_format, s.format_version, \
         s.mtime_ns, s.size_bytes, s.path_attrs, p.source_patch_key, p.dims, p.dtype, \
         p.data_size, p.attrs_complete, p.attr_dtypes, p.attr_defaults, p.data_offsets, \
         p.data_chunk_rows{attr_cols} {FROM}WHERE {}",
        cond.sql()
    );
    let mut stmt = conn.conn.prepare_cached(&sql)?;
    let mut rows = stmt.query(rusqlite::params_from_iter(cond.params.iter()))?;
    let mut fill = RowFill::default();
    let mut side = Side::default();
    let mut fills: Vec<AttrFill> = attrs
        .iter()
        .map(|m| AttrFill::new(Kind::parse(&m.kind).unwrap_or(Kind::Str)))
        .collect();
    // the texts rows repeat, each held once
    let mut texts = Texts::default();
    while let Some(row) = rows.next()? {
        let patch_row = int(row.get_ref(0)?)?.unwrap_or(0);
        fill.patch_row.push(patch_row);
        fill.ordinal.push(int(row.get_ref(1)?)?);
        fill.source_path.push(text(row.get_ref(2)?)?);
        fill.source_format
            .push(shared(&mut texts, row.get_ref(3)?)?);
        fill.source_version
            .push(shared(&mut texts, row.get_ref(4)?)?);
        fill.mtime_ns.push(int(row.get_ref(5)?)?);
        fill.size_bytes.push(int(row.get_ref(6)?)?);
        let path_attrs = shared(&mut texts, row.get_ref(7)?)?;
        fill.source_patch_key.push(text(row.get_ref(8)?)?);
        fill.dims.push(shared(&mut texts, row.get_ref(9)?)?);
        fill.dtype.push(shared(&mut texts, row.get_ref(10)?)?);
        fill.data_size.push(int(row.get_ref(11)?)?);
        fill.attrs_complete
            .push(int(row.get_ref(12)?)?.unwrap_or(1) != 0);
        side.insert(
            patch_row,
            SideRow {
                path_attrs,
                attr_dtypes: shared(&mut texts, row.get_ref(13)?)?,
                attr_defaults: shared(&mut texts, row.get_ref(14)?)?,
                data_offsets: text(row.get_ref(15)?)?,
                data_chunk_rows: int(row.get_ref(16)?)?,
            },
        );
        for (j, f) in fills.iter_mut().enumerate() {
            f.push(row.get_ref(17 + j)?)?;
        }
    }
    let n = fill.patch_row.len();
    let attrs = attrs
        .iter()
        .zip(fills)
        .map(|(m, f)| AttrCol {
            name: m.name.clone(),
            kind: Kind::parse(&m.kind).unwrap_or(Kind::Str),
            units: m.units.clone(),
            values: f.finish(),
        })
        .collect();
    let rows = Rows {
        patch_row: Int64Array::from(fill.patch_row),
        resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::File as u8; n]),
        ordinal: ints(fill.ordinal),
        source_path: strings(fill.source_path),
        source_format: strings(fill.source_format),
        source_version: strings(fill.source_version),
        source_patch_key: strings(fill.source_patch_key),
        mtime_ns: ints(fill.mtime_ns),
        size_bytes: ints(fill.size_bytes),
        dims: strings(fill.dims),
        dtype: strings(fill.dtype),
        data_size: ints(fill.data_size),
        modified: BooleanArray::from(vec![false; n]),
        forgot: BooleanArray::from(vec![false; n]),
        emptied: BooleanArray::from(vec![false; n]),
        attrs_complete: BooleanArray::from(fill.attrs_complete),
    };
    let mut rel = Relation {
        rows,
        coords: vec![],
        attrs,
        defs: Arc::new(Defs::default()),
        side: Arc::new(side),
    };
    let total: i64 = conn
        .conn
        .query_row("SELECT patch_count FROM meta_data", [], |r| r.get(0))?;
    coords(conn, &mut rel, (n as i64) * 4 >= total)?;
    Ok(rel)
}

/// A coordinate column being filled, one slot per row.
struct CoordFill {
    def: Vec<Option<u32>>,
    dims: Vec<Option<Arc<str>>>,
    dtype: Vec<Option<Arc<str>>>,
}

impl CoordFill {
    fn new(n: usize) -> CoordFill {
        CoordFill {
            def: vec![None; n],
            dims: vec![None; n],
            dtype: vec![None; n],
        }
    }
}

const DEF_COLUMNS: &str = "cd.coord_row, cd.def_key, cd.value_kind, cd.dtype, cd.length, \
    cd.units, cd.is_exact, cd.min_float, cd.max_float, cd.step_float, cd.min_int, cd.max_int, \
    cd.step_int, cd.min_str, cd.max_str, cd.is_relative, cd.step_numerator, \
    cd.step_denominator, cd.origin_offset, cd.run_count, cd.grid_origin, cd.grid_step, \
    cd.grid_count, cd.grid_first, cd.grid_stride, cd.direction";

pub fn bounds_of(
    family: Family,
    floats: [Option<f64>; 3],
    ints: [Option<i64>; 3],
    texts: [Option<Arc<str>>; 2],
) -> [Option<Bound>; 3] {
    match family {
        Family::Num => floats.map(|x| x.map(Bound::Num)),
        Family::Time | Family::Dur => ints.map(|x| x.map(Bound::Ticks)),
        Family::Str => {
            let [lo, hi] = texts;
            [lo.map(Bound::Str), hi.map(Bound::Str), None]
        }
    }
}

/// One `coord_defs` row from the columns `DEF_COLUMNS` names, at `at`, its
/// dtype and units shared through `held`.
fn def_from(row: &rusqlite::Row<'_>, at: usize, held: &mut Texts) -> Result<(i64, Def)> {
    let g = |i: usize| row.get_ref(at + i);
    let coord_row = int(g(0)?)?.unwrap_or(0);
    let kind = text(g(2)?)?.unwrap_or_else(|| "num".into());
    let relative = int(g(15)?)?.map(|x| x != 0);
    let family = Family::of(&kind, relative).ok_or_else(|| {
        Error::text(
            error::Kind::InvalidIndex,
            format!("unknown value kind {kind}"),
        )
    })?;
    let floats = [real(g(7)?)?, real(g(8)?)?, real(g(9)?)?];
    let ints = [int(g(10)?)?, int(g(11)?)?, int(g(12)?)?];
    let texts = [text(g(13)?)?, text(g(14)?)?];
    let [min, max, step] = bounds_of(family, floats, ints, texts);
    let terms = match (int(g(16)?)?, int(g(17)?)?, int(g(18)?)?) {
        (Some(n), Some(d), Some(o)) => Some((n, d, o)),
        _ => None,
    };
    let float = match (
        real(g(20)?)?,
        real(g(21)?)?,
        int(g(22)?)?,
        int(g(23)?)?,
        int(g(24)?)?,
    ) {
        (Some(origin), Some(step), Some(count), Some(first), Some(stride)) => Some(FloatTerms {
            grid: Linspace {
                origin,
                step,
                count,
            },
            first,
            stride,
        }),
        _ => None,
    };
    let def = Def {
        key: text(g(1)?)?.unwrap_or_else(|| "".into()),
        family,
        dtype: shared(held, g(3)?)?,
        len: int(g(4)?)?,
        units: shared(held, g(5)?)?,
        exact: int(g(6)?)?.unwrap_or(0) != 0,
        min,
        max,
        step,
        terms,
        float,
        run_count: int(g(19)?)?,
        direction: int(g(25)?)?,
        runs: vec![],
    };
    Ok((coord_row, def))
}

/// Fill the relation's coordinate columns and defs from the links of its
/// rows; `most` reads every link rather than those of the rows' ids.
fn coords(conn: &Conn, rel: &mut Relation, most: bool) -> Result<()> {
    let n = rel.len();
    if n == 0 {
        return Ok(());
    }
    let position = rel.positions();
    let base = format!(
        "SELECT pc.patch_row, pc.coord_name, pc.coord_dims, pc.dtype, {DEF_COLUMNS} \
         FROM patch_coords pc JOIN coord_defs cd ON cd.coord_row = pc.coord_row"
    );
    let (sql, params) = if most {
        (base, vec![])
    } else {
        let ids: Vec<String> = rel
            .rows
            .patch_row
            .values()
            .iter()
            .map(|x| x.to_string())
            .collect();
        (
            format!("{base} WHERE pc.patch_row IN (SELECT value FROM json_each(?))"),
            vec![format!("[{}]", ids.join(","))],
        )
    };
    let mut stmt = conn.conn.prepare_cached(&sql)?;
    let mut rows = stmt.query(rusqlite::params_from_iter(params.iter()))?;
    let mut defs = Defs::default();
    let mut by_row: HashMap<i64, u32> = HashMap::new();
    let mut columns: HashMap<(Arc<str>, Family), CoordFill> = HashMap::new();
    let mut texts = Texts::default();
    while let Some(row) = rows.next()? {
        let patch_row = int(row.get_ref(0)?)?.unwrap_or(0);
        let Some(&at) = position.get(&patch_row) else {
            continue;
        };
        let name = shared(&mut texts, row.get_ref(1)?)?.unwrap_or_else(|| "".into());
        let coord_row = int(row.get_ref(4)?)?.unwrap_or(0);
        let code = match by_row.get(&coord_row) {
            Some(&c) => c,
            None => {
                let (_, def) = def_from(row, 4, &mut texts)?;
                let c = defs.code(def);
                by_row.insert(coord_row, c);
                c
            }
        };
        let family = defs.get(code).family;
        let col = columns
            .entry((name, family))
            .or_insert_with(|| CoordFill::new(n));
        col.def[at] = Some(code);
        col.dims[at] = shared(&mut texts, row.get_ref(2)?)?;
        col.dtype[at] = shared(&mut texts, row.get_ref(3)?)?;
    }
    drop(rows);
    drop(stmt);
    runs(conn, &mut defs, &by_row)?;
    let mut keys: Vec<(Arc<str>, Family)> = columns.keys().cloned().collect();
    keys.sort();
    let defs = Arc::new(defs);
    rel.coords = keys
        .into_iter()
        .map(|key| {
            let fill = columns.remove(&key).expect("a filled column");
            CoordCol::of_defs(key.0, key.1, fill.def, fill.dims, fill.dtype, &defs)
        })
        .collect();
    rel.defs = defs;
    Ok(())
}

/// Read the runs of the definitions of several.
fn runs(conn: &Conn, defs: &mut Defs, by_row: &HashMap<i64, u32>) -> Result<()> {
    let wanted: Vec<i64> = by_row
        .iter()
        .filter(|(_, c)| defs.get(**c).run_count.unwrap_or(0) > 1)
        .map(|(r, _)| *r)
        .collect();
    if wanted.is_empty() {
        return Ok(());
    }
    let ids: Vec<String> = wanted.iter().map(|x| x.to_string()).collect();
    let mut stmt = conn.conn.prepare(
        "SELECT coord_row, run, count, min_float, max_float, step_float, min_int, max_int, \
         step_int FROM coord_runs WHERE coord_row IN (SELECT value FROM json_each(?)) \
         ORDER BY coord_row, run",
    )?;
    let mut rows = stmt.query([format!("[{}]", ids.join(","))])?;
    while let Some(row) = rows.next()? {
        let coord_row = int(row.get_ref(0)?)?.unwrap_or(0);
        let code = by_row[&coord_row];
        let family = defs.get(code).family;
        let floats = [
            real(row.get_ref(3)?)?,
            real(row.get_ref(4)?)?,
            real(row.get_ref(5)?)?,
        ];
        let ticks = [
            int(row.get_ref(6)?)?,
            int(row.get_ref(7)?)?,
            int(row.get_ref(8)?)?,
        ];
        let [min, max, step] = bounds_of(family, floats, ticks, [None, None]);
        let run = RunRow {
            count: int(row.get_ref(2)?)?.unwrap_or(0),
            min,
            max,
            step,
        };
        defs.items[code as usize].runs.push(run);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::conn::Fresh;

    #[test]
    fn values_of_another_storage_class_are_read_or_refused() {
        // a real in an integer column truncates, as Python's `int` does
        assert_eq!(int(ValueRef::Real(-2.7)).unwrap(), Some(-2));
        assert_eq!(real(ValueRef::Integer(3)).unwrap(), Some(3.0));
        let refused = [
            (
                text(ValueRef::Integer(1)).unwrap_err(),
                "expected text, got Integer(1)",
            ),
            (
                int(ValueRef::Text(b"1")).unwrap_err(),
                "expected an integer, got Text",
            ),
            (
                real(ValueRef::Blob(b"x")).unwrap_err(),
                "expected a real, got Blob",
            ),
        ];
        for (e, message) in refused {
            assert_eq!(e.kind, error::Kind::InvalidIndex);
            assert!(e.message().starts_with(message), "{}", e.message());
        }
    }

    /// An index holding one patch, its one coordinate's definition of
    /// `kind` stating `runs` runs.
    fn one_patch(kind: &str, runs: i64) -> (crate::tempdir::Dir, Conn) {
        let dir = crate::tempdir::Dir::new("fetch");
        let fresh = Fresh {
            version: "",
            snap: "null",
            max_shift: 0.5,
        };
        let conn = Conn::open(&dir.path().join("index.sqlite3"), false, &fresh).unwrap();
        conn.conn
            .execute_batch(&format!(
                "PRAGMA ignore_check_constraints = ON; \
                 INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a.h5'); \
                 INSERT INTO patches (patch_row, source_row, dims) VALUES (1, 1, 'time'); \
                 INSERT INTO coord_defs (coord_row, def_key, value_kind, is_exact, run_count) \
                 VALUES (1, 'k', '{kind}', 0, {runs}); \
                 INSERT INTO patch_coords (patch_row, coord_name, coord_dims, coord_row) \
                 VALUES (1, 'time', 'time', 1)"
            ))
            .unwrap();
        (dir, conn)
    }

    #[test]
    fn rows_read_as_the_index_holds_them() {
        let dir = crate::tempdir::Dir::new("fetch");
        let fresh = Fresh {
            version: "",
            snap: "null",
            max_shift: 0.5,
        };
        let conn = Conn::open(&dir.path().join("index.sqlite3"), false, &fresh).unwrap();
        conn.conn
            .execute_batch(
                "INSERT INTO sources (source_row, base_uri, source_path, source_format, \
                 format_version, path_attrs, ordinal) \
                 VALUES (1, '', 'k=v/a.h5', 'DASDAE', '1', '{\"k\": \"v\"}', 0); \
                 INSERT INTO patches (patch_row, source_row, source_patch_key, dims, dtype, \
                 attrs_complete, attr_dtypes) VALUES (1, 1, 'p', 'time', 'float32', 0, \
                 '{\"x\": \"int8\"}'), (2, 1, 'q', 'time', 'float32', 1, NULL); \
                 INSERT INTO coord_defs (coord_row, def_key, value_kind, dtype, units, \
                 is_exact, is_relative, min_int, max_int, step_int) VALUES \
                 (1, 'abs', 'time', 'datetime64[ns]', NULL, 1, 0, 0, 90, 10), \
                 (2, 'rel', 'time', 'timedelta64[ns]', 's', 0, 1, 0, 90, NULL); \
                 INSERT INTO patch_coords (patch_row, coord_name, coord_dims, coord_row, dtype) \
                 VALUES (1, 'time', 'time', 1, 'datetime64[ns]'), \
                 (2, 'time', 'time', 2, 'timedelta64[ns]')",
            )
            .unwrap();
        let rel = fetch(&conn, &Where::default(), &[]).unwrap();
        let at = rel.positions();
        let (p, q) = (at[&1], at[&2]);
        let rows = &rel.rows;
        assert_eq!(rows.source_path.value(p), "k=v/a.h5");
        for i in [p, q] {
            assert_eq!(rows.source_format.value(i), "DASDAE");
            assert_eq!(rows.source_version.value(i), "1");
            assert_eq!(
                (rows.dims.value(i), rows.dtype.value(i)),
                ("time", "float32")
            );
        }
        assert_eq!(
            (rows.attrs_complete.value(p), rows.attrs_complete.value(q)),
            (false, true)
        );
        let side = rel.side.get(1);
        assert_eq!(side.path_attrs.as_deref(), Some("{\"k\": \"v\"}"));
        assert_eq!(side.attr_dtypes.as_deref(), Some("{\"x\": \"int8\"}"));
        let def = |key: &str| rel.defs.items.iter().find(|d| &*d.key == key).unwrap();
        let (abs, rel_) = (def("abs"), def("rel"));
        assert_eq!((abs.family, abs.exact), (Family::Time, true));
        assert_eq!((rel_.family, rel_.exact), (Family::Dur, false));
        assert_eq!(abs.dtype.as_deref(), Some("datetime64[ns]"));
        assert_eq!(rel_.units.as_deref(), Some("s"));
        assert_eq!(abs.step, Some(Bound::Ticks(10)));
    }

    #[test]
    fn a_definition_of_an_unknown_kind_is_refused() {
        let (_dir, conn) = one_patch("bogus", 1);
        let Err(e) = fetch(&conn, &Where::default(), &[]) else {
            panic!("a definition of an unknown kind read");
        };
        assert_eq!(e.kind, error::Kind::InvalidIndex);
        assert_eq!(e.message(), "unknown value kind bogus");
    }

    #[test]
    fn runs_dropped_under_an_open_index_are_refused() {
        let (_dir, conn) = one_patch("num", 2);
        assert_eq!(fetch(&conn, &Where::default(), &[]).unwrap().len(), 1);
        conn.conn.execute_batch("DROP TABLE coord_runs").unwrap();
        let Err(e) = fetch(&conn, &Where::default(), &[]) else {
            panic!("runs read from a dropped table");
        };
        assert_eq!(e.kind, error::Kind::InvalidIndex);
        assert_eq!(e.message(), "no such table: coord_runs");
    }
}
