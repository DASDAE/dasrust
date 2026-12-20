//! Writes to the index, each inside a transaction its caller opened:
//! records in, sources out or renamed, the patch-row floor, and the
//! `meta_data` marks of a first update and its decode.
//!
//! Inserts mute the counting and span triggers on this connection, then
//! count the block and widen the time span with one statement each, as
//! dascore's writer does; other connections keep their triggers.

use std::collections::{HashMap, HashSet};

use rusqlite::types::Value as Sql;
use rusqlite::{Connection, OptionalExtension, params_from_iter};

use crate::catalog::names;
use crate::error::Result;
use crate::index::ingest::{Key, UnitPlan};
use crate::index::records::{Attr, Coord, Source, Value};
use crate::index::schema::{self, Store, count_variants_added, quote, widen_time_span};
use crate::relation::defs::Bound;
use crate::relation::{Family, Kind};
use crate::values::ids::json::Json;

/// Values per `IN (...)` list, under SQLite's bound-variable cap.
const IN_BATCH: usize = 5000;

/// The attrs a moved source can no longer vouch for: an id derived from a
/// path names where the source used to be.
const LINEAGE: [&str; 2] = ["origin_id", "data_id"];

fn int(x: Option<i64>) -> Sql {
    x.map_or(Sql::Null, Sql::Integer)
}

fn real(x: Option<f64>) -> Sql {
    x.map_or(Sql::Null, Sql::Real)
}

fn text(x: Option<&str>) -> Sql {
    x.map_or(Sql::Null, |s| Sql::Text(s.to_string()))
}

/// A bound as the float, int and text columns that store it, one of them
/// set (the inverse of `fetch::bounds_of`).
fn columns(bound: &Option<Bound>) -> (Option<f64>, Option<i64>, Option<&str>) {
    match bound {
        Some(Bound::Num(x)) => (Some(*x), None, None),
        Some(Bound::Ticks(t)) => (None, Some(*t), None),
        Some(Bound::Str(s)) => (None, None, Some(s)),
        None => (None, None, None),
    }
}

fn flag(x: Option<bool>) -> Sql {
    x.map_or(Sql::Null, |b| Sql::Integer(b as i64))
}

fn value(v: &Value) -> Sql {
    match v {
        Value::Num(x) => Sql::Real(*x),
        Value::Str(s) => Sql::Text(s.clone()),
        Value::Bool(b) => Sql::Integer(*b as i64),
        Value::Ticks(t) => Sql::Integer(*t),
    }
}

fn store_of(kind: Kind) -> Store {
    match kind {
        Kind::Num => Store::Real,
        Kind::Str => Store::Text,
        Kind::Bool => Store::Bool,
        Kind::Time | Kind::Dur => Store::Int,
    }
}

fn insert_sql(table: &str, columns: &[&str]) -> String {
    let names: Vec<String> = columns.iter().map(|c| quote(c)).collect();
    let marks = vec!["?"; columns.len()].join(", ");
    format!(
        "INSERT INTO {} ({}) VALUES ({marks})",
        quote(table),
        names.join(", ")
    )
}

/// The columns of a table, as the schema lists them.
fn columns_of(table: &str) -> Vec<&'static str> {
    schema::table(table)
        .expect("a schema table")
        .columns
        .iter()
        .map(|(c, _)| *c)
        .collect()
}

/// A path's hive pairs as the `sources` table stores them: JSON with
/// sorted keys, or nothing.
fn dump_path_attrs(pairs: &Option<Vec<(String, String)>>) -> Option<String> {
    let pairs = pairs.as_ref().filter(|p| !p.is_empty())?;
    let items = pairs
        .iter()
        .map(|(k, v)| (k.clone(), Json::str(v.clone())))
        .collect();
    Some(Json::Dict(items).spaced())
}

fn one_int(conn: &Connection, sql: &str) -> Result<Option<i64>> {
    Ok(conn.query_row(sql, [], |r| r.get::<_, Option<i64>>(0))?)
}

/// The first patch row never handed out. Views pin patch rows, so a row
/// once given never names another patch: the mark lives in a table each
/// writer makes on demand, raised past any row present.
pub fn floor(conn: &Connection) -> Result<i64> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS patch_row_floor (key INTEGER PRIMARY KEY \
         CHECK (key = 0), next_row INTEGER NOT NULL) STRICT;\
         INSERT OR IGNORE INTO patch_row_floor (key, next_row) \
         SELECT 0, coalesce(max(patch_row), 0) + 1 FROM patches;\
         UPDATE patch_row_floor SET next_row = max(next_row, \
         (SELECT coalesce(max(patch_row), 0) + 1 FROM patches));",
    )?;
    Ok(one_int(conn, "SELECT next_row FROM patch_row_floor")?.unwrap_or(1))
}

/// Raise the first patch row never handed out to at least `next`.
pub fn raise_floor(conn: &Connection, next: i64) -> Result<()> {
    floor(conn)?;
    conn.execute(
        "UPDATE patch_row_floor SET next_row = max(next_row, ?)",
        [next],
    )?;
    Ok(())
}

/// One `attr_meta` row.
struct Column {
    name: String,
    units: Option<String>,
    /// Brought by provisional rows alone.
    provisional: bool,
}

/// The `attr_meta` rows by key, and every column name taken.
fn attr_meta(conn: &Connection) -> Result<(HashMap<Key, Column>, HashSet<String>)> {
    let mut stmt = conn.prepare_cached(
        "SELECT attr_name, value_kind, column_name, units, provisional IS 1 FROM attr_meta",
    )?;
    let mut rows = stmt.query([])?;
    let mut map = HashMap::new();
    let mut taken = HashSet::new();
    while let Some(row) = rows.next()? {
        let column: String = row.get(2)?;
        taken.insert(column.clone());
        if let Some(kind) = Kind::parse(&row.get::<_, String>(1)?) {
            let units: Option<String> = row.get(3)?;
            map.insert(
                (row.get(0)?, kind),
                Column {
                    name: column,
                    units,
                    provisional: row.get(4)?,
                },
            );
        }
    }
    Ok((map, taken))
}

/// The stored units of every attr column, for a unit plan.
pub fn stored_units(conn: &Connection) -> Result<HashMap<Key, Option<String>>> {
    let (map, _) = attr_meta(conn)?;
    Ok(map.into_iter().map(|(k, c)| (k, c.units)).collect())
}

/// Whether `attr_meta` still holds the units a plan was made from.
fn plan_holds(conn: &Connection, plan: &UnitPlan) -> Result<bool> {
    let (meta, _) = attr_meta(conn)?;
    Ok(plan
        .canonical
        .keys()
        .all(|key| meta.get(key).map(|c| &c.units) == plan.stored.get(key)))
}

/// The column of each key, in first-seen order, adding the missing ones
/// with the plan's units; those of `settled` (a row not provisional holds
/// them) are marked so, and the rest provisional where new.
fn attr_columns(
    conn: &Connection,
    keys: &[Key],
    settled: &HashSet<&Key>,
    plan: &UnitPlan,
) -> Result<HashMap<Key, String>> {
    let (meta, mut taken) = attr_meta(conn)?;
    let made = insert_sql("attr_meta", &columns_of("attr_meta"));
    let mut out = HashMap::new();
    for key in keys {
        let canonical = plan.canonical.get(key).cloned().flatten();
        let provisional = !settled.contains(key);
        match meta.get(key) {
            Some(column) => {
                if column.units.is_none() && canonical.is_some() {
                    conn.execute(
                        "UPDATE attr_meta SET units = ? WHERE attr_name = ? AND value_kind = ?",
                        rusqlite::params![canonical, key.0, key.1.name()],
                    )?;
                }
                // settled, it takes its place after the attrs before it, as
                // a write of a full host alone would have made it now
                if !provisional && column.provisional {
                    let units = match column.units.is_none() {
                        true => canonical.clone(),
                        false => column.units.clone(),
                    };
                    let mut unmade = conn.prepare_cached(
                        "DELETE FROM attr_meta WHERE attr_name = ? AND value_kind = ?",
                    )?;
                    unmade.execute(rusqlite::params![key.0, key.1.name()])?;
                    conn.prepare_cached(&made)?.execute(rusqlite::params![
                        key.0,
                        key.1.name(),
                        column.name,
                        units,
                        provisional
                    ])?;
                }
                out.insert(key.clone(), column.name.clone());
            }
            None => {
                let base = names::column(&key.0, key.1);
                let mut column = base.clone();
                let mut suffix = 2;
                while taken.contains(&column) {
                    column = format!("{base}_{suffix}");
                    suffix += 1;
                }
                taken.insert(column.clone());
                conn.execute_batch(&schema::add_column("attrs", &column, store_of(key.1)))?;
                conn.prepare_cached(&made)?.execute(rusqlite::params![
                    key.0,
                    key.1.name(),
                    column,
                    canonical,
                    provisional
                ])?;
                out.insert(key.clone(), column);
            }
        }
    }
    Ok(out)
}

/// Delete sources by path; the schema cascades to their patches, attrs and
/// links, and the triggers count the removals. Definitions stay.
pub fn delete(conn: &Connection, paths: &[&str]) -> Result<()> {
    for chunk in paths.chunks(IN_BATCH) {
        let marks = vec!["?"; chunk.len()].join(", ");
        let sql = format!("DELETE FROM sources WHERE source_path IN ({marks}) AND base_uri = ''");
        conn.execute(&sql, params_from_iter(chunk.iter()))?;
    }
    Ok(())
}

/// The decode the index records its files were read under: the snap, as
/// JSON, and the `max_shift`.
pub fn decode(conn: &Connection) -> Result<(Option<String>, Option<f64>)> {
    let sql = "SELECT snap, max_shift FROM meta_data";
    Ok(conn.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?)
}

/// Whether some attr only provisional rows have brought.
pub fn holds_provisional_attrs(conn: &Connection) -> Result<bool> {
    let sql = "SELECT EXISTS (SELECT 1 FROM attr_meta WHERE provisional = 1)";
    Ok(conn.query_row(sql, [], |r| r.get(0))?)
}

/// Drop the attrs only provisional rows brought that no row holds now, as
/// a full update leaves them once it has read those rows' sources again:
/// their `attr_meta` rows and their columns.
pub fn prune_provisional_attrs(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("SELECT column_name FROM attr_meta WHERE provisional = 1")?;
    let columns: Vec<String> = stmt
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut dead = vec![];
    for column in columns {
        let col = quote(&column);
        let held: bool = conn.query_row(
            &format!("SELECT EXISTS (SELECT 1 FROM attrs WHERE {col} IS NOT NULL)"),
            [],
            |r| r.get(0),
        )?;
        if !held {
            conn.execute("DELETE FROM attr_meta WHERE column_name = ?", [&column])?;
            dead.push(column);
        }
    }
    match dead.as_slice() {
        [] => Ok(()),
        [one] => Ok(conn.execute_batch(&format!("ALTER TABLE attrs DROP COLUMN {}", quote(one)))?),
        _ => attrs_without(conn, &dead),
    }
}

/// Make the attrs table again without the columns `dead`: its rows copied
/// once, where a drop of each column rewrites them all.
fn attrs_without(conn: &Connection, dead: &[String]) -> Result<()> {
    let mut stmt =
        conn.prepare("SELECT name, type FROM pragma_table_info('attrs') ORDER BY cid")?;
    let kept: Vec<(String, String)> = (stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?)
        .collect::<rusqlite::Result<Vec<(String, String)>>>()?
        .into_iter()
        .filter(|(name, _)| !dead.contains(name))
        .collect();
    let table = schema::table("attrs").expect("the schema holds attrs");
    let mut parts: Vec<String> = (kept.iter())
        .map(|(name, store)| format!("{} {store}", quote(name)))
        .collect();
    parts.extend(table.constraints.iter().map(|c| c.to_string()));
    let names: Vec<String> = kept.iter().map(|(name, _)| quote(name)).collect();
    let names = names.join(", ");
    conn.execute_batch(&format!(
        "CREATE TABLE attrs_kept ({}) STRICT; \
         INSERT INTO attrs_kept ({names}) SELECT {names} FROM attrs; \
         DROP TABLE attrs; ALTER TABLE attrs_kept RENAME TO attrs;",
        parts.join(", ")
    ))?;
    Ok(())
}

/// The records a write keeps: all but the provisional ones of sources the
/// index holds settled under the same stats. Where such a source records
/// no reader, as in an index of version 3, the record's reader is recorded
/// for it, its rows kept: a kernel that reads the file now read it then. On
/// Windows it is left for a full scan to read again, as dasrust 0.0.1
/// hashed its ids from the path's verbatim form (`crate::path`).
fn unsettling<'a>(conn: &Connection, records: &'a [Source]) -> Result<Vec<&'a Source>> {
    let mut settled = conn.prepare_cached(
        "SELECT EXISTS (SELECT 1 FROM sources WHERE base_uri = '' AND source_path = ? \
         AND provisional IS NOT 1 AND mtime_ns = ? AND size_bytes = ?)",
    )?;
    let mut reader = conn.prepare_cached(
        "UPDATE sources SET native = ?, provisional = ? WHERE base_uri = '' \
         AND source_path = ? AND native IS NULL",
    )?;
    let mut out = Vec::with_capacity(records.len());
    for s in records {
        let kept = match (s.provisional, s.mtime_ns, s.size_bytes) {
            (true, Some(mtime), Some(size)) => {
                let params = rusqlite::params![s.path, mtime, size];
                !settled.query_row(params, |r| r.get::<_, bool>(0))?
            }
            _ => true,
        };
        if kept {
            out.push(s);
        } else {
            reader.execute(rusqlite::params![s.native, cfg!(windows), s.path])?;
        }
    }
    Ok(out)
}

/// What a write did.
#[derive(Debug, PartialEq, Eq)]
pub enum Wrote {
    Done,
    /// The attr columns' units moved since the plan was made.
    Stale,
}

/// Insert or replace sources and everything they hold (`write_sources`);
/// nothing is written where the plan no longer holds. A provisional record
/// of a source the index holds settled, of the same stats, is left out: a
/// full update indexed the same file since the native-only one planned it.
pub fn write(conn: &Connection, records: &[Source], plan: &UnitPlan) -> Result<Wrote> {
    if !plan_holds(conn, plan)? {
        return Ok(Wrote::Stale);
    }
    let records = unsettling(conn, records)?;
    let first_row = floor(conn)?;
    let paths: Vec<&str> = records.iter().map(|s| s.path.as_str()).collect();
    delete(conn, &paths)?;
    let mut keys: Vec<Key> = vec![];
    let mut seen: HashSet<(&str, Kind)> = HashSet::new();
    for a in records
        .iter()
        .flat_map(|s| &s.patches)
        .flat_map(|p| &p.attrs)
    {
        if seen.insert((&a.name, a.kind)) {
            keys.push((a.name.clone(), a.kind));
        }
    }
    // a key is settled by a value a settled row keeps in its column, NaN,
    // which SQLite stores as NULL, among them: dascore keeps a column of
    // NULLs
    let held: HashSet<(&str, Kind)> = (records.iter().filter(|s| !s.provisional))
        .flat_map(|s| &s.patches)
        .flat_map(|p| &p.attrs)
        .filter(|a| plan.keeps(a))
        .map(|a| (a.name.as_str(), a.kind))
        .collect();
    let settled: HashSet<&Key> = keys
        .iter()
        .filter(|k| held.contains(&(k.0.as_str(), k.1)))
        .collect();
    let columns = attr_columns(conn, &keys, &settled, plan)?;
    let mut source_row = one_int(conn, "SELECT max(source_row) FROM sources")?.map_or(1, |x| x + 1);
    let mut patch_row = first_row;
    let total: usize = records.iter().map(|s| s.patches.len()).sum();
    let end_row = first_row + total as i64;
    conn.execute("UPDATE patch_row_floor SET next_row = ?", [end_row])?;
    let trigger = rusqlite::config::DbConfig::SQLITE_DBCONFIG_ENABLE_TRIGGER;
    conn.set_db_config(trigger, false)?;
    let out = (|| -> Result<()> {
        let mut sources = conn.prepare(&insert_sql("sources", &columns_of("sources")))?;
        let mut patches = conn.prepare(&insert_sql("patches", &columns_of("patches")))?;
        // the attrs rows, grouped by the columns they fill, in first-seen order
        let mut groups: Vec<(Vec<&str>, Vec<Vec<Sql>>)> = vec![];
        let mut group_of: HashMap<Vec<&str>, usize> = HashMap::new();
        let mut links: Vec<(i64, &Coord)> = vec![];
        for s in &records {
            sources.execute(params_from_iter([
                Sql::Integer(source_row),
                Sql::Text(String::new()),
                Sql::Text(s.path.clone()),
                Sql::Text(s.format.clone()),
                Sql::Text(s.version.clone()),
                int(s.mtime_ns),
                int(s.size_bytes),
                text(dump_path_attrs(&s.path_attrs).as_deref()),
                Sql::Null,
                Sql::Integer(s.provisional as i64),
                Sql::Integer(s.native as i64),
            ]))?;
            for p in &s.patches {
                let [t0, t1] = p.time_envelope();
                patches.execute(params_from_iter([
                    Sql::Integer(patch_row),
                    Sql::Integer(source_row),
                    Sql::Text(p.key.clone()),
                    Sql::Text(p.dims.clone()),
                    Sql::Text(p.dtype.clone()),
                    int(p.data_size),
                    int(t0),
                    int(t1),
                    Sql::Integer(p.attrs_complete as i64),
                    text(p.attr_dtypes.as_deref()),
                    text(p.attr_defaults.as_deref()),
                    text(p.data_offsets.as_deref()),
                    int(p.data_chunk_rows),
                ]))?;
                let kept: Vec<&Attr> = p.attrs.iter().filter(|a| plan.keeps(a)).collect();
                let cols: Vec<&str> = kept
                    .iter()
                    .map(|a| columns[&(a.name.clone(), a.kind)].as_str())
                    .collect();
                let mut row = vec![Sql::Integer(patch_row)];
                row.extend(kept.iter().map(|a| value(&a.value)));
                match group_of.get(&cols) {
                    Some(&at) => groups[at].1.push(row),
                    None => {
                        group_of.insert(cols.clone(), groups.len());
                        groups.push((cols, vec![row]));
                    }
                }
                links.extend(p.coords.iter().map(|c| (patch_row, c)));
                patch_row += 1;
            }
            source_row += 1;
        }
        for (cols, rows) in &groups {
            let mut names = vec!["patch_row"];
            names.extend(cols.iter());
            let mut stmt = conn.prepare(&insert_sql("attrs", &names))?;
            for row in rows {
                stmt.execute(params_from_iter(row.iter()))?;
            }
        }
        let defs = coord_defs(conn, links.iter().map(|(_, c)| *c))?;
        let mut stmt = conn.prepare(&insert_sql("patch_coords", &columns_of("patch_coords")))?;
        for (row, c) in &links {
            stmt.execute(params_from_iter([
                Sql::Integer(*row),
                Sql::Text(c.name.clone()),
                Sql::Text(c.dims.clone()),
                Sql::Integer(defs[&*c.def.key]),
                Sql::Text(c.dtype.clone()),
            ]))?;
        }
        conn.execute(
            "UPDATE meta_data SET patch_count = patch_count + ?",
            [end_row - first_row],
        )?;
        conn.execute(&count_variants_added(), [first_row, end_row])?;
        conn.execute(&widen_time_span(), [first_row, end_row])?;
        Ok(())
    })();
    conn.set_db_config(trigger, true)?;
    out.map(|_| Wrote::Done)
}

/// The `coord_defs` row of each definition the links use, adding the new
/// ones (first occurrence's fields) with their runs.
fn coord_defs<'a>(
    conn: &Connection,
    links: impl Iterator<Item = &'a Coord>,
) -> Result<HashMap<String, i64>> {
    let mut needed: Vec<&Coord> = vec![];
    let mut seen: HashSet<&str> = HashSet::new();
    for c in links {
        if seen.insert(&*c.def.key) {
            needed.push(c);
        }
    }
    let mut out: HashMap<String, i64> = HashMap::new();
    for chunk in needed.chunks(IN_BATCH) {
        let marks = vec!["?"; chunk.len()].join(", ");
        let sql = format!("SELECT def_key, coord_row FROM coord_defs WHERE def_key IN ({marks})");
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(chunk.iter().map(|c| c.def.key.as_ref())))?;
        while let Some(row) = rows.next()? {
            out.insert(row.get(0)?, row.get(1)?);
        }
    }
    let mut next = one_int(conn, "SELECT max(coord_row) FROM coord_defs")?.map_or(1, |x| x + 1);
    let mut defs = conn.prepare(&insert_sql("coord_defs", &columns_of("coord_defs")))?;
    let mut runs = conn.prepare(&insert_sql("coord_runs", &columns_of("coord_runs")))?;
    for c in needed {
        if out.contains_key(&*c.def.key) {
            continue;
        }
        let d = &c.def;
        let (kind, relative) = match d.family {
            Family::Time => ("time", Some(false)),
            Family::Dur => ("time", Some(true)),
            Family::Num => ("num", None),
            Family::Str => ("str", None),
        };
        let terms = d.terms.map(|(n, d, o)| [n, d, o]);
        let [n, den, o] = terms.map_or([None; 3], |t| t.map(Some));
        let (lo, hi, step) = (columns(&d.min), columns(&d.max), columns(&d.step));
        defs.execute(params_from_iter([
            Sql::Integer(next),
            Sql::Text(d.key.to_string()),
            Sql::Text(kind.into()),
            text(Some(d.dtype.as_deref().unwrap_or(""))),
            int(d.len),
            text(d.units.as_deref()),
            Sql::Integer(d.exact as i64),
            real(lo.0),
            real(hi.0),
            real(step.0),
            int(lo.1),
            int(hi.1),
            int(step.1),
            text(lo.2),
            text(hi.2),
            flag(relative),
            int(n),
            int(den),
            int(o),
            real(d.float.map(|t| t.grid.origin)),
            real(d.float.map(|t| t.grid.step)),
            int(d.float.map(|t| t.grid.count)),
            int(d.float.map(|t| t.first)),
            int(d.float.map(|t| t.stride)),
            int(d.run_count),
            int(d.direction),
        ]))?;
        for (num, r) in d.runs.iter().enumerate() {
            let (lo, hi, step) = (columns(&r.min), columns(&r.max), columns(&r.step));
            runs.execute(params_from_iter([
                Sql::Integer(next),
                Sql::Integer(num as i64),
                Sql::Integer(r.count),
                real(lo.0),
                real(hi.0),
                real(step.0),
                int(lo.1),
                int(hi.1),
                int(step.1),
            ]))?;
        }
        out.insert(d.key.to_string(), next);
        next += 1;
    }
    Ok(out)
}

/// One rename applied in place of a rescan.
pub struct Move {
    pub old: String,
    pub new: String,
    /// The new path's hive pairs.
    pub attrs: Vec<(String, String)>,
}

/// Rename stored sources in place (`move_sources`): each new hive key's
/// str column is set and the attr's columns of other kinds cleared, as a
/// fresh ingest of the merged attrs would give, and the ids a path derived
/// are forgotten, since they name where the source used to be.
pub fn move_rows(conn: &Connection, moves: &[Move]) -> Result<()> {
    if moves.is_empty() {
        return Ok(());
    }
    let mut keys: Vec<Key> = vec![];
    for (name, _) in moves.iter().flat_map(|m| &m.attrs) {
        let key = (name.clone(), Kind::Str);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let plan = UnitPlan {
        stored: stored_units(conn)?
            .into_iter()
            .filter(|(k, _)| keys.contains(k))
            .collect(),
        canonical: keys.iter().map(|k| (k.clone(), None)).collect(),
        skip: HashSet::new(),
    };
    // a key is settled by a settled source whose patches the move gives it
    let mut held: HashSet<&str> = HashSet::new();
    for m in moves {
        let sql = "SELECT s.provisional IS NOT 1 AND EXISTS \
                   (SELECT 1 FROM patches p WHERE p.source_row = s.source_row) \
                   FROM sources s WHERE s.source_path = ? AND s.base_uri = ''";
        let settles: Option<bool> = conn.query_row(sql, [&m.old], |r| r.get(0)).optional()?;
        if settles == Some(true) {
            held.extend(m.attrs.iter().map(|(name, _)| name.as_str()));
        }
    }
    let settled: HashSet<&Key> = keys
        .iter()
        .filter(|k| held.contains(k.0.as_str()))
        .collect();
    let columns = attr_columns(conn, &keys, &settled, &plan)?;
    let mut kinds: HashMap<String, Vec<(String, String)>> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT attr_name, value_kind, column_name FROM attr_meta")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            kinds
                .entry(row.get(0)?)
                .or_default()
                .push((row.get(1)?, row.get(2)?));
        }
    }
    let mut found: Vec<(i64, &Move)> = vec![];
    {
        let mut stmt = conn.prepare_cached(
            "SELECT source_row FROM sources WHERE source_path = ? AND base_uri = ''",
        )?;
        for m in moves {
            if let Some(row) = stmt.query_row([&m.old], |r| r.get(0)).optional()? {
                found.push((row, m));
            }
        }
    }
    {
        let mut stmt = conn.prepare_cached(
            "UPDATE sources SET source_path = ?, path_attrs = ? WHERE source_row = ?",
        )?;
        for (row, m) in &found {
            let attrs = dump_path_attrs(&Some(m.attrs.clone()));
            stmt.execute(rusqlite::params![m.new, attrs, row])?;
        }
    }
    // a folder rename gives its sources one assignment, applied at once
    type Sig = Vec<(String, Option<String>)>;
    let mut groups: Vec<(Sig, Vec<i64>)> = vec![];
    let mut group_of: HashMap<Sig, usize> = HashMap::new();
    for (row, m) in found.iter().filter(|(_, m)| !m.attrs.is_empty()) {
        let mut sig: Sig = vec![];
        for (name, value) in &m.attrs {
            sig.push((
                columns[&(name.clone(), Kind::Str)].clone(),
                Some(value.clone()),
            ));
            for (kind, col) in kinds.get(name).into_iter().flatten() {
                if kind != "str" {
                    sig.push((col.clone(), None));
                }
            }
        }
        sig.sort();
        match group_of.get(&sig) {
            Some(&at) => groups[at].1.push(*row),
            None => {
                group_of.insert(sig.clone(), groups.len());
                groups.push((sig, vec![*row]));
            }
        }
    }
    for (sig, rows) in &groups {
        let sets: Vec<String> = sig
            .iter()
            .map(|(c, _)| format!("{} = ?", quote(c)))
            .collect();
        let values: Vec<Sql> = sig.iter().map(|(_, v)| text(v.as_deref())).collect();
        update_patches_of(conn, &sets.join(", "), &values, rows)?;
    }
    let lineage: Vec<String> = LINEAGE
        .iter()
        .flat_map(|name| kinds.get(*name).into_iter().flatten())
        .map(|(_, col)| format!("{} = NULL", quote(col)))
        .collect();
    if !lineage.is_empty() {
        let rows: Vec<i64> = found.iter().map(|(r, _)| *r).collect();
        update_patches_of(conn, &lineage.join(", "), &[], &rows)?;
    }
    Ok(())
}

/// `UPDATE attrs SET <sets>` for the patches of some sources.
fn update_patches_of(conn: &Connection, sets: &str, values: &[Sql], rows: &[i64]) -> Result<()> {
    for chunk in rows.chunks(IN_BATCH) {
        let marks = vec!["?"; chunk.len()].join(", ");
        let sql = format!(
            "UPDATE attrs SET {sets} WHERE patch_row IN \
             (SELECT patch_row FROM patches WHERE source_row IN ({marks}))"
        );
        let mut params: Vec<Sql> = values.to_vec();
        params.extend(chunk.iter().map(|x| Sql::Integer(*x)));
        conn.execute(&sql, params_from_iter(params))?;
    }
    Ok(())
}

/// Delete every source and definition, as before a first scan; the mark
/// becomes -1, so the next update knows the index held an archive, and the
/// time span 0.
pub fn clear(conn: &Connection) -> Result<()> {
    floor(conn)?;
    conn.execute_batch(
        "DELETE FROM sources; DELETE FROM coord_runs; DELETE FROM coord_defs; \
         UPDATE meta_data SET last_indexed_ns = -1, native_indexed_ns = 0, max_time_span = 0, \
         own_keys = NULL;",
    )?;
    Ok(())
}

/// Record the decode the sources are scanned under.
pub fn set_decode(conn: &Connection, snap: &str, max_shift: f64) -> Result<()> {
    conn.execute(
        "UPDATE meta_data SET snap = ?, max_shift = ?",
        rusqlite::params![snap, max_shift],
    )?;
    Ok(())
}

/// Record which reader made the rows of keys of their own
/// (`Metadata::own_keys`).
pub fn set_own_keys(conn: &Connection, kernel: Option<bool>) -> Result<()> {
    conn.execute("UPDATE meta_data SET own_keys = ?", [kernel])?;
    Ok(())
}

/// Whether a first update, a full or a native-only host's, was marked
/// complete.
pub fn is_done(conn: &Connection) -> Result<bool> {
    let sql = "SELECT max(COALESCE(last_indexed_ns, 0), COALESCE(native_indexed_ns, 0)) \
               FROM meta_data";
    let mark: Option<i64> = conn.query_row(sql, [], |r| r.get(0))?;
    Ok(mark.is_some_and(|m| m > 0))
}

/// Mark the first update complete: a native-only host's in its own mark,
/// which a full host does not read.
pub fn mark_done(conn: &Connection, now: i64, native: bool) -> Result<()> {
    let column = if native {
        "native_indexed_ns"
    } else {
        "last_indexed_ns"
    };
    conn.execute(&format!("UPDATE meta_data SET {column} = ?"), [now])?;
    Ok(())
}

/// Mark every attr provisional, so a full update over an index a
/// native-only host built settles each again, in the order it writes them.
pub fn unsettle_attrs(conn: &Connection) -> Result<()> {
    conn.execute_batch("UPDATE attr_meta SET provisional = 1")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::records::{Attr, Patch};
    use crate::relation::defs::{Def, RunRow};

    fn index() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        for sql in schema::create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        conn.execute(
            "INSERT INTO meta_data VALUES ('dasrust_spool_index', 1, 0, 0, 'null', 0.5, 0, 1, 0, NULL)",
            [],
        )
        .unwrap();
        conn
    }

    fn source(units: &str) -> Source {
        let attr = Attr {
            name: "resolution".into(),
            kind: Kind::Num,
            value: Value::Num(2.0),
            units: Some(units.into()),
        };
        let patch = Patch {
            key: String::new(),
            dims: "time".into(),
            dtype: "float64".into(),
            data_size: Some(3),
            attrs: vec![attr],
            coords: vec![],
            attrs_complete: false,
            attr_dtypes: None,
            attr_defaults: None,
            data_offsets: None,
            data_chunk_rows: None,
        };
        Source {
            path: "a.h5".into(),
            format: "DASDAE".into(),
            version: "1".into(),
            mtime_ns: Some(1),
            size_bytes: Some(2),
            path_attrs: None,
            patches: vec![patch],
            provisional: false,
            native: false,
        }
    }

    fn count(conn: &Connection, table: &str) -> i64 {
        conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
            .unwrap()
    }

    #[test]
    fn a_stale_plan_writes_nothing() {
        let conn = index();
        let plan = |canonical: Option<&str>, stored: Option<Option<&str>>| UnitPlan {
            stored: stored
                .map(|u| (("resolution".to_string(), Kind::Num), u.map(String::from)))
                .into_iter()
                .collect(),
            canonical: [(
                ("resolution".to_string(), Kind::Num),
                canonical.map(String::from),
            )]
            .into(),
            skip: HashSet::new(),
        };
        let first = plan(Some("m"), None);
        assert_eq!(write(&conn, &[source("m")], &first).unwrap(), Wrote::Done);
        assert_eq!(count(&conn, "patches"), 1);
        // made before another writer gave the column its units
        let stale = plan(Some("s"), None);
        assert_eq!(write(&conn, &[source("s")], &stale).unwrap(), Wrote::Stale);
        assert_eq!((count(&conn, "sources"), count(&conn, "patches")), (1, 1));
        let fresh = plan(Some("m"), Some(Some("m")));
        assert_eq!(write(&conn, &[source("m")], &fresh).unwrap(), Wrote::Done);
        assert_eq!(count(&conn, "patches"), 1);
    }

    #[test]
    fn a_settled_source_kept_of_no_recorded_reader_records_it() {
        let conn = index();
        write(&conn, &[source("m")], &holds("m")).unwrap();
        conn.execute_batch("UPDATE sources SET native = NULL, provisional = NULL")
            .unwrap();
        let held = UnitPlan {
            stored: stored_units(&conn).unwrap(),
            ..holds("m")
        };
        let mut raw = source("m");
        (raw.provisional, raw.native) = (true, true);
        raw.patches.clear();
        write(&conn, &[raw], &held).unwrap();
        assert_eq!(count(&conn, "patches"), 1);
        // and on Windows waits for a full scan to give it its ids
        let sql = "SELECT native, provisional FROM sources";
        let kept: (bool, bool) = conn
            .query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        assert_eq!(kept, (true, cfg!(windows)));
    }

    /// `conn` refusing each `event` on `table` where `when` holds.
    fn refuse(conn: &Connection, table: &str, event: &str, when: &str) {
        conn.execute_batch(&format!(
            "CREATE TEMP TRIGGER refuse_{table} BEFORE {event} ON {table} WHEN {when} \
             BEGIN SELECT RAISE(ABORT, 'refused'); END"
        ))
        .unwrap();
    }

    fn refused<T>(out: Result<T>) {
        let Err(e) = out else {
            panic!("a refused statement went through");
        };
        assert_eq!(e.kind, crate::error::Kind::InvalidIndex);
        assert_eq!(e.message(), "refused");
    }

    fn holds(units: &str) -> UnitPlan {
        UnitPlan {
            canonical: [(("resolution".into(), Kind::Num), Some(units.into()))].into(),
            ..UnitPlan::default()
        }
    }

    /// The source, its patch given a distance coordinate.
    fn with_coord(mut source: Source) -> Source {
        let def = Def {
            key: "sum:distance".into(),
            family: Family::Num,
            dtype: Some("float64".into()),
            len: Some(4),
            units: None,
            exact: false,
            min: Some(Bound::Num(0.0)),
            max: Some(Bound::Num(3.0)),
            step: Some(Bound::Num(1.0)),
            terms: None,
            float: None,
            run_count: None,
            direction: None,
            runs: vec![],
        };
        source.patches[0].coords.push(Coord {
            name: "distance".into(),
            dims: "distance".into(),
            dtype: "float64".into(),
            def,
        });
        source
    }

    #[test]
    fn a_failed_statement_is_an_error() {
        let bare = Connection::open_in_memory().unwrap();
        let Err(e) = floor(&bare) else {
            panic!("a floor without a patches table");
        };
        assert_eq!(e.message(), "no such table: patches");
        let conn = index();
        floor(&conn).unwrap();
        refuse(&conn, "patch_row_floor", "UPDATE", "NEW.next_row > 50");
        refused(raise_floor(&conn, 100));
        assert_eq!(floor(&conn).unwrap(), 1);
        let conn = index();
        refuse(&conn, "meta_data", "UPDATE", "1");
        refused(set_decode(&conn, "null", 0.5));
        let conn = index();
        refuse(&conn, "attr_meta", "INSERT", "1");
        refused(write(&conn, &[source("m")], &holds("m")));
        // a column held without units, given them
        let conn = index();
        let key = ("resolution".to_string(), Kind::Num);
        let bare = UnitPlan {
            canonical: [(key.clone(), None)].into(),
            ..UnitPlan::default()
        };
        write(&conn, &[source("m")], &bare).unwrap();
        refuse(&conn, "attr_meta", "UPDATE", "1");
        let given = UnitPlan {
            stored: [(key, None)].into(),
            ..holds("m")
        };
        refused(write(&conn, &[source("m")], &given));
        let conn = index();
        refuse(&conn, "coord_defs", "INSERT", "1");
        refused(write(&conn, &[with_coord(source("m"))], &holds("m")));
        let conn = index();
        write(&conn, &[source("m")], &holds("m")).unwrap();
        refuse(&conn, "sources", "DELETE", "1");
        refused(clear(&conn));
    }

    #[test]
    fn a_failed_count_turns_the_triggers_back_on() {
        let conn = index();
        refuse(&conn, "meta_data", "UPDATE", "1");
        refused(write(&conn, &[source("m")], &holds("m")));
        let trigger = rusqlite::config::DbConfig::SQLITE_DBCONFIG_ENABLE_TRIGGER;
        assert!(conn.db_config(trigger).unwrap());
    }

    /// A later version's column in any table, which an index it made may
    /// hold where it says this version writes it, is left NULL by every
    /// write that adds rows: a raw source's, its settling, a move that
    /// brings an attr, and another writer's, which the triggers count.
    #[test]
    fn a_column_of_a_later_version_is_left_null() {
        let tables = (schema::TABLES.iter().map(|t| t.name)).chain(["patch_row_floor"]);
        for table in tables {
            let conn = index();
            if table == "patch_row_floor" {
                floor(&conn).unwrap();
                conn.execute_batch("DELETE FROM patch_row_floor").unwrap();
            }
            conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN later TEXT"))
                .unwrap();
            let wrote = |what: &str, out: Result<()>| {
                out.unwrap_or_else(|e| panic!("{what}, with a later {table}: {}", e.message()))
            };
            let mut raw = with_coord(source("m"));
            raw.provisional = true;
            raw.patches[0].coords[0].def.runs = vec![RunRow {
                count: 4,
                min: Some(Bound::Num(0.0)),
                max: Some(Bound::Num(3.0)),
                step: Some(Bound::Num(1.0)),
            }];
            wrote("a raw source", write(&conn, &[raw], &holds("m")).map(drop));
            assert_eq!(provisional_attrs(&conn), ["resolution"]);
            let held = UnitPlan {
                stored: stored_units(&conn).unwrap(),
                ..holds("m")
            };
            let settled = with_coord(source("m"));
            wrote("its settling", write(&conn, &[settled], &held).map(drop));
            assert!(provisional_attrs(&conn).is_empty());
            let moved = Move {
                old: "a.h5".into(),
                new: "kind=raw/a.h5".into(),
                attrs: vec![("kind".into(), "raw".into())],
            };
            wrote("a move", move_rows(&conn, &[moved]));
            let linked = "INSERT INTO patches (patch_row, source_row, source_patch_key, dims) \
                          VALUES (90, 1, 'other', 'distance'); \
                          INSERT INTO patch_coords (patch_row, coord_name, coord_dims, coord_row, \
                          dtype) VALUES (90, 'distance', 'distance', 1, 'float32')";
            let linked = conn
                .execute_batch(linked)
                .map_err(crate::error::Error::from);
            wrote("another's patch", linked);
            assert_eq!(count(&conn, "attr_meta"), 2);
            assert_eq!(count(&conn, "coord_variants"), 2);
            let given = format!("{table} WHERE later IS NOT NULL");
            assert!(count(&conn, table) > 0, "no row of {table}");
            assert_eq!(count(&conn, &given), 0);
        }
    }

    fn provisional_attrs(conn: &Connection) -> Vec<String> {
        let sql = "SELECT attr_name FROM attr_meta WHERE provisional = 1 ORDER BY 1";
        let mut stmt = conn.prepare(sql).unwrap();
        let rows = stmt.query_map([], |r| r.get(0)).unwrap();
        rows.collect::<rusqlite::Result<_>>().unwrap()
    }

    #[test]
    fn dead_provisional_attrs_are_dropped_in_one_copy_of_the_table() {
        let conn = index();
        conn.execute_batch(
            "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a'); \
             INSERT INTO patches (patch_row, source_row, dims) VALUES (7, 1, 'time'); \
             ALTER TABLE attrs ADD COLUMN kept__str TEXT; \
             ALTER TABLE attrs ADD COLUMN dead__num REAL; \
             ALTER TABLE attrs ADD COLUMN also__str TEXT; \
             ALTER TABLE attrs ADD COLUMN held__num REAL; \
             INSERT INTO attr_meta VALUES ('kept', 'str', 'kept__str', NULL, 0), \
             ('dead', 'num', 'dead__num', NULL, 1), ('also', 'str', 'also__str', NULL, 1), \
             ('held', 'num', 'held__num', 'm', 1); \
             INSERT INTO attrs (patch_row, kept__str, held__num) VALUES (7, 'x', 1.5);",
        )
        .unwrap();
        let root = "SELECT rootpage FROM sqlite_master WHERE name = 'attrs'";
        let before: i64 = conn.query_row(root, [], |r| r.get(0)).unwrap();
        // a copy made once, where a drop of each column rewrites the rows
        let changes = conn.total_changes();
        prune_provisional_attrs(&conn).unwrap();
        assert_eq!(conn.total_changes() - changes, 2 + 1);
        let after: i64 = conn.query_row(root, [], |r| r.get(0)).unwrap();
        assert_ne!(before, after);
        let columns = rows(&conn, "SELECT name, type FROM pragma_table_info('attrs')");
        assert_eq!(
            columns,
            ["patch_row INTEGER", "kept__str TEXT", "held__num REAL"]
        );
        assert_eq!(rows(&conn, "SELECT * FROM attrs"), ["7 x 1.5"]);
        assert_eq!(provisional_attrs(&conn), ["held"]);
        // the table is as strict, and its rows go with their patch
        let wrong = conn.execute(
            "INSERT INTO attrs (patch_row, held__num) VALUES (7, 'text')",
            [],
        );
        assert!(wrong.is_err());
        conn.execute_batch("PRAGMA foreign_keys = ON; DELETE FROM patches")
            .unwrap();
        assert!(rows(&conn, "SELECT * FROM attrs").is_empty());
    }

    #[test]
    fn only_a_value_a_settled_row_keeps_settles_its_attr() {
        let conn = index();
        let mut raw = source("m");
        raw.provisional = true;
        write(&conn, &[raw], &holds("m")).unwrap();
        assert_eq!(provisional_attrs(&conn), ["resolution"]);
        // a settled row of units the column refuses stores no value
        let mut refused = source("s");
        refused.path = "b.h5".into();
        let plan = UnitPlan {
            stored: [(("resolution".into(), Kind::Num), Some("m".into()))].into(),
            canonical: [(("resolution".into(), Kind::Num), Some("m".into()))].into(),
            skip: [("resolution".into(), Kind::Num, "s".into())].into(),
        };
        write(&conn, &[refused], &plan).unwrap();
        assert_eq!(provisional_attrs(&conn), ["resolution"]);
        // one of NaN does, which SQLite stores as NULL, as dascore keeps a
        // column of NULLs
        let mut missing = source("m");
        missing.path = "c.h5".into();
        missing.patches[0].attrs[0].value = Value::Num(f64::NAN);
        let plan = UnitPlan {
            stored: [(("resolution".into(), Kind::Num), Some("m".into()))].into(),
            ..holds("m")
        };
        write(&conn, &[missing], &plan).unwrap();
        assert!(provisional_attrs(&conn).is_empty());
    }

    #[test]
    fn a_move_settles_a_key_only_for_a_settled_source_of_patches() {
        let conn = index();
        let mut raw = source("m");
        raw.path = "experiment=raw/a.h5".into();
        raw.provisional = true;
        raw.patches[0].attrs.push(Attr {
            name: "experiment".into(),
            kind: Kind::Str,
            value: Value::Str("raw".into()),
            units: None,
        });
        let mut notes = source("m");
        notes.path = "notes.txt".into();
        notes.patches.clear();
        write(&conn, &[raw, notes], &holds("m")).unwrap();
        assert_eq!(provisional_attrs(&conn), ["experiment", "resolution"]);
        let moved = |old: &str, new: &str| Move {
            old: old.into(),
            new: new.into(),
            attrs: vec![("experiment".into(), "notes".into())],
        };
        // a settled source of no patch gives the key no value
        move_rows(&conn, &[moved("notes.txt", "experiment=notes/notes.txt")]).unwrap();
        assert_eq!(provisional_attrs(&conn), ["experiment", "resolution"]);
        // nor does a source the index no longer holds
        move_rows(&conn, &[moved("gone.h5", "experiment=gone/gone.h5")]).unwrap();
        assert_eq!(provisional_attrs(&conn), ["experiment", "resolution"]);
    }

    #[test]
    fn a_move_without_lineage_renames_the_source() {
        let conn = index();
        write(&conn, &[source("m")], &holds("m")).unwrap();
        let moved = Move {
            old: "a.h5".into(),
            new: "b.h5".into(),
            attrs: vec![],
        };
        move_rows(&conn, std::slice::from_ref(&moved)).unwrap();
        let path: String = conn
            .query_row("SELECT source_path FROM sources", [], |r| r.get(0))
            .unwrap();
        assert_eq!(path, "b.h5");
        // the sources table without a column it sets, or gone, refuses it
        for (edit, message) in [
            (
                "ALTER TABLE sources RENAME COLUMN path_attrs TO other",
                "no such column: path_attrs",
            ),
            (
                "ALTER TABLE sources RENAME TO gone",
                "no such table: sources",
            ),
        ] {
            let conn = index();
            conn.execute_batch(edit).unwrap();
            let Err(e) = move_rows(&conn, std::slice::from_ref(&moved)) else {
                panic!("a move after {edit}");
            };
            assert_eq!(e.message(), message);
        }
    }

    /// A definition of `family`, its bounds `ends`.
    fn def(key: &str, family: Family, ends: [Option<Bound>; 3]) -> Def {
        let [min, max, step] = ends;
        Def {
            key: key.into(),
            family,
            dtype: Some("float64".into()),
            len: Some(4),
            units: None,
            exact: step.is_some(),
            min,
            max,
            step,
            terms: None,
            float: None,
            run_count: Some(1),
            direction: None,
            runs: vec![],
        }
    }

    fn link(name: &str, def: Def) -> Coord {
        Coord {
            name: name.into(),
            dims: name.into(),
            dtype: "float64".into(),
            def,
        }
    }

    /// A source at `path` of one patch per entry of `coords`, holding them
    /// and no attrs.
    fn holding(path: &str, coords: Vec<Vec<Coord>>) -> Source {
        let mut out = source("m");
        out.path = path.into();
        let patch = out.patches.pop().unwrap();
        for (num, coords) in coords.into_iter().enumerate() {
            out.patches.push(Patch {
                key: num.to_string(),
                attrs: vec![],
                coords,
                ..patch.clone()
            });
        }
        out
    }

    /// Write records holding no attrs.
    fn written(conn: &Connection, records: &[Source]) {
        let wrote = write(conn, records, &UnitPlan::default()).unwrap();
        assert_eq!(wrote, Wrote::Done);
    }

    /// Each row `sql` selects, its values as SQLite spells them.
    fn rows(conn: &Connection, sql: &str) -> Vec<String> {
        let mut stmt = conn.prepare(sql).unwrap();
        let n = stmt.column_count();
        let mut rows = stmt.query([]).unwrap();
        let mut out = vec![];
        while let Some(row) = rows.next().unwrap() {
            let cells: Vec<String> = (0..n)
                .map(|i| match row.get_ref(i).unwrap() {
                    rusqlite::types::ValueRef::Null => "NULL".into(),
                    rusqlite::types::ValueRef::Integer(x) => x.to_string(),
                    rusqlite::types::ValueRef::Real(x) => format!("{x:?}"),
                    rusqlite::types::ValueRef::Text(t) => String::from_utf8_lossy(t).into(),
                    rusqlite::types::ValueRef::Blob(_) => "BLOB".into(),
                })
                .collect();
            out.push(cells.join(" "));
        }
        out
    }

    #[test]
    fn a_definition_stores_each_bound_in_its_family_column() {
        use crate::relation::defs::RunRow;
        let num = |x: f64| Some(Bound::Num(x));
        let ticks = |t: i64| Some(Bound::Ticks(t));
        let mut runs = def("sum:r", Family::Num, [num(3.5), num(9.5), None]);
        runs.run_count = Some(2);
        runs.runs = vec![
            RunRow {
                count: 3,
                min: num(3.5),
                max: num(7.5),
                step: num(2.0),
            },
            RunRow {
                count: 1,
                min: num(9.5),
                max: num(9.5),
                step: None,
            },
        ];
        let text = |s: &str| Some(Bound::Str(s.into()));
        let coords = vec![
            link(
                "time",
                def(
                    "sum:t",
                    Family::Time,
                    [ticks(1000), ticks(1900), ticks(300)],
                ),
            ),
            link(
                "distance",
                def("sum:d", Family::Num, [num(2.5), num(4.0), num(0.5)]),
            ),
            link(
                "lag",
                def("sum:l", Family::Dur, [ticks(-30), ticks(70), None]),
            ),
            link(
                "station",
                def("sum:s", Family::Str, [text("ab"), text("cd"), None]),
            ),
            link("r", runs),
        ];
        let conn = index();
        written(&conn, &[holding("a.h5", vec![coords])]);
        let defs = rows(
            &conn,
            "SELECT def_key, value_kind, is_relative, min_float, max_float, step_float, \
             min_int, max_int, step_int, min_str, max_str FROM coord_defs ORDER BY coord_row",
        );
        assert_eq!(
            defs,
            [
                "sum:t time 0 NULL NULL NULL 1000 1900 300 NULL NULL",
                "sum:d num NULL 2.5 4.0 0.5 NULL NULL NULL NULL NULL",
                "sum:l time 1 NULL NULL NULL -30 70 NULL NULL NULL",
                "sum:s str NULL NULL NULL NULL NULL NULL NULL ab cd",
                "sum:r num NULL 3.5 9.5 NULL NULL NULL NULL NULL NULL",
            ]
        );
        let runs = rows(&conn, "SELECT * FROM coord_runs ORDER BY coord_row, run");
        assert_eq!(
            runs,
            [
                "5 0 3 3.5 7.5 2.0 NULL NULL NULL",
                "5 1 1 9.5 9.5 NULL NULL NULL NULL"
            ]
        );
        // the patches table copies the time envelope
        let hot = rows(&conn, "SELECT time_min, time_max FROM patches");
        assert_eq!(hot, ["1000 1900"]);
    }

    #[test]
    fn a_write_counts_its_patches_and_hands_out_the_rows_after_the_last() {
        let ticks = |t: i64| Some(Bound::Ticks(t));
        let time = |key: &str, end: i64| {
            let def = def(key, Family::Time, [ticks(0), ticks(end), ticks(1)]);
            vec![link("time", def)]
        };
        let conn = index();
        let records = [
            holding("a.h5", vec![time("sum:1", 10), time("sum:2", 40)]),
            holding("b.h5", vec![time("sum:1", 10)]),
        ];
        written(&conn, &records);
        let counted = |conn: &Connection| {
            rows(
                conn,
                "SELECT patch_count, max_time_span, \
                 (SELECT sum(patch_count) FROM coord_variants) FROM meta_data",
            )
        };
        assert_eq!(counted(&conn), ["3 40 3"]);
        let placed = "SELECT patch_row, source_row FROM patches ORDER BY patch_row";
        assert_eq!(rows(&conn, placed), ["1 1", "2 1", "3 2"]);
        assert_eq!(floor(&conn).unwrap(), 4);
        // a second write's rows and definitions follow the first's
        written(&conn, &[holding("c.h5", vec![time("sum:3", 90)])]);
        assert_eq!(counted(&conn), ["4 90 4"]);
        assert_eq!(rows(&conn, placed), ["1 1", "2 1", "3 2", "4 3"]);
        let defs = rows(
            &conn,
            "SELECT coord_row, def_key FROM coord_defs ORDER BY 1",
        );
        assert_eq!(defs, ["1 sum:1", "2 sum:2", "3 sum:3"]);
    }

    #[test]
    fn path_attrs_are_stored_as_json_with_sorted_keys() {
        let conn = index();
        let mut keyed = source("m");
        keyed.path_attrs = Some(vec![
            ("site".into(), "é".into()),
            ("cable".into(), "n".into()),
        ]);
        let mut empty = source("m");
        empty.path = "b.h5".into();
        empty.path_attrs = Some(vec![]);
        write(&conn, &[keyed, empty], &holds("m")).unwrap();
        let stored = rows(&conn, "SELECT path_attrs FROM sources ORDER BY source_path");
        assert_eq!(
            stored,
            ["{\"cable\": \"n\", \"site\": \"\\u00e9\"}", "NULL"]
        );
    }

    #[test]
    fn names_that_clean_to_one_column_take_the_next_free_suffix() {
        let conn = index();
        let mut many = source("m");
        let attr = many.patches[0].attrs[0].clone();
        many.patches[0].attrs = ["shot_number", "Shot Number", "shot number"]
            .map(|name| Attr {
                name: name.into(),
                units: None,
                ..attr.clone()
            })
            .to_vec();
        write(&conn, &[many], &UnitPlan::default()).unwrap();
        let columns = rows(
            &conn,
            "SELECT attr_name, column_name FROM attr_meta ORDER BY 2",
        );
        assert_eq!(
            columns,
            [
                "shot_number shot_number__num",
                "Shot Number shot_number__num_2",
                "shot number shot_number__num_3",
            ]
        );
    }

    #[test]
    fn a_first_update_is_done_once_marked_with_its_time() {
        let conn = index();
        assert!(!is_done(&conn).unwrap(), "a new index");
        mark_done(&conn, 7, false).unwrap();
        assert!(is_done(&conn).unwrap());
        clear(&conn).unwrap();
        assert!(!is_done(&conn).unwrap(), "a cleared index");
    }

    #[test]
    fn a_column_of_an_unknown_kind_keeps_its_name_taken() {
        let conn = index();
        conn.execute_batch(
            "PRAGMA ignore_check_constraints = ON; \
             INSERT INTO attr_meta VALUES ('odd', 'bogus', 'resolution__num', NULL, 0)",
        )
        .unwrap();
        assert!(stored_units(&conn).unwrap().is_empty());
        write(&conn, &[source("m")], &holds("m")).unwrap();
        let column: String = conn
            .query_row(
                "SELECT column_name FROM attr_meta WHERE attr_name = 'resolution'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(column, "resolution__num_2");
    }
}
