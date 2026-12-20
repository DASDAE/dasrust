//! The index's schema, as the file holds it: the tables and their columns,
//! constraints, indexes and the counting and span triggers, at dasrust's compiled
//! `INDEX_VERSION`. This schema is owned by dasrust and no longer follows
//! dascore's schema statements or version changes.

/// The schema version this engine reads and writes.
// Version 2 records the direction of coordinates without a grid step;
// version 3 drops the rows of Febus A1 power spectral density, which earlier
// versions indexed as time series, and the columns nothing read (dascore's
// version, a source's scan time, the time step and the distance envelope);
// version 4 marks the sources a native-only scan left provisional, and the
// attrs only their rows brought, records which sources a native kernel read,
// when a native-only first update finished, and the oldest version that
// reads the index;
// versions 5 and 6 drop the rows of MiniSEED files, which earlier versions
// indexed as a patch for each stretch of records on one grid, and then
// with channels of several steps and sample types in one, under keys the
// kernel no longer gives;
// version 7 drops the rows of MiniSEED and SAC files, whose traces were
// numbered along `channel`, which now holds their codes.
pub const INDEX_VERSION: i64 = 7;
/// The oldest index version whose engine reads and writes an index this
/// one makes, as `meta_data.min_reader_version` records it: an engine
/// reads an index of a newer version that records one no newer than its
/// own, whose changes since are columns and indexes it leaves be.
pub const MIN_READER_VERSION: i64 = 7;
/// The oldest index version this one adds to in place: an index of it or
/// later gains the columns and indexes made since, its rows kept; an
/// older one is built again.
pub const MIGRATES_FROM: i64 = 7;
/// The identity string the `meta_data` table holds.
pub const WHAT_IS_THIS: &str = "dasrust_spool_index";
/// The index file's name inside a data directory.
pub const INDEX_NAME: &str = ".dasrust_index.sqlite3";

/// A column's storage type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Int,
    Real,
    Text,
    Bool,
}

impl Store {
    fn sql(self) -> &'static str {
        match self {
            Int | Bool => "INTEGER",
            Real => "REAL",
            Text => "TEXT",
        }
    }
}

use Store::{Bool, Int, Real, Text};

/// One stored table: its columns in order and its constraints.
pub struct Table {
    pub name: &'static str,
    pub columns: &'static [(&'static str, Store)],
    pub constraints: &'static [&'static str],
    pub without_rowid: bool,
}

pub const TABLES: &[Table] = &[
    Table {
        name: "meta_data",
        columns: &[
            ("what_is_this", Text),
            ("index_version", Int),
            ("last_indexed_ns", Int),
            ("patch_count", Int),
            ("snap", Text),
            ("max_shift", Real),
            ("max_time_span", Int),
            ("min_reader_version", Int),
            // when a native-only host's first update finished: the mark
            // that host reads, where a full host reads `last_indexed_ns`
            ("native_indexed_ns", Int),
            // whether the kernel made the miniSEED rows or dascore's
            // reader, whose keys differ; NULL where it holds none
            ("own_keys", Bool),
        ],
        constraints: &[
            "PRIMARY KEY (what_is_this)",
            "CHECK (what_is_this = 'dasrust_spool_index')",
        ],
        without_rowid: false,
    },
    Table {
        name: "sources",
        columns: &[
            ("source_row", Int),
            ("base_uri", Text),
            ("source_path", Text),
            ("source_format", Text),
            ("format_version", Text),
            ("mtime_ns", Int),
            ("size_bytes", Int),
            ("path_attrs", Text),
            ("ordinal", Int),
            // 1 where a native-only scan read the source and left its attrs
            // raw, or read no patch of it: a full scan reads it again
            ("provisional", Bool),
            // 1 where a native kernel read it, 0 where dascore's reader did
            // or none did; NULL in an index made before it was recorded
            ("native", Bool),
        ],
        constraints: &[
            "PRIMARY KEY (source_row)",
            "UNIQUE (base_uri, source_path)",
            "CHECK (base_uri IS NOT NULL)",
            "CHECK (source_path IS NOT NULL)",
            "CHECK (provisional IS NULL OR provisional IN (0, 1))",
            "CHECK (native IS NULL OR native IN (0, 1))",
        ],
        without_rowid: false,
    },
    Table {
        name: "patches",
        columns: &[
            ("patch_row", Int),
            ("source_row", Int),
            ("source_patch_key", Text),
            ("dims", Text),
            ("dtype", Text),
            ("data_size", Int),
            ("time_min", Int),
            ("time_max", Int),
            ("attrs_complete", Int),
            ("attr_dtypes", Text),
            ("attr_defaults", Text),
            ("data_offsets", Text),
            ("data_chunk_rows", Int),
        ],
        constraints: &[
            "PRIMARY KEY (patch_row)",
            "CHECK (dims IS NOT NULL)",
            "UNIQUE (source_row, source_patch_key)",
            "FOREIGN KEY (source_row) REFERENCES sources(source_row) ON DELETE CASCADE",
        ],
        without_rowid: false,
    },
    Table {
        name: "attrs",
        columns: &[("patch_row", Int)],
        constraints: &[
            "PRIMARY KEY (patch_row)",
            "FOREIGN KEY (patch_row) REFERENCES patches(patch_row) ON DELETE CASCADE",
        ],
        without_rowid: false,
    },
    Table {
        name: "attr_meta",
        columns: &[
            ("attr_name", Text),
            ("value_kind", Text),
            ("column_name", Text),
            ("units", Text),
            // 1 where only provisional sources' rows have brought the attr
            ("provisional", Bool),
        ],
        constraints: &[
            "PRIMARY KEY (attr_name, value_kind)",
            "UNIQUE (column_name)",
            "CHECK (value_kind IN ('num', 'str', 'bool', 'time', 'dur'))",
            "CHECK (provisional IS NULL OR provisional IN (0, 1))",
        ],
        without_rowid: false,
    },
    Table {
        name: "coord_defs",
        columns: &[
            ("coord_row", Int),
            ("def_key", Text),
            ("value_kind", Text),
            ("dtype", Text),
            ("length", Int),
            ("units", Text),
            ("is_exact", Bool),
            ("min_float", Real),
            ("max_float", Real),
            ("step_float", Real),
            ("min_int", Int),
            ("max_int", Int),
            ("step_int", Int),
            ("min_str", Text),
            ("max_str", Text),
            ("is_relative", Bool),
            ("step_numerator", Int),
            ("step_denominator", Int),
            ("origin_offset", Int),
            ("grid_origin", Real),
            ("grid_step", Real),
            ("grid_count", Int),
            ("grid_first", Int),
            ("grid_stride", Int),
            ("run_count", Int),
            ("direction", Int),
        ],
        constraints: &[
            "PRIMARY KEY (coord_row)",
            "UNIQUE (def_key)",
            "CHECK (value_kind IN ('num', 'time', 'str'))",
            "CHECK (is_exact IN (0, 1))",
            "CHECK (is_relative IS NULL OR is_relative IN (0, 1))",
        ],
        without_rowid: false,
    },
    Table {
        name: "coord_runs",
        columns: &[
            ("coord_row", Int),
            ("run", Int),
            ("count", Int),
            ("min_float", Real),
            ("max_float", Real),
            ("step_float", Real),
            ("min_int", Int),
            ("max_int", Int),
            ("step_int", Int),
        ],
        constraints: &[
            "PRIMARY KEY (coord_row, run)",
            "FOREIGN KEY (coord_row) REFERENCES coord_defs(coord_row) ON DELETE CASCADE",
        ],
        without_rowid: false,
    },
    Table {
        name: "patch_coords",
        columns: &[
            ("patch_row", Int),
            ("coord_name", Text),
            ("coord_dims", Text),
            ("coord_row", Int),
            ("dtype", Text),
        ],
        constraints: &[
            "PRIMARY KEY (patch_row, coord_name)",
            "FOREIGN KEY (patch_row) REFERENCES patches(patch_row) ON DELETE CASCADE",
            "FOREIGN KEY (coord_row) REFERENCES coord_defs(coord_row)",
        ],
        without_rowid: true,
    },
    Table {
        name: "coord_variants",
        columns: &[
            ("variant_key", Text),
            ("coord_name", Text),
            ("dtype", Text),
            ("value_kind", Text),
            ("units", Text),
            ("is_relative", Bool),
            ("patch_count", Int),
        ],
        constraints: &["PRIMARY KEY (variant_key)"],
        without_rowid: false,
    },
];

/// The definitions whose grid the envelope cannot restate: an exact one off
/// its whole ticks or descending, and a float one, which it restates only
/// to rounding.
const GRID_NEEDED: &str = "step_denominator != 1 OR origin_offset != 0 OR step_numerator < 0 \
                               OR grid_count IS NOT NULL";

/// The explicit secondary indexes: name, table, column, WHERE clause.
const INDEXES: &[(&str, &str, &str, Option<&str>)] = &[
    ("idx_pcoords_name", "patch_coords", "coord_name", None),
    // time selections seek it, bounded by `max_time_span`, and time order
    // reads it
    ("idx_patches_time", "patches", "time_min, source_row", None),
    ("idx_cdefs_grid", "coord_defs", "def_key", Some(GRID_NEEDED)),
    (
        "idx_cdefs_runs",
        "coord_defs",
        "coord_row",
        Some("run_count > 1"),
    ),
    // settled queries ask whether a provisional source is held
    (
        "idx_sources_provisional",
        "sources",
        "source_row",
        Some("provisional = 1"),
    ),
];

/// The columns a variant's count fills: its key, its identity columns
/// (`variant_columns`) and the count.
const VARIANT: &str =
    "(variant_key, coord_name, dtype, value_kind, units, is_relative, patch_count)";

/// A variant's identity columns, given the link table's alias.
fn variant_columns(alias: &str) -> String {
    format!("{alias}.coord_name, {alias}.dtype, cd.value_kind, cd.units, cd.is_relative")
}

/// A patch's time span as SQL, of the row `alias` names (`NEW.` or none):
/// a missing start beside an end spans past int64, which the widening's
/// CAST saturates, and queries read the saturated span as no bound.
fn span(alias: &str) -> String {
    format!("{alias}time_max - coalesce({alias}time_min, -9223372036854775808)")
}

/// Widens `meta_data.max_time_span` to the span `value` states.
fn widen(value: &str) -> String {
    format!(
        "UPDATE meta_data SET max_time_span = \
         CAST(max(max_time_span, coalesce({value}, 0)) AS INTEGER)"
    )
}

/// The counting and span triggers, by name, with their bodies. Deletes and
/// narrowing updates leave the span: too wide is still exact.
pub fn triggers() -> Vec<(&'static str, String)> {
    let new = variant_columns("NEW");
    let old = variant_columns("OLD");
    let old_key =
        format!("(SELECT json_array({old}) FROM coord_defs cd WHERE cd.coord_row = OLD.coord_row)");
    let widen_new = format!("{}; END", widen(&span("NEW.")));
    vec![
        (
            "count_patch_added",
            "AFTER INSERT ON patches BEGIN \
             UPDATE meta_data SET patch_count = patch_count + 1; END"
                .into(),
        ),
        (
            "count_patch_removed",
            "AFTER DELETE ON patches BEGIN \
             UPDATE meta_data SET patch_count = patch_count - 1; END"
                .into(),
        ),
        (
            "widen_time_span",
            format!("AFTER INSERT ON patches BEGIN {widen_new}"),
        ),
        (
            "widen_time_span_updated",
            format!("AFTER UPDATE OF time_min, time_max ON patches BEGIN {widen_new}"),
        ),
        (
            "count_variant_added",
            format!(
                "AFTER INSERT ON patch_coords BEGIN \
                 INSERT INTO coord_variants {VARIANT} SELECT json_array({new}), {new}, 1 \
                 FROM coord_defs cd WHERE cd.coord_row = NEW.coord_row \
                 ON CONFLICT (variant_key) \
                 DO UPDATE SET patch_count = patch_count + 1; END"
            ),
        ),
        (
            "count_variant_removed",
            format!(
                "AFTER DELETE ON patch_coords BEGIN \
                 UPDATE coord_variants SET patch_count = patch_count - 1 \
                 WHERE variant_key = {old_key}; \
                 DELETE FROM coord_variants \
                 WHERE variant_key = {old_key} AND patch_count = 0; END"
            ),
        ),
    ]
}

/// What `count_variant_added` does for patch rows `?` to `?` (end excluded),
/// in one statement, for a writer that inserted them with triggers muted.
pub fn count_variants_added() -> String {
    let pc = variant_columns("pc");
    format!(
        "INSERT INTO coord_variants {VARIANT} SELECT json_array({pc}), {pc}, count(*) \
         FROM patch_coords pc JOIN coord_defs cd ON cd.coord_row = pc.coord_row \
         WHERE pc.patch_row >= ? AND pc.patch_row < ? GROUP BY 1 \
         ON CONFLICT (variant_key) \
         DO UPDATE SET patch_count = patch_count + excluded.patch_count"
    )
}

/// What `widen_time_span` does for patch rows `?` to `?` (end excluded).
pub fn widen_time_span() -> String {
    widen(&format!(
        "(SELECT max({}) FROM patches WHERE patch_row >= ? AND patch_row < ?)",
        span("")
    ))
}

/// `"identifier"`, quotes doubled.
pub fn quote(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

/// The CREATE TABLE statement of one table.
fn create_table(table: &Table) -> String {
    let mut parts: Vec<String> = table
        .columns
        .iter()
        .map(|(name, store)| format!("{} {}", quote(name), store.sql()))
        .collect();
    parts.extend(table.constraints.iter().map(|c| c.to_string()));
    let options = if table.without_rowid {
        "WITHOUT ROWID, STRICT"
    } else {
        "STRICT"
    };
    format!(
        "CREATE TABLE IF NOT EXISTS {} ({}) {options}",
        quote(table.name),
        parts.join(", ")
    )
}

/// Every statement that creates an empty schema, in order.
pub fn create_statements() -> Vec<String> {
    let mut out: Vec<String> = TABLES.iter().map(create_table).collect();
    for (name, table, column, filter) in INDEXES {
        let sql = format!("CREATE INDEX IF NOT EXISTS {name} ON {table} ({column})");
        out.push(match filter {
            Some(w) => format!("{sql} WHERE {w}"),
            None => sql,
        });
    }
    for (name, body) in triggers() {
        out.push(format!("CREATE TRIGGER IF NOT EXISTS {name} {body}"));
    }
    out
}

/// The DDL that adds one of a table's columns to an index made before it:
/// nullable, a flag checked as the table checks it.
pub fn added_column(table: &str, column: &str, store: Store) -> String {
    let check = match store {
        Bool => format!(" CHECK ({0} IS NULL OR {0} IN (0, 1))", quote(column)),
        _ => String::new(),
    };
    format!(
        "ALTER TABLE {} ADD COLUMN {} {}{check}",
        quote(table),
        quote(column),
        store.sql()
    )
}

/// The DDL that adds one nullable attr column.
pub fn add_column(table: &str, column: &str, store: Store) -> String {
    format!(
        "ALTER TABLE {} ADD COLUMN {} {}",
        quote(table),
        quote(column),
        store.sql()
    )
}

/// The table named, if the schema holds one.
pub fn table(name: &str) -> Option<&'static Table> {
    TABLES.iter().find(|t| t.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statements_name_every_table_once() {
        let made = create_statements();
        for table in TABLES {
            let head = format!("CREATE TABLE IF NOT EXISTS \"{}\" (", table.name);
            assert_eq!(made.iter().filter(|s| s.starts_with(&head)).count(), 1);
        }
    }

    #[test]
    fn statements_build_a_schema() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        for sql in create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        let count: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'trigger'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 6);
    }

    #[test]
    fn the_tables_hold_no_column_nothing_reads() {
        // dropped as dascore 1.0.0b1 dropped them
        let dropped = [
            ("meta_data", "dascore_version"),
            ("sources", "last_indexed_ns"),
            ("patches", "time_step"),
            ("patches", "distance_min"),
            ("patches", "distance_max"),
            ("patches", "distance_step"),
        ];
        for (table, column) in dropped {
            let held = TABLES
                .iter()
                .filter(|t| t.name == table)
                .any(|t| t.columns.iter().any(|c| c.0 == column));
            assert!(!held, "{table}.{column}");
        }
    }

    /// An empty schema with its `meta_data` row.
    fn schema() -> rusqlite::Connection {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        for sql in create_statements() {
            conn.execute_batch(&sql).unwrap();
        }
        conn.execute_batch(
            "INSERT INTO meta_data VALUES ('dasrust_spool_index', 1, 0, 0, 'null', 0.5, 0, 1, 0, NULL);\
             INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a')",
        )
        .unwrap();
        conn
    }

    fn span(conn: &rusqlite::Connection) -> i64 {
        conn.query_row("SELECT max_time_span FROM meta_data", [], |r| r.get(0))
            .unwrap()
    }

    fn insert(conn: &rusqlite::Connection, row: i64, ends: (Option<i64>, Option<i64>)) {
        conn.execute(
            "INSERT INTO patches (patch_row, source_row, source_patch_key, dims, time_min, \
             time_max) VALUES (?, 1, ?, '', ?, ?)",
            rusqlite::params![row, row.to_string(), ends.0, ends.1],
        )
        .unwrap();
    }

    #[test]
    fn the_span_only_widens() {
        let conn = schema();
        insert(&conn, 1, (Some(10), Some(15)));
        insert(&conn, 2, (Some(20), Some(22)));
        assert_eq!(span(&conn), 5);
        conn.execute("UPDATE patches SET time_max = 40 WHERE patch_row = 2", [])
            .unwrap();
        assert_eq!(span(&conn), 20);
        // narrowing and deleting leave it: too wide is still exact
        conn.execute("UPDATE patches SET time_max = 21 WHERE patch_row = 2", [])
            .unwrap();
        conn.execute("DELETE FROM patches", []).unwrap();
        assert_eq!(span(&conn), 20);
        // no end spans nothing; no start beside an end saturates
        insert(&conn, 3, (Some(0), None));
        assert_eq!(span(&conn), 20);
        insert(&conn, 4, (None, Some(5)));
        assert_eq!(span(&conn), i64::MAX);
    }

    #[test]
    fn a_muted_write_widens_by_its_rows() {
        let conn = schema();
        let trigger = rusqlite::config::DbConfig::SQLITE_DBCONFIG_ENABLE_TRIGGER;
        conn.set_db_config(trigger, false).unwrap();
        insert(&conn, 1, (Some(0), Some(7)));
        insert(&conn, 2, (Some(0), Some(9)));
        assert_eq!(span(&conn), 0);
        conn.execute(&widen_time_span(), [1, 2]).unwrap();
        assert_eq!(span(&conn), 7);
        conn.execute(&widen_time_span(), [2, 3]).unwrap();
        assert_eq!(span(&conn), 9);
    }

    #[test]
    fn quoting_doubles_quotes() {
        assert_eq!(quote("a\"b"), "\"a\"\"b\"");
    }
}
