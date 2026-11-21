//! The index's schema, as the file holds it: the tables and their columns,
//! constraints, indexes and the counting triggers, at daso3's compiled
//! `INDEX_VERSION`. The statements are the ones dascore issues for the same
//! version, so a file either library built reads the same to both.

/// The schema version this engine reads and writes.
pub const INDEX_VERSION: i64 = 39;
/// The identity string the `meta_data` table holds.
pub const WHAT_IS_THIS: &str = "dascore_spool_index";
/// The index file's name inside a data directory.
pub const INDEX_NAME: &str = ".dascore_index.sqlite3";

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
            ("dascore_version", Text),
            ("last_indexed_ns", Int),
            ("patch_count", Int),
            ("snap", Text),
            ("max_shift", Real),
        ],
        constraints: &[
            "PRIMARY KEY (what_is_this)",
            "CHECK (what_is_this = 'dascore_spool_index')",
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
            ("last_indexed_ns", Int),
            ("ordinal", Int),
        ],
        constraints: &[
            "PRIMARY KEY (source_row)",
            "UNIQUE (base_uri, source_path)",
            "CHECK (base_uri IS NOT NULL)",
            "CHECK (source_path IS NOT NULL)",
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
            ("time_step", Int),
            ("distance_min", Real),
            ("distance_max", Real),
            ("distance_step", Real),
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
        ],
        constraints: &[
            "PRIMARY KEY (attr_name, value_kind)",
            "UNIQUE (column_name)",
            "CHECK (value_kind IN ('num', 'str', 'bool', 'time', 'dur'))",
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
            ("run_count", Int),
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

/// The definitions whose grid the envelope cannot restate.
pub const GRID_NEEDED: &str = "step_denominator != 1 OR origin_offset != 0 OR step_numerator < 0";

/// The explicit secondary indexes: name, table, column, WHERE clause.
pub const INDEXES: &[(&str, &str, &str, Option<&str>)] = &[
    ("idx_pcoords_name", "patch_coords", "coord_name", None),
    ("idx_cdefs_grid", "coord_defs", "def_key", Some(GRID_NEEDED)),
    (
        "idx_cdefs_runs",
        "coord_defs",
        "coord_row",
        Some("run_count > 1"),
    ),
];

/// A variant's identity columns, given the link table's alias.
fn variant_columns(alias: &str) -> String {
    format!("{alias}.coord_name, {alias}.dtype, cd.value_kind, cd.units, cd.is_relative")
}

/// The four counting triggers, by name, with their bodies.
pub fn triggers() -> Vec<(&'static str, String)> {
    let new = variant_columns("NEW");
    let old = variant_columns("OLD");
    let old_key =
        format!("(SELECT json_array({old}) FROM coord_defs cd WHERE cd.coord_row = OLD.coord_row)");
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
            "count_variant_added",
            format!(
                "AFTER INSERT ON patch_coords BEGIN \
                 INSERT INTO coord_variants SELECT json_array({new}), {new}, 1 \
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
        "INSERT INTO coord_variants SELECT json_array({pc}), {pc}, count(*) \
         FROM patch_coords pc JOIN coord_defs cd ON cd.coord_row = pc.coord_row \
         WHERE pc.patch_row >= ? AND pc.patch_row < ? GROUP BY 1 \
         ON CONFLICT (variant_key) \
         DO UPDATE SET patch_count = patch_count + excluded.patch_count"
    )
}

/// `"identifier"`, quotes doubled.
pub fn quote(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

/// The CREATE TABLE statement of one table.
pub fn create_table(table: &Table) -> String {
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
        assert_eq!(made.len(), TABLES.len() + INDEXES.len() + 4);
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
        assert_eq!(count, 4);
    }

    #[test]
    fn quoting_doubles_quotes() {
        assert_eq!(quote("a\"b"), "\"a\"\"b\"");
    }
}
