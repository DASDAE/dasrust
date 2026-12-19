//! One connection to an index file: opened by dascore's rules against the
//! compiled `INDEX_VERSION`, with the schema created where the file is new,
//! an older index added to in place where its version allows it, or read
//! as it stands where the file cannot be written, and a newer one read
//! where it records this version among its readers.

use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags};

use crate::error::{Error, Kind, Result};
use crate::index::schema::{
    self, INDEX_VERSION, MIGRATES_FROM, MIN_READER_VERSION, TABLES, WHAT_IS_THIS,
};
use crate::values::text::py_list;

/// What a new index records beside its schema.
pub struct Fresh<'a> {
    /// The snap, as JSON, and the `max_shift` the index's files are read
    /// under.
    pub snap: &'a str,
    pub max_shift: f64,
}

/// An open index file.
pub struct Conn {
    pub conn: Connection,
    pub path: PathBuf,
    pub read_only: bool,
    /// Write statements and rollbacks run, for the metadata cache.
    pub writes: u64,
    /// Set by `close`: the file is released, and nothing more is asked of it.
    pub closed: bool,
    /// The index version the file held when opened, after any migration:
    /// this engine's, a newer one that this engine reads, or an older one
    /// read as it stands (`refusal`).
    pub version: i64,
    /// Where an older index is read as it stands, through views that give
    /// its tables the columns this version added, as NULL: why the file
    /// could not be added to, which every write is refused with.
    pub refusal: Option<String>,
}

/// SQLite's messages for a write the file refuses: read-only, not to be
/// opened for writing (its folder unwritable), out of space, an I/O error,
/// or permission denied (`sqlite3_errstr`).
const REFUSED: [&str; 5] = [
    "attempt to write a readonly database",
    "unable to open database file",
    "database or disk is full",
    "disk I/O error",
    "access permission denied",
];

/// How an index's version stands against this engine's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    /// Read and written as it is, at this version.
    Read(i64),
    /// Older, of this version, and added to in place before it is read.
    Migrate(i64),
}

impl Conn {
    /// Open `path`, creating its schema when the file holds none, and
    /// check an existing one as dascore does.
    pub fn open(path: &Path, read_only: bool, fresh: &Fresh<'_>) -> Result<Conn> {
        let mut out = Conn::connect(path, read_only)?;
        out.version = out.ensure_schema(fresh)?;
        Ok(out)
    }

    fn connect(path: &Path, read_only: bool) -> Result<Conn> {
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.busy_timeout(Duration::from_millis(30_000))?;
        conn.execute_batch("PRAGMA foreign_keys = ON")?;
        if read_only {
            conn.execute_batch("PRAGMA query_only = ON")?;
        }
        Ok(Conn {
            conn,
            path: path.to_path_buf(),
            read_only,
            writes: 0,
            closed: false,
            version: INDEX_VERSION,
            refusal: None,
        })
    }

    /// Open `path`, an index of another version, rebuilding it in place: in
    /// one write transaction, unless another connection rebuilt it while
    /// this one waited, every table goes, the schema is made again and
    /// `then` runs on it, given the first patch row the old index never
    /// handed out. Every connection open on the file sees the rebuilt index,
    /// where one open on a file deleted and made again would go on writing a
    /// file no other connection reads.
    pub fn rebuild(
        path: &Path,
        fresh: &Fresh<'_>,
        then: impl FnOnce(&Connection, i64) -> Result<()>,
    ) -> Result<Conn> {
        let mut out = Conn::connect(path, false)?;
        // a table dropped whole, its rows neither deleted nor checked
        out.conn.execute_batch("PRAGMA foreign_keys = OFF")?;
        let rebuilt = out.locked(|c| {
            let tables = c.tables()?;
            if !tables.is_empty() {
                match c.validate(&tables) {
                    Err(e) if e.kind == Kind::InvalidIndexVersion => {}
                    other => return c.settle(other?),
                }
            }
            let floor = c.floor(&tables)?;
            for table in &tables {
                let sql = format!("DROP TABLE {}", schema::quote(table));
                c.conn.execute_batch(&sql)?;
            }
            c.create(fresh)?;
            then(&c.conn, floor)?;
            Ok(INDEX_VERSION)
        });
        out.conn.execute_batch("PRAGMA foreign_keys = ON")?;
        out.version = rebuilt?;
        Ok(out)
    }

    /// The first patch row the index of `tables` never handed out.
    fn floor(&self, tables: &[String]) -> Result<i64> {
        let mut next = 1;
        for (table, sql) in [
            (
                "patches",
                "SELECT coalesce(max(patch_row), 0) + 1 FROM patches",
            ),
            (
                "patch_row_floor",
                "SELECT coalesce(max(next_row), 1) FROM patch_row_floor",
            ),
        ] {
            if tables.iter().any(|t| t == table) {
                next = next.max(self.conn.query_row(sql, [], |r| r.get(0))?);
            }
        }
        Ok(next)
    }

    fn tables(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        )?;
        let names = stmt.query_map([], |row| row.get::<_, String>(0))?;
        Ok(names.collect::<rusqlite::Result<_>>()?)
    }

    /// The schema checked, made where the file holds none, or added to
    /// where it is older, or read as it stands where the older file cannot
    /// be written; the version it is read at.
    fn ensure_schema(&mut self, fresh: &Fresh<'_>) -> Result<i64> {
        // the tables and their checks read one commit, as another connection
        // may rebuild the file between them
        self.conn.execute_batch("BEGIN")?;
        let checked = self.tables().and_then(|tables| match tables.is_empty() {
            true => Ok(None),
            false => self.validate(&tables).map(Some),
        });
        let end = self.conn.execute_batch("COMMIT");
        let checked = checked?;
        end?;
        match checked {
            Some(Fit::Read(version)) => return Ok(version),
            Some(Fit::Migrate(version)) if self.read_only => return self.shadow(version, None),
            _ => {}
        }
        let made = self.run_locked(|c| {
            // another connection may have made or migrated it while this one
            // waited
            let tables = c.tables()?;
            if !tables.is_empty() {
                return c.settle(c.validate(&tables)?);
            }
            c.create(fresh)?;
            Ok(INDEX_VERSION)
        });
        match (made, checked) {
            (Err(e), Some(Fit::Migrate(version))) if refusal(&e) => {
                self.shadow(version, Some(e.message()))
            }
            (made, _) => made.map_err(|e| self.refused(e)),
        }
    }

    /// Read an older index as it stands, nothing written to its file: each
    /// table lacking columns this version has is read through a TEMP view
    /// of it that gives them as NULL, which an unqualified name finds
    /// first. `why` the file could not be added to, which every write is
    /// then refused with; none where the connection is read-only.
    fn shadow(&mut self, version: i64, why: Option<String>) -> Result<i64> {
        // the TEMP schema is written to, which `query_only` refuses
        if self.read_only {
            self.conn.execute_batch("PRAGMA query_only = OFF")?;
        }
        let made = (|| -> Result<()> {
            for table in TABLES {
                let have = self.columns(table.name)?;
                let absent: Vec<String> = (table.columns.iter())
                    .filter(|(c, _)| !have.iter().any(|h| h == c))
                    .map(|(c, _)| format!("NULL AS {}", schema::quote(c)))
                    .collect();
                if absent.is_empty() {
                    continue;
                }
                let name = schema::quote(table.name);
                // its rows' order, which a read may ask for
                let rowid = if table.without_rowid {
                    ""
                } else {
                    "rowid AS rowid, "
                };
                let sql = format!(
                    "CREATE TEMP VIEW {name} AS SELECT {rowid}*, {} FROM main.{name}",
                    absent.join(", ")
                );
                self.conn.execute_batch(&sql)?;
            }
            Ok(())
        })();
        if self.read_only {
            self.conn.execute_batch("PRAGMA query_only = ON")?;
        }
        made?;
        self.refusal = why;
        Ok(version)
    }

    /// The version an index that fits is read at, migrated first where it
    /// is older; inside a write transaction.
    fn settle(&self, fit: Fit) -> Result<i64> {
        match fit {
            Fit::Read(version) => Ok(version),
            Fit::Migrate(_) => {
                self.migrate()?;
                Ok(INDEX_VERSION)
            }
        }
    }

    /// Add to an older index what this version's schema has since: the
    /// columns its tables lack, its indexes and triggers, and the versions.
    fn migrate(&self) -> Result<()> {
        for table in TABLES {
            let have = self.columns(table.name)?;
            for (column, store) in table
                .columns
                .iter()
                .filter(|(c, _)| !have.iter().any(|h| h == c))
            {
                let sql = schema::added_column(table.name, column, *store);
                self.conn.execute_batch(&sql)?;
            }
        }
        for sql in schema::create_statements() {
            if !sql.starts_with("CREATE TABLE") {
                self.conn.execute_batch(&sql)?;
            }
        }
        self.conn.execute(
            "UPDATE meta_data SET index_version = ?, min_reader_version = ?",
            [INDEX_VERSION, MIN_READER_VERSION],
        )?;
        Ok(())
    }

    /// One write transaction, as `transaction` runs, `f` given this `Conn`;
    /// a write the file refuses names the index.
    fn locked<T>(&self, f: impl FnOnce(&Conn) -> Result<T>) -> Result<T> {
        self.run_locked(f).map_err(|e| self.refused(e))
    }

    /// `locked`, its errors as SQLite gives them; an older index read as it
    /// stands refuses it as its file refused the migration.
    fn run_locked<T>(&self, f: impl FnOnce(&Conn) -> Result<T>) -> Result<T> {
        if let Some(why) = &self.refusal {
            return Err(Error::text(Kind::InvalidIndex, why.clone()));
        }
        let run = || {
            self.conn.execute_batch("BEGIN IMMEDIATE")?;
            f(self).and_then(|out| Ok(self.conn.execute_batch("COMMIT").map(|_| out)?))
        };
        let out = run();
        // a failed rollback must not mask the error
        if out.is_err() && !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
        out
    }

    /// An error of a write, the path of the index first where it is SQLite's
    /// refusal of the write (`REFUSED`), so a caller knows which file could
    /// not be written.
    fn refused(&self, e: Error) -> Error {
        if !refusal(&e) {
            return e;
        }
        let message = e.message();
        let path = self.path.display();
        Error::text(
            Kind::InvalidIndex,
            format!("Cannot write the index {path}: {message}"),
        )
    }

    /// The schema and the `meta_data` row of a new index.
    fn create(&self, fresh: &Fresh<'_>) -> Result<()> {
        for sql in schema::create_statements() {
            self.conn.execute_batch(&sql)?;
        }
        self.conn.execute(
            "INSERT INTO \"meta_data\" (\"what_is_this\", \"index_version\", \
             \"last_indexed_ns\", \"patch_count\", \"snap\", \"max_shift\", \
             \"max_time_span\", \"min_reader_version\", \"native_indexed_ns\") \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rusqlite::params![
                WHAT_IS_THIS,
                INDEX_VERSION,
                0,
                0,
                "null",
                fresh.max_shift,
                0,
                MIN_READER_VERSION,
                0
            ],
        )?;
        Ok(())
    }

    /// Check an existing index before anything reads or writes it: how its
    /// version fits this engine's.
    fn validate(&self, tables: &[String]) -> Result<Fit> {
        let incomplete = |missing: Vec<String>| {
            Error::text(
                Kind::InvalidIndex,
                format!(
                    "Existing spool index is incomplete; missing tables {}. \
                 Delete it and rebuild the index.",
                    py_list(&missing)
                ),
            )
        };
        let absent = |have: &[String]| -> Vec<String> {
            let mut out: Vec<String> = TABLES
                .iter()
                .map(|t| t.name.to_string())
                .filter(|t| !have.contains(t))
                .collect();
            out.sort();
            out
        };
        if !tables.iter().any(|t| t == "meta_data") {
            return Err(incomplete(absent(tables)));
        }
        // a version before 4 records no reader version
        let readers = match self
            .columns("meta_data")?
            .iter()
            .any(|c| c == "min_reader_version")
        {
            true => "min_reader_version",
            false => "NULL",
        };
        let mut stmt = self.conn.prepare(&format!(
            "SELECT what_is_this, index_version, {readers} FROM meta_data"
        ))?;
        let rows: Vec<(Option<String>, Option<i64>, Option<i64>)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        if rows.len() != 1 || rows[0].0.as_deref() != Some(WHAT_IS_THIS) {
            let msg = "File is not a valid dasrust spool index; give dasrust its own index path.";
            return Err(Error::text(Kind::InvalidIndex, msg));
        }
        let version = rows[0].1.unwrap_or(0);
        let read_by = rows[0].2.unwrap_or(version);
        if version > INDEX_VERSION && read_by > INDEX_VERSION {
            let msg = format!(
                "Spool index version {version} was written by a newer dasrust, which \
                 this version (index version {INDEX_VERSION}) cannot read. Upgrade \
                 dasrust, or give this version its own index."
            );
            return Err(if self.read_only {
                Error::text(Kind::InvalidIndexVersion, msg)
            } else {
                Error::text(Kind::InvalidIndex, msg)
            });
        }
        if version < MIGRATES_FROM {
            return Err(older(version));
        }
        if version < INDEX_VERSION {
            return Ok(Fit::Migrate(version));
        }
        let missing = absent(tables);
        if !missing.is_empty() {
            return Err(incomplete(missing));
        }
        let mut stmt = self
            .conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'trigger'")?;
        let triggers: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut missing: Vec<String> = schema::triggers()
            .into_iter()
            .map(|(name, _)| name.to_string())
            .filter(|t| !triggers.contains(t))
            .collect();
        missing.sort();
        if !missing.is_empty() {
            return Err(Error::text(
                Kind::InvalidIndex,
                format!(
                    "Spool index is missing triggers {}; delete it and rebuild.",
                    py_list(&missing)
                ),
            ));
        }
        for table in TABLES {
            let have = self.columns(table.name)?;
            let mut absent: Vec<String> = table
                .columns
                .iter()
                .map(|(c, _)| c.to_string())
                .filter(|c| !have.contains(c))
                .collect();
            absent.sort();
            if !absent.is_empty() {
                return Err(Error::text(
                    Kind::InvalidIndex,
                    format!(
                        "Spool index table '{}' is missing columns {}; delete it and rebuild.",
                        table.name,
                        py_list(&absent)
                    ),
                ));
            }
        }
        let have = self.columns("attrs")?;
        let mut stmt = self.conn.prepare("SELECT column_name FROM attr_meta")?;
        let wanted: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut absent: Vec<String> = wanted.into_iter().filter(|c| !have.contains(c)).collect();
        absent.sort();
        absent.dedup();
        if !absent.is_empty() {
            return Err(Error::text(
                Kind::InvalidIndex,
                format!(
                    "Spool index attrs table is missing dynamic columns {}; delete it and rebuild.",
                    py_list(&absent)
                ),
            ));
        }
        Ok(Fit::Read(version))
    }

    /// Release the file, as dascore's indexer closes its connection.
    pub fn close(&mut self) -> Result<()> {
        let open = std::mem::replace(&mut self.conn, Connection::open_in_memory()?);
        self.closed = true;
        open.close().map_err(|(_, e)| e.into())
    }

    /// Refuse a closed connection.
    pub fn check_open(&self) -> Result<()> {
        match self.closed {
            false => Ok(()),
            true => Err(Error::text(
                Kind::InvalidIndex,
                format!("The index {} is closed.", self.path.display()),
            )),
        }
    }

    /// Run `f` in one write transaction, committing what it did, or rolling
    /// it back where it fails; refused where another version rebuilt the
    /// index in place since this connection opened it.
    pub fn transaction<T>(&mut self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        self.writes += 1;
        self.locked(|c| {
            c.same_version()?;
            f(&c.conn)
        })
    }

    /// Refuse an index whose version is no longer the one it was opened at.
    fn same_version(&self) -> Result<()> {
        let sql = "SELECT index_version, min_reader_version FROM meta_data";
        let (found, read_by) = self
            .conn
            .query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
        self.still(found, read_by)
    }

    /// Refuse a version `found` that is neither the one opened nor a newer
    /// one this engine reads (`read_by` no newer than its own): another
    /// version rebuilt the index in place.
    fn still(&self, found: Option<i64>, read_by: Option<i64>) -> Result<()> {
        let newer = |v: i64| v > INDEX_VERSION && read_by.unwrap_or(v) <= INDEX_VERSION;
        if found.is_some_and(|v| v == self.version || newer(v)) {
            return Ok(());
        }
        Err(Error::text(
            Kind::InvalidIndex,
            format!(
                "The index {} was rebuilt as index version {} by another version of \
                 dasrust while this one (index version {INDEX_VERSION}) had it open; \
                 open the spool again.",
                self.path.display(),
                found.map_or("None".to_string(), |v| v.to_string())
            ),
        ))
    }

    /// Run `f`'s reads in one read transaction, so they see one commit, with
    /// the index's `max_time_span`, which bounds the time selections they
    /// lower: another connection's commit between the two reads could add a
    /// patch longer than the bound allows for. Inside a transaction already,
    /// `f` runs in it. Refused where another version rebuilt the index.
    pub fn snapshot<T>(&self, f: impl FnOnce(i64) -> Result<T>) -> Result<T> {
        let read = || {
            let sql = "SELECT max_time_span, index_version, min_reader_version FROM meta_data";
            let (span, version, read_by): (Option<i64>, Option<i64>, Option<i64>) = self
                .conn
                .query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            self.still(version, read_by)?;
            f(span.unwrap_or(0))
        };
        if !self.conn.is_autocommit() {
            return read();
        }
        self.conn.execute_batch("BEGIN")?;
        let out = read();
        // it only read, so ending it either way leaves the file as it was
        let end = self
            .conn
            .execute_batch(if out.is_ok() { "COMMIT" } else { "ROLLBACK" });
        let out = out?;
        end?;
        Ok(out)
    }

    /// The columns a table holds.
    pub fn columns(&self, table: &str) -> Result<Vec<String>> {
        let sql = format!("PRAGMA table_info({})", schema::quote(table));
        let mut stmt = self.conn.prepare(&sql)?;
        let names = stmt.query_map([], |r| r.get::<_, String>(1))?;
        Ok(names.collect::<rusqlite::Result<_>>()?)
    }

    /// The state the metadata cache is valid at: this connection's writes,
    /// its changes, and the file's `data_version`.
    pub fn state(&self) -> Result<(u64, u64, i64)> {
        Ok((self.writes, self.conn.total_changes(), self.data_version()?))
    }

    /// The file's `data_version`, which another connection's commit moves.
    pub fn data_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }

    /// The `meta_data` row's fields the read path consults; refused where
    /// another version rebuilt the index.
    pub fn metadata(&self) -> Result<Metadata> {
        let sql = "SELECT last_indexed_ns, patch_count, snap, max_shift, index_version, \
                   min_reader_version, native_indexed_ns FROM meta_data";
        let (meta, version, read_by) = self.conn.query_row(sql, [], |r| {
            let meta = Metadata {
                last_indexed_ns: r.get::<_, Option<i64>>(0)?.unwrap_or(0),
                native_indexed_ns: r.get::<_, Option<i64>>(6)?.unwrap_or(0),
                patch_count: r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                snap: r.get::<_, Option<String>>(2)?,
                max_shift: r.get::<_, Option<f64>>(3)?,
            };
            Ok((
                meta,
                r.get::<_, Option<i64>>(4)?,
                r.get::<_, Option<i64>>(5)?,
            ))
        })?;
        self.still(version, read_by)?;
        Ok(meta)
    }
}

/// Whether an error is SQLite's refusal of a write (`REFUSED`).
fn refusal(e: &Error) -> bool {
    e.kind == Kind::InvalidIndex && REFUSED.contains(&e.message().as_str())
}

/// An index too old to add to in place, which is built again.
fn older(version: i64) -> Error {
    Error::text(
        Kind::InvalidIndexVersion,
        format!(
            "Spool index version {version} is older than supported version \
             {INDEX_VERSION}; open its data directory with `dc.spool(directory)` to \
             rebuild it."
        ),
    )
}

/// The `meta_data` fields the read path consults.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub last_indexed_ns: i64,
    /// When a native-only host's first update finished, or 0.
    pub native_indexed_ns: i64,
    pub patch_count: i64,
    pub snap: Option<String>,
    pub max_shift: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_index_too_old_to_add_to_is_refused() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        drop(Conn::open(&path, false, &fresh).unwrap());
        let older = MIGRATES_FROM - 1;
        Connection::open(&path)
            .unwrap()
            .execute("UPDATE meta_data SET index_version = ?", [older])
            .unwrap();
        for read_only in [false, true] {
            let Err(e) = Conn::open(&path, read_only, &fresh) else {
                panic!("an index of version {older} opened");
            };
            assert_eq!(e.kind, Kind::InvalidIndexVersion);
            assert_eq!(
                e.message(),
                format!(
                    "Spool index version {older} is older than supported version \
                     {INDEX_VERSION}; open its data directory with `dc.spool(directory)` to \
                     rebuild it."
                )
            );
        }
    }

    /// An index of a version too old to add to, holding one source, at
    /// `path`.
    fn last_version(path: &Path, fresh: &Fresh<'_>) {
        drop(Conn::open(path, false, fresh).unwrap());
        let older = Connection::open(path).unwrap();
        older
            .execute_batch(
                "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a.h5'); \
                 INSERT INTO patches (patch_row, source_row, dims) VALUES (5, 1, 'time')",
            )
            .unwrap();
        older
            .execute(
                "UPDATE meta_data SET index_version = ?",
                [MIGRATES_FROM - 1],
            )
            .unwrap();
    }

    /// What version 4 added to version 3's schema, as its statements
    /// spell them.
    const SINCE_3: [&str; 6] = [
        ", \"provisional\" INTEGER",
        ", \"native\" INTEGER",
        ", CHECK (provisional IS NULL OR provisional IN (0, 1))",
        ", CHECK (native IS NULL OR native IN (0, 1))",
        ", \"min_reader_version\" INTEGER",
        ", \"native_indexed_ns\" INTEGER",
    ];

    /// A version 3 index at `path`, holding one source of one patch.
    fn version_3(path: &Path) {
        let conn = Connection::open(path).unwrap();
        for sql in schema::create_statements() {
            if sql.starts_with("CREATE INDEX") && sql.contains("provisional") {
                continue;
            }
            let sql = SINCE_3
                .iter()
                .fold(sql, |sql, added| sql.replace(added, ""));
            conn.execute_batch(&sql).unwrap();
        }
        conn.execute_batch(
            "INSERT INTO meta_data VALUES ('dasrust_spool_index', 3, 7, 0, 'null', 0.5, 0); \
             INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a.h5'); \
             INSERT INTO patches (patch_row, source_row, dims) VALUES (5, 1, 'time')",
        )
        .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn an_index_of_version_3_that_cannot_be_written_is_read_as_it_stands() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        version_3(&path);
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let before = std::fs::read(&path).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444)).unwrap();
        let mut conn = Conn::open(&path, false, &fresh).unwrap();
        assert_eq!(conn.version, 3);
        assert_eq!(
            one_int(
                &conn.conn,
                "SELECT count(*) FROM sources WHERE native IS NULL"
            ),
            1
        );
        assert_eq!(conn.metadata().unwrap().native_indexed_ns, 0);
        // a write is refused as the migration was, naming the index
        let Err(e) = conn.transaction(|_| Ok(())) else {
            panic!("a write to an index read as it stands");
        };
        let named = format!(
            "Cannot write the index {}: attempt to write a readonly database",
            path.display()
        );
        assert_eq!((e.kind, e.message()), (Kind::InvalidIndex, named));
        drop(conn);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn an_index_of_version_3_is_added_to_in_place() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        version_3(&path);
        assert!(
            !Connection::open(&path)
                .unwrap()
                .prepare("SELECT provisional FROM sources")
                .is_ok()
        );
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        // read as it stands where it is not to be written, the columns 4
        // added read as NULL, nothing added to the file
        let read = Conn::open(&path, true, &fresh).unwrap();
        assert_eq!(read.version, 3);
        let sql = "SELECT provisional IS NULL AND native IS NULL FROM sources";
        assert_eq!(one_int(&read.conn, sql), 1);
        drop(read);
        assert!(
            !Connection::open(&path)
                .unwrap()
                .prepare("SELECT provisional FROM sources")
                .is_ok()
        );
        let conn = Conn::open(&path, false, &fresh).unwrap();
        assert_eq!(conn.version, INDEX_VERSION);
        let c = &conn.conn;
        assert_eq!(
            one_int(c, "SELECT index_version FROM meta_data"),
            INDEX_VERSION
        );
        assert_eq!(
            one_int(c, "SELECT min_reader_version FROM meta_data"),
            MIN_READER_VERSION
        );
        // its rows and its mark kept
        assert_eq!(one_int(c, "SELECT last_indexed_ns FROM meta_data"), 7);
        assert_eq!(one_int(c, "SELECT patch_row FROM patches"), 5);
        assert_eq!(
            one_int(c, "SELECT count(*) FROM sources WHERE provisional IS NULL"),
            1
        );
        let sql = "SELECT count(*) FROM sqlite_master WHERE name = 'idx_sources_provisional'";
        assert_eq!(one_int(c, sql), 1);
        // the flags it gains are checked as a new index checks them
        let refused = c.execute("UPDATE sources SET provisional = 2", []);
        assert!(refused.is_err());
        drop(conn);
        assert_eq!(
            Conn::open(&path, true, &fresh).unwrap().version,
            INDEX_VERSION
        );
    }

    #[test]
    fn a_newer_index_this_version_reads_is_read_and_written_as_it_is() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        drop(Conn::open(&path, false, &fresh).unwrap());
        let newer = INDEX_VERSION + 1;
        Connection::open(&path)
            .unwrap()
            .execute_batch(&format!(
                "ALTER TABLE sources ADD COLUMN later TEXT; \
                 UPDATE meta_data SET index_version = {newer}"
            ))
            .unwrap();
        for read_only in [true, false] {
            let mut conn = Conn::open(&path, read_only, &fresh).unwrap();
            assert_eq!(conn.version, newer);
            conn.snapshot(|_| Ok(())).unwrap();
            conn.metadata().unwrap();
            if !read_only {
                let sql = "INSERT INTO sources (source_row, base_uri, source_path) \
                           VALUES (1, '', 'a.h5')";
                conn.transaction(|c| Ok(c.execute_batch(sql)?)).unwrap();
            }
        }
        let c = Connection::open(&path).unwrap();
        assert_eq!(one_int(&c, "SELECT index_version FROM meta_data"), newer);
        assert_eq!(
            one_int(&c, "SELECT count(*) FROM sources WHERE later IS NULL"),
            1
        );
        // one that asks a newer reader is refused
        c.execute("UPDATE meta_data SET min_reader_version = ?", [newer])
            .unwrap();
        for (read_only, kind) in [
            (true, Kind::InvalidIndexVersion),
            (false, Kind::InvalidIndex),
        ] {
            let e = Conn::open(&path, read_only, &fresh).err().expect("refused");
            assert_eq!(e.kind, kind);
            assert!(
                e.message().contains("written by a newer dasrust"),
                "{}",
                e.message()
            );
        }
    }

    fn one_int(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    #[test]
    fn a_rebuild_is_seen_by_a_connection_open_on_the_file() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        last_version(&path, &fresh);
        let other = Connection::open(&path).unwrap();
        let rebuilt = Conn::rebuild(&path, &fresh, |c, next| {
            assert_eq!(next, 6, "the first patch row the old index never gave");
            Ok(c.execute_batch("UPDATE meta_data SET last_indexed_ns = -1")?)
        })
        .unwrap();
        for conn in [&other, &rebuilt.conn] {
            let version = one_int(conn, "SELECT index_version FROM meta_data");
            assert_eq!(version, INDEX_VERSION);
            assert_eq!(one_int(conn, "SELECT last_indexed_ns FROM meta_data"), -1);
            assert_eq!(one_int(conn, "SELECT count(*) FROM sources"), 0);
        }
        // foreign keys back on for the writes that follow
        assert_eq!(one_int(&rebuilt.conn, "PRAGMA foreign_keys"), 1);
    }

    #[test]
    fn an_index_rebuilt_meanwhile_is_kept() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        last_version(&path, &fresh);
        // another connection's rebuild, done while this one waited
        Connection::open(&path)
            .unwrap()
            .execute("UPDATE meta_data SET index_version = ?", [INDEX_VERSION])
            .unwrap();
        let kept = Conn::rebuild(&path, &fresh, |_, _| panic!("rebuilt again")).unwrap();
        assert_eq!(one_int(&kept.conn, "SELECT count(*) FROM sources"), 1);
    }

    #[test]
    fn a_write_after_another_version_rebuilt_the_index_is_refused() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let mut conn = Conn::open(&path, false, &fresh).unwrap();
        conn.transaction(|_| Ok(())).unwrap();
        let newer = INDEX_VERSION + 1;
        Connection::open(&path)
            .unwrap()
            .execute(
                "UPDATE meta_data SET index_version = ?1, min_reader_version = ?1",
                [newer],
            )
            .unwrap();
        let e = conn
            .transaction(|c| Ok(c.execute_batch("DELETE FROM sources")?))
            .unwrap_err();
        assert_eq!(e.kind, Kind::InvalidIndex);
        assert_eq!(
            e.message(),
            format!(
                "The index {} was rebuilt as index version {newer} by another version of \
                 dasrust while this one (index version {INDEX_VERSION}) had it open; open \
                 the spool again.",
                path.display()
            )
        );
        assert!(conn.conn.is_autocommit(), "the transaction was rolled back");
    }

    #[test]
    fn a_read_after_another_version_rebuilt_the_index_is_refused() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let conn = Conn::open(&path, false, &fresh).unwrap();
        Connection::open(&path)
            .unwrap()
            .execute(
                "UPDATE meta_data SET index_version = ?1, min_reader_version = ?1",
                [INDEX_VERSION + 1],
            )
            .unwrap();
        let refused = |e: Error| e.kind == Kind::InvalidIndex && e.message().contains("rebuilt");
        assert!(refused(conn.snapshot(|_| Ok(())).unwrap_err()));
        assert!(refused(conn.metadata().unwrap_err()));
        assert!(conn.conn.is_autocommit(), "the read transaction was ended");
    }

    #[test]
    fn a_closed_index_releases_its_file_and_refuses() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let mut conn = Conn::open(&path, false, &fresh).unwrap();
        conn.close().unwrap();
        let e = conn.check_open().unwrap_err();
        assert_eq!(e.kind, Kind::InvalidIndex);
        assert!(e.message().ends_with("is closed."));
        // the connection left holds no file
        assert!(conn.conn.path().is_none_or(str::is_empty));
    }

    #[test]
    fn a_snapshot_inside_a_transaction_reads_in_it() {
        let dir = crate::tempdir::Dir::new("conn");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let conn = Conn::open(&dir.path().join("index.sqlite3"), false, &fresh).unwrap();
        conn.conn
            .execute_batch("BEGIN; UPDATE meta_data SET max_time_span = 5")
            .unwrap();
        assert_eq!(conn.snapshot(Ok).unwrap(), 5);
        assert!(
            !conn.conn.is_autocommit(),
            "the caller's transaction is open"
        );
        conn.conn.execute_batch("ROLLBACK").unwrap();
        assert_eq!(conn.snapshot(Ok).unwrap(), 0);
    }

    const FRESH: Fresh<'static> = Fresh {
        snap: "null",
        max_shift: 0.5,
    };

    #[test]
    fn the_state_moves_with_each_write_change_and_outside_commit() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let mut conn = Conn::open(&path, false, &FRESH).unwrap();
        let (writes, changes, version) = conn.state().unwrap();
        // a write transaction counts, though it changes nothing
        conn.transaction(|_| Ok(())).unwrap();
        assert_eq!(conn.state().unwrap(), (writes + 1, changes, version));
        conn.conn
            .execute("UPDATE meta_data SET patch_count = 3", [])
            .unwrap();
        assert_eq!(conn.state().unwrap(), (writes + 1, changes + 1, version));
        Connection::open(&path)
            .unwrap()
            .execute("UPDATE meta_data SET patch_count = 4", [])
            .unwrap();
        let (_, _, moved) = conn.state().unwrap();
        assert_ne!(moved, version);
        assert_eq!(conn.data_version().unwrap(), moved);
    }

    /// `edit` run on a new index at `path`, outside any check.
    fn edited(path: &Path, edit: &str) {
        drop(Conn::open(path, false, &FRESH).unwrap());
        Connection::open(path).unwrap().execute_batch(edit).unwrap();
    }

    fn refused(out: Result<Conn>) -> String {
        match out {
            Err(e) if e.kind == Kind::InvalidIndex => e.message(),
            Err(e) => panic!("{:?}: {}", e.kind, e.message()),
            Ok(_) => panic!("opened"),
        }
    }

    #[test]
    fn an_index_naming_the_wrong_rows_or_columns_is_refused() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let invalid = "File is not a valid dasrust spool index; give dasrust its own index path.";
        for edit in [
            "DELETE FROM meta_data",
            "PRAGMA ignore_check_constraints = ON; UPDATE meta_data SET what_is_this = 'x'",
        ] {
            let _ = std::fs::remove_file(&path);
            edited(&path, edit);
            assert_eq!(refused(Conn::open(&path, false, &FRESH)), invalid);
        }
        // the attr columns `attr_meta` names, held or not
        let _ = std::fs::remove_file(&path);
        edited(
            &path,
            "ALTER TABLE attrs ADD COLUMN a__num REAL; \
             INSERT INTO attr_meta VALUES ('a', 'num', 'a__num', NULL, 0)",
        );
        drop(Conn::open(&path, false, &FRESH).unwrap());
        Connection::open(&path)
            .unwrap()
            .execute_batch("INSERT INTO attr_meta VALUES ('b', 'num', 'b__num', NULL, 0)")
            .unwrap();
        assert_eq!(
            refused(Conn::open(&path, false, &FRESH)),
            "Spool index attrs table is missing dynamic columns ['b__num']; delete it and rebuild."
        );
    }

    #[test]
    fn a_rebuild_leaves_a_file_that_is_not_an_index_alone() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("other.sqlite3");
        Connection::open(&path)
            .unwrap()
            .execute_batch("CREATE TABLE foo (x INTEGER)")
            .unwrap();
        let out = Conn::rebuild(&path, &FRESH, |_, _| panic!("rebuilt"));
        assert_eq!(
            refused(out),
            "Existing spool index is incomplete; missing tables ['attr_meta', 'attrs', \
             'coord_defs', 'coord_runs', 'coord_variants', 'meta_data', 'patch_coords', \
             'patches', 'sources']. Delete it and rebuild the index."
        );
        let held = one_int(
            &Connection::open(&path).unwrap(),
            "SELECT count(*) FROM sqlite_master WHERE name = 'foo'",
        );
        assert_eq!(held, 1);
    }

    #[test]
    fn a_rebuild_of_a_file_emptied_meanwhile_makes_the_schema() {
        let dir = crate::tempdir::Dir::new("conn");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let path = dir.path().join("index.sqlite3");
        let rebuilt = Conn::rebuild(&path, &fresh, |_, next| {
            assert_eq!(next, 1, "no patch row was handed out");
            Ok(())
        })
        .unwrap();
        let version = one_int(&rebuilt.conn, "SELECT index_version FROM meta_data");
        assert_eq!(version, INDEX_VERSION);
    }
}
