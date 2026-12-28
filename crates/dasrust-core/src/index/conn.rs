//! One connection to an index file: opened by dascore's rules against the
//! compiled `INDEX_VERSION`, with the schema created where the file is new,
//! an older index built again and a newer one refused.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use rusqlite::functions::FunctionFlags;
use rusqlite::{Connection, OpenFlags};

use crate::catalog::pred::Even;
use crate::error::{Error, Kind, Result};
use crate::index::hive;
use crate::index::host::OWN_READERS;
use crate::index::schema::{self, INDEX_VERSION, TABLES, WHAT_IS_THIS};
use crate::values::ids::read::derive;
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

/// The SQL functions of `query`: `hive_data_id` (`query::attr_expr`), of
/// which the rows of one folder share what it states, so the last operation
/// is kept, and `reaches_end` (`Even::reaches`).
pub(super) fn add_functions(conn: &Connection) -> Result<()> {
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    let last: Mutex<(String, Option<String>)> = Mutex::default();
    conn.create_scalar_function("hive_data_id", 2, flags, move |ctx| {
        let (Some(id), Some(stated)) = (ctx.get::<Option<String>>(0)?, ctx.get(1)?) else {
            return ctx.get::<Option<String>>(0);
        };
        let mut last = last.lock().unwrap_or_else(PoisonError::into_inner);
        if last.0 != stated {
            *last = (String::clone(&stated), hive::operation(&stated));
        }
        Ok(Some(match &last.1 {
            Some(operation) if !id.is_empty() => derive(&[&id], operation),
            _ => id,
        }))
    })?;
    conn.create_scalar_function("reaches_end", 7, flags, |ctx| {
        let (low, high, step) = (ctx.get(3)?, ctx.get(4)?, ctx.get(5)?);
        let dtype = ctx.get_raw(6).as_str_or_null()?.unwrap_or_default();
        let even = Even {
            low,
            high,
            step,
            dtype,
        };
        Ok(even.reaches(ctx.get(0)?, ctx.get(1)?, ctx.get(2)?))
    })?;
    Ok(())
}

impl Conn {
    /// Open `path`, creating its schema when the file holds none, and
    /// check an existing one as dascore does.
    pub fn open(path: &Path, read_only: bool, fresh: &Fresh<'_>) -> Result<Conn> {
        let out = Conn::connect(path, read_only)?;
        out.ensure_schema(fresh)?;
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
        add_functions(&conn)?;
        Ok(Conn {
            conn,
            path: path.to_path_buf(),
            read_only,
            writes: 0,
            closed: false,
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
        let out = Conn::connect(path, false)?;
        // a table dropped whole, its rows neither deleted nor checked
        out.conn.execute_batch("PRAGMA foreign_keys = OFF")?;
        let rebuilt = out.locked(|c| {
            let tables = c.tables()?;
            if !tables.is_empty() {
                match c.validate(&tables) {
                    Err(e) if e.kind == Kind::InvalidIndexVersion => {}
                    other => return other,
                }
            }
            let floor = c.floor(&tables)?;
            for table in &tables {
                let sql = format!("DROP TABLE {}", schema::quote(table));
                c.conn.execute_batch(&sql)?;
            }
            c.create(fresh)?;
            then(&c.conn, floor)
        });
        out.conn.execute_batch("PRAGMA foreign_keys = ON")?;
        rebuilt?;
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

    /// The schema checked, or made where the file holds none.
    fn ensure_schema(&self, fresh: &Fresh<'_>) -> Result<()> {
        // the tables and their checks read one commit, as another connection
        // may rebuild the file between them
        self.conn.execute_batch("BEGIN")?;
        let checked = self.tables().and_then(|tables| match tables.is_empty() {
            true => Ok(false),
            false => self.validate(&tables).map(|()| true),
        });
        let end = self.conn.execute_batch("COMMIT");
        let checked = checked?;
        end?;
        if checked {
            return Ok(());
        }
        self.locked(|c| {
            // another connection may have made it while this one waited
            let tables = c.tables()?;
            match tables.is_empty() {
                true => c.create(fresh),
                false => c.validate(&tables),
            }
        })
    }

    /// One write transaction, as `transaction` runs, `f` given this `Conn`;
    /// a write the file refuses names the index.
    fn locked<T>(&self, f: impl FnOnce(&Conn) -> Result<T>) -> Result<T> {
        let run = || {
            self.conn.execute_batch("BEGIN IMMEDIATE")?;
            f(self).and_then(|out| Ok(self.conn.execute_batch("COMMIT").map(|_| out)?))
        };
        let out = run();
        // a failed rollback must not mask the error
        if out.is_err() && !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
        out.map_err(|e| self.refused(e))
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
             \"max_time_span\", \"readers\") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rusqlite::params![
                WHAT_IS_THIS,
                INDEX_VERSION,
                0,
                0,
                "null",
                fresh.max_shift,
                0,
                OWN_READERS
            ],
        )?;
        Ok(())
    }

    /// Check an existing index before anything reads or writes it.
    fn validate(&self, tables: &[String]) -> Result<()> {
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
        let mut stmt = self
            .conn
            .prepare("SELECT what_is_this, index_version FROM meta_data")?;
        let rows: Vec<(Option<String>, Option<i64>)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        if rows.len() != 1 || rows[0].0.as_deref() != Some(WHAT_IS_THIS) {
            let msg = "File is not a valid dasrust spool index; give dasrust its own index path.";
            return Err(Error::text(Kind::InvalidIndex, msg));
        }
        let version = rows[0].1.unwrap_or(0);
        if version > INDEX_VERSION {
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
        if version < INDEX_VERSION {
            return Err(older(version));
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
        Ok(())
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

    /// Refuse an index another version of dasrust rebuilt in place since it
    /// was opened.
    fn same_version(&self) -> Result<()> {
        let sql = "SELECT index_version FROM meta_data";
        self.still(self.conn.query_row(sql, [], |r| r.get(0))?)
    }

    /// Refuse a version `found` that is not this engine's.
    fn still(&self, found: Option<i64>) -> Result<()> {
        if found == Some(INDEX_VERSION) {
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
            let sql = "SELECT max_time_span, index_version FROM meta_data";
            let (span, version): (Option<i64>, Option<i64>) =
                (self.conn).query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
            self.still(version)?;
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
                   readers FROM meta_data";
        let (meta, version) = self.conn.query_row(sql, [], |r| {
            let meta = Metadata {
                last_indexed_ns: r.get::<_, Option<i64>>(0)?.unwrap_or(0),
                patch_count: r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                snap: r.get::<_, Option<String>>(2)?,
                max_shift: r.get::<_, Option<f64>>(3)?,
                readers: r.get::<_, Option<String>>(5)?.unwrap_or_default(),
            };
            Ok((meta, r.get(4)?))
        })?;
        self.still(version)?;
        Ok(meta)
    }
}

/// Whether an error is SQLite's refusal of a write (`REFUSED`).
fn refusal(e: &Error) -> bool {
    e.kind == Kind::InvalidIndex && REFUSED.contains(&e.message().as_str())
}

/// An older index, which is built again.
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

/// Whether `path` holds an index of a version this one builds again, or one
/// scanned with other readers than the host's (`Host::readers`), which is as
/// none where it cannot be written.
pub fn outdated(path: &Path, readers: &str) -> bool {
    let sql = "SELECT * FROM meta_data WHERE what_is_this = ?";
    let other = |r: &rusqlite::Row<'_>| {
        Ok(r.get::<_, i64>("index_version")? < INDEX_VERSION
            || r.get::<_, String>("readers")? != readers)
    };
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .and_then(|c| c.query_row(sql, [WHAT_IS_THIS], other))
        .is_ok_and(|other| other)
}

/// The `meta_data` fields the read path consults.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    pub last_indexed_ns: i64,
    pub patch_count: i64,
    pub snap: Option<String>,
    pub max_shift: Option<f64>,
    /// Whose readers its files were scanned with (`Host::readers`).
    pub readers: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_older_index_is_told_from_one_to_refuse() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        drop(Conn::open(&path, false, &fresh).unwrap());
        let older = INDEX_VERSION - 1;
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

    /// An index of the version before, holding one source, at `path`.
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
                [INDEX_VERSION - 1],
            )
            .unwrap();
    }

    #[test]
    fn a_newer_index_is_refused() {
        let dir = crate::tempdir::Dir::new("conn");
        let path = dir.path().join("index.sqlite3");
        drop(Conn::open(&path, false, &FRESH).unwrap());
        Connection::open(&path)
            .unwrap()
            .execute(
                "UPDATE meta_data SET index_version = ?",
                [INDEX_VERSION + 1],
            )
            .unwrap();
        for (read_only, kind) in [
            (true, Kind::InvalidIndexVersion),
            (false, Kind::InvalidIndex),
        ] {
            let e = Conn::open(&path, read_only, &FRESH).err().expect("refused");
            assert_eq!(e.kind, kind);
            let why = e.message();
            assert!(why.contains("written by a newer dasrust"), "{why}");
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
            .execute("UPDATE meta_data SET index_version = ?", [newer])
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
                "UPDATE meta_data SET index_version = ?",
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
             INSERT INTO attr_meta VALUES ('a', 'num', 'a__num', NULL)",
        );
        drop(Conn::open(&path, false, &FRESH).unwrap());
        Connection::open(&path)
            .unwrap()
            .execute_batch("INSERT INTO attr_meta VALUES ('b', 'num', 'b__num', NULL)")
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
