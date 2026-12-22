//! A directory's index as a view's base: candidates by SQL, re-judged by
//! the one evaluator, presented by time.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rusqlite::OptionalExtension;

use crate::catalog::order::{Order, Variants};
use crate::catalog::pred::{Pred, mask};
use crate::catalog::view::{AttrMeta, Base, CoordMeta, Memory, Widest};
use crate::error::{Kind, Result};
use crate::index::conn::{Conn, Fresh, Metadata};
use crate::index::fetch::fetch;
use crate::index::meta::Meta;
use crate::index::query::{FROM, TIME_ORDER, Where, lower};
use crate::pool::locked;
use crate::relation::Relation;

/// Where a directory's index stands against the files: whether its first
/// update finished under the decode it is opened with, for the host that
/// opened it, and whether it was rebuilt or cleared, so it must be walked
/// whole; whether a native-only host's first update built it, which a full
/// host's first update scans again whole; and whether another reader than
/// the host's made its miniSEED rows, whose keys the host's does not find.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub initial_done: bool,
    pub reset: bool,
    pub native_built: bool,
    pub rekeyed: bool,
}

impl Standing {
    /// Whether the index exists: its first update finished under the decode
    /// it is opened with, by either host, a full host's or the native-only
    /// host's, and its rows have the keys the host reads by. Opening and
    /// reading one leave it as it stands, its provisional sources too, until
    /// an update.
    pub fn exists(&self) -> bool {
        (self.initial_done || self.native_built) && !self.rekeyed
    }
}

/// The rows of an index a base presents, by their sources.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Shown {
    /// Every row.
    #[default]
    All,
    /// The rows of sources of these formats and versions, which the
    /// caller's readers read, that a native kernel read: a row dascore's
    /// reader made may be of a file the kernel of its format declines. A
    /// row of an index made before the reader was recorded is shown.
    Formats(Vec<(String, String)>),
}

impl Shown {
    /// Whether the index holds a source of patches not shown.
    pub fn hides(&self, conn: &rusqlite::Connection) -> Result<bool> {
        match self {
            Shown::All => Ok(false),
            Shown::Formats(read) => {
                let sql = "SELECT EXISTS (SELECT 1 FROM sources \
                           WHERE native = 0 AND COALESCE(source_format, '') != '')";
                if conn.query_row(sql, [], |r| r.get(0))? {
                    return Ok(true);
                }
                let sql = "SELECT DISTINCT source_format, COALESCE(format_version, '') \
                           FROM sources WHERE COALESCE(source_format, '') != ''";
                let mut stmt = conn.prepare(sql)?;
                let held = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
                for pair in held {
                    let pair: (String, String) = pair?;
                    if !read.contains(&pair) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    /// The sources shown, as SQL over `sources s`; None for every one.
    pub fn clause(&self) -> Option<String> {
        let text = |x: &str| format!("'{}'", x.replace('\'', "''"));
        match self {
            Shown::All => None,
            Shown::Formats(read) if read.is_empty() => Some("FALSE".into()),
            Shown::Formats(read) => {
                let pairs: Vec<String> = (read.iter())
                    .map(|(f, v)| format!("({}, {})", text(f), text(v)))
                    .collect();
                Some(format!(
                    "s.native IS NOT 0 AND (s.source_format, s.format_version) IN (VALUES {})",
                    pairs.join(", ")
                ))
            }
        }
    }
}

/// An open index and its cached metadata.
pub struct Directory {
    pub root: PathBuf,
    db: Mutex<(Conn, Meta)>,
    /// The snap (as JSON) and max_shift its files are read under.
    pub decode: (String, f64),
    pub standing: Mutex<Standing>,
    /// For a spool of one file, scanned into an index in memory: the file,
    /// and the format and version it was read as.
    pub file: Option<(PathBuf, String, String)>,
    /// Held by whoever updates the index, so one update runs at a time.
    pub syncing: Mutex<()>,
    /// For rows a pickle carries (a plan's parent, a union's part), with no
    /// index opened: whether the index they came from held riders.
    pub detached: Option<bool>,
    /// Moved by every write, so views know their rows may be out of date.
    revision: AtomicU64,
    /// The file's `data_version` when last asked.
    seen: AtomicI64,
    /// The rows its queries present.
    pub shown: Shown,
}

/// No `data_version` seen yet.
const UNSEEN: i64 = i64::MIN;

impl Directory {
    /// Open the index at `path`, of the directory `root`. An index of an
    /// older schema is a cache to rebuild: made again in place and marked
    /// cleared, unless it is read-only.
    pub fn open(root: &Path, path: &Path, read_only: bool, fresh: &Fresh<'_>) -> Result<Directory> {
        let conn = match Conn::open(path, read_only, fresh) {
            Err(e) if e.kind == Kind::InvalidIndexVersion && !read_only => {
                // a row a view still holds names no new patch
                Conn::rebuild(path, fresh, |c, next| {
                    crate::index::write::clear(c)?;
                    crate::index::write::raise_floor(c, next)
                })?
            }
            other => other?,
        };
        Ok(Directory {
            root: root.to_path_buf(),
            db: Mutex::new((conn, Meta::default())),
            decode: (fresh.snap.to_string(), fresh.max_shift),
            standing: Mutex::new(Standing::default()),
            file: None,
            detached: None,
            syncing: Mutex::new(()),
            revision: AtomicU64::new(0),
            seen: AtomicI64::new(UNSEEN),
            shown: Shown::All,
        })
    }

    /// The directory `root` whose rows a pickle carries, its files read
    /// under `fresh`'s decode: an empty index in memory stands for its own,
    /// which held riders or not and was opened read-only or not.
    pub fn detached(
        root: &Path,
        fresh: &Fresh<'_>,
        riders: bool,
        read_only: bool,
    ) -> Result<Directory> {
        let mut dir = Directory::open(root, Path::new(":memory:"), false, fresh)?;
        locked(&dir.db).0.read_only = read_only;
        dir.detached = Some(riders);
        dir.set_standing(Standing {
            initial_done: true,
            reset: false,
            ..Standing::default()
        });
        Ok(dir)
    }

    fn with<T>(&self, f: impl FnOnce(&Conn, &mut Meta) -> Result<T>) -> Result<T> {
        let mut guard = locked(&self.db);
        let (conn, meta) = &mut *guard;
        conn.check_open()?;
        f(conn, meta)
    }

    /// Read through the connection.
    pub fn read<T>(&self, f: impl FnOnce(&rusqlite::Connection) -> Result<T>) -> Result<T> {
        self.with(|conn, _| f(&conn.conn))
    }

    /// Run `f` in one write transaction.
    pub fn write<T>(&self, f: impl FnOnce(&rusqlite::Connection) -> Result<T>) -> Result<T> {
        let mut guard = locked(&self.db);
        guard.0.check_open()?;
        self.revision.fetch_add(1, Ordering::Relaxed);
        guard.0.transaction(f)
    }

    /// How many writes the index has had through this base, and commits
    /// through other connections seen since it opened (the file's
    /// `data_version` moving), so views of it know their rows may be out of
    /// date either way; the last one known while the connection is busy
    /// (`verified_revision`).
    pub fn revision(&self) -> u64 {
        self.verified_revision()
            .unwrap_or_else(|| self.revision.load(Ordering::Relaxed))
    }

    /// The revision with the file's `data_version` read now, or None while
    /// the connection is busy on another thread and a commit through
    /// another connection may be unseen. Not waited for: the thread holding
    /// it may be waiting for this one.
    fn verified_revision(&self) -> Option<u64> {
        let version = match self.db.try_lock() {
            Ok(guard) => guard.0.data_version().ok()?,
            Err(_) => return None,
        };
        let seen = self.seen.swap(version, Ordering::Relaxed);
        if seen != version && seen != UNSEEN {
            self.revision.fetch_add(1, Ordering::Relaxed);
        }
        Some(self.revision.load(Ordering::Relaxed))
    }

    pub fn standing(&self) -> Standing {
        *locked(&self.standing)
    }

    pub fn set_standing(&self, standing: Standing) {
        *locked(&self.standing) = standing;
    }

    pub fn metadata(&self) -> Result<Metadata> {
        self.with(|conn, _| conn.metadata())
    }

    /// The attrs the rows shown may hold (`Meta::attrs`).
    pub fn attr_meta(&self) -> Result<Arc<Vec<AttrMeta>>> {
        self.with(|conn, meta| meta.attrs(conn, &self.shown))
    }

    /// The rows shown, as SQL over `sources s`, where some row is hidden:
    /// None where every row is shown.
    pub fn hiding(&self) -> Result<Option<String>> {
        self.with(|conn, meta| meta.hiding(conn, &self.shown))
    }

    /// `f` run in one read snapshot, given the index's `max_time_span`, the
    /// attrs the rows shown may hold and the SQL of those rows where some
    /// are hidden, each read in it: another connection's commit between
    /// them could hide a row the query then reads, or show one it skips.
    pub fn snapshot<T>(
        &self,
        f: impl FnOnce(&rusqlite::Connection, i64, &[AttrMeta], &Option<String>) -> Result<T>,
    ) -> Result<T> {
        self.with(|conn, meta| {
            conn.snapshot(|span| {
                let attrs = meta.attrs(conn, &self.shown)?;
                let hiding = meta.hiding(conn, &self.shown)?;
                f(&conn.conn, span, &attrs, &hiding)
            })
        })
    }

    /// Every row shown, held in memory in the index's order, read in one
    /// snapshot with the metadata `whole` judges: None where it refuses
    /// them, as where another update is building the index again. What is
    /// asked of them afterwards does not depend on the index any more.
    pub fn held(&self, whole: impl Fn(&Metadata) -> bool) -> Result<Option<Memory>> {
        let rows = self.with(|conn, meta| {
            conn.snapshot(|span| {
                if !whole(&conn.metadata()?) {
                    return Ok(None);
                }
                self.fetched(conn, meta, span, &[], None).map(Some)
            })
        })?;
        Ok(rows.map(|rows| Memory::of(rows).ordered(self.default_order())))
    }

    /// The rows shown that SQL keeps by the predicates, among `ids` where
    /// given; inside a snapshot, `span` the index's `max_time_span`.
    fn fetched(
        &self,
        conn: &Conn,
        meta: &mut Meta,
        span: i64,
        preds: &[Pred],
        ids: Option<&[i64]>,
    ) -> Result<Relation> {
        let attrs = meta.attrs(conn, &self.shown)?;
        let hiding = meta.hiding(conn, &self.shown)?;
        let cond = self.lowered(preds, ids, &attrs, span, &hiding);
        fetch(conn, &cond, &attrs)
    }

    pub fn coord_meta(&self) -> Result<Arc<Vec<CoordMeta>>> {
        self.with(|conn, meta| meta.coords(conn, &self.shown))
    }

    /// Whether some patch holds a coordinate on a dimension not its own.
    pub fn has_riders(&self) -> Result<bool> {
        match self.detached {
            Some(riders) => Ok(riders),
            None => self.with(|conn, meta| meta.riders(conn, &self.shown)),
        }
    }

    pub fn path(&self) -> PathBuf {
        locked(&self.db).0.path.clone()
    }

    /// Whether the index can be written: opened for writing, its schema
    /// this version's, and its file and folder writable, the folder
    /// probed with a file made and removed, as dasrust's Python probes one.
    pub fn writable(&self) -> Result<bool> {
        let guard = locked(&self.db);
        let conn = &guard.0;
        if conn.read_only || conn.refusal.is_some() || conn.conn.is_readonly(rusqlite::MAIN_DB)? {
            return Ok(false);
        }
        let folder = conn.path.parent().unwrap_or(Path::new("."));
        let nanos = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH))
            .map_or(0, |d| d.as_nanos());
        let probe = folder.join(format!(
            "._dasrust_write_test_{}_{nanos}",
            std::process::id()
        ));
        let made = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe);
        if made.is_ok() {
            let _ = std::fs::remove_file(&probe);
        }
        Ok(made.is_ok())
    }

    /// Close the index file; every view of the base then refuses its reads.
    pub fn close(&self) -> Result<()> {
        locked(&self.db).0.close()
    }

    /// A file row's stored path against the root, as `resolve_against_root`
    /// joins it; a spool of one file names it as given, as `Path` takes it.
    pub fn file_path(&self, stored: &str) -> PathBuf {
        match stored {
            _ if self.file.is_some() => crate::path::native(stored),
            "." => self.root.clone(),
            _ => self.root.join(stored).components().collect(),
        }
    }

    /// The stored paths of the sources whose scans gave no patches, sorted.
    pub fn unread_sources(&self) -> Result<Vec<String>> {
        self.with(|conn, _| {
            let mut stmt = conn.conn.prepare(
                "SELECT source_path FROM sources s WHERE COALESCE(source_format, '') = '' \
                 ORDER BY source_path",
            )?;
            let out = stmt.query_map([], |r| r.get::<_, String>(0))?;
            Ok(out.collect::<rusqlite::Result<_>>()?)
        })
    }

    /// The sources with rows the base does not show, sorted: each stored
    /// path, format and version.
    pub fn hidden_sources(&self) -> Result<Vec<(String, String, String)>> {
        let Some(shown) = self.shown.clause() else {
            return Ok(vec![]);
        };
        self.with(|conn, _| {
            let mut stmt = conn.conn.prepare(&format!(
                "SELECT source_path, source_format, COALESCE(format_version, '') FROM sources s \
                 WHERE COALESCE(source_format, '') != '' AND NOT ({shown}) ORDER BY source_path"
            ))?;
            let out = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            Ok(out.collect::<rusqlite::Result<_>>()?)
        })
    }

    pub fn read_only(&self) -> bool {
        locked(&self.db).0.read_only
    }

    /// The distinct texts an attr holds, for a pattern matched at the edge.
    pub fn distinct_texts(&self, name: &str) -> Result<Vec<String>> {
        self.snapshot(|conn, _, attrs, clause| {
            let shown = clause.as_deref().unwrap_or("TRUE");
            if name == "source_path" {
                let mut stmt = conn.prepare(&format!(
                    "SELECT DISTINCT {} FROM sources s WHERE {shown}",
                    crate::index::query::SOURCE_PATH
                ))?;
                let out = stmt.query_map([], |r| r.get::<_, String>(0))?;
                return Ok(out.collect::<rusqlite::Result<_>>()?);
            }
            let Some(m) = attrs.iter().find(|m| &*m.name == name && &*m.kind == "str") else {
                return Ok(vec![]);
            };
            let sql = match clause.is_none() && name != "data_id" {
                true => {
                    let col = crate::index::schema::quote(&m.column);
                    format!("SELECT DISTINCT {col} FROM attrs WHERE {col} IS NOT NULL")
                }
                false => {
                    let col = crate::index::query::attr_expr(m);
                    format!("SELECT DISTINCT {col} {FROM}WHERE {col} IS NOT NULL AND {shown}")
                }
            };
            let mut stmt = conn.prepare(&sql)?;
            let out = stmt.query_map([], |r| r.get::<_, String>(0))?;
            Ok(out.collect::<rusqlite::Result<_>>()?)
        })
    }

    /// The predicates and ids as SQL, `span` the index's `max_time_span`,
    /// over the rows shown where `hiding` is the SQL of those.
    fn lowered(
        &self,
        preds: &[Pred],
        ids: Option<&[i64]>,
        attrs: &[AttrMeta],
        span: i64,
        hiding: &Option<String>,
    ) -> Where {
        let mut cond = lower(preds, attrs, Some(span));
        cond.clauses.extend(hiding.clone());
        if let Some(ids) = ids {
            let json: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
            cond.clauses
                .push("p.patch_row IN (SELECT value FROM json_each(?))".into());
            cond.params.push(rusqlite::types::Value::Text(format!(
                "[{}]",
                json.join(",")
            )));
        }
        cond
    }
}

impl Base for Directory {
    fn meta(&self) -> Result<crate::catalog::view::Meta> {
        Ok(crate::catalog::view::Meta {
            attrs: (*self.attr_meta()?).clone(),
            coords: (*self.coord_meta()?).clone(),
        })
    }

    fn candidates(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<Relation> {
        let rel = self
            .with(|conn, meta| conn.snapshot(|span| self.fetched(conn, meta, span, preds, ids)))?;
        // SQL narrows; the evaluator decides
        let keep = mask(&rel, preds);
        Ok(rel.filter(&keep))
    }

    fn count(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<usize> {
        self.snapshot(|conn, span, attrs, hiding| {
            // the count kept counts every row
            if preds.is_empty() && ids.is_none() && hiding.is_none() {
                let sql = "SELECT patch_count FROM meta_data";
                let n: Option<i64> = conn.query_row(sql, [], |r| r.get(0))?;
                return Ok(n.unwrap_or(0).max(0) as usize);
            }
            let cond = self.lowered(preds, ids, attrs, span, hiding);
            let sql = format!("SELECT COUNT(p.patch_row) {FROM}WHERE {}", cond.sql());
            let params = rusqlite::params_from_iter(cond.params.iter());
            let n: i64 = conn.query_row(&sql, params, |r| r.get(0))?;
            Ok(n as usize)
        })
    }

    fn variants(&self) -> Result<Variants> {
        Ok(variants(&self.coord_meta()?))
    }

    fn by_time(&self, preds: &[Pred]) -> Result<Option<Vec<i64>>> {
        self.snapshot(|conn, span, attrs, hiding| {
            let cond = self.lowered(preds, None, attrs, span, hiding);
            let sql = format!("SELECT p.patch_row {FROM}WHERE {} {TIME_ORDER}", cond.sql());
            let mut stmt = conn.prepare(&sql)?;
            let ids =
                stmt.query_map(rusqlite::params_from_iter(cond.params.iter()), |r| r.get(0))?;
            Ok(Some(ids.collect::<rusqlite::Result<_>>()?))
        })
    }

    fn by_time_at(&self, at: usize) -> Result<Option<Option<i64>>> {
        self.with(|conn, meta| {
            conn.snapshot(|_| {
                // it walks every row
                if meta.hiding(conn, &self.shown)?.is_some() {
                    return Ok(None);
                }
                let c = &conn.conn;
                let one = |sql: &str, params: &[&dyn rusqlite::ToSql]| -> Result<i64> {
                    Ok(c.query_row(sql, params, |r| r.get(0))?)
                };
                let total = one("SELECT patch_count FROM meta_data", &[])?;
                let at = at as i64;
                if at >= total {
                    return Ok(Some(None));
                }
                let started =
                    total - one("SELECT count(*) FROM patches WHERE time_min IS NULL", &[])?;
                // the row at `at` in the index's own order (start, source,
                // row), walked from the nearer end, and its place among the
                // rows of its start
                let (start, place) = if at >= started {
                    (None, at - started)
                } else {
                    let (way, skip) = if at < started / 2 {
                        ("", at)
                    } else {
                        (" DESC", started - 1 - at)
                    };
                    let sql = format!(
                        "SELECT time_min, source_row, patch_row FROM patches \
                         WHERE time_min IS NOT NULL \
                         ORDER BY time_min{way}, source_row{way}, patch_row{way} LIMIT 1 OFFSET ?"
                    );
                    let row: (i64, i64, i64) =
                        c.query_row(&sql, [skip], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
                    let before = one(
                        "SELECT count(*) FROM patches WHERE time_min = ?1 \
                         AND (source_row < ?2 OR (source_row = ?2 AND patch_row < ?3))",
                        &[&row.0, &row.1, &row.2],
                    )?;
                    (Some(row.0), before)
                };
                // those rows in presentation order
                let sql = format!(
                    "SELECT p.patch_row {FROM}WHERE p.time_min IS ? \
                     ORDER BY s.ordinal, p.patch_row LIMIT 1 OFFSET ?"
                );
                let found = c.query_row(&sql, rusqlite::params![start, place], |r| r.get(0));
                Ok(Some(found.optional()?))
            })
        })
    }

    fn widest_steps(&self, name: &str) -> Result<Vec<Widest>> {
        self.with(|conn, meta| Ok(meta.widest(conn, name, &self.shown)?.to_vec()))
    }

    fn associated(&self) -> Result<Vec<Arc<str>>> {
        self.with(|conn, meta| Ok(meta.associated(conn, &self.shown)?.to_vec()))
    }

    fn default_order(&self) -> Option<Order> {
        // a file's patches present in the order its scan gives them
        match self.file {
            Some(_) => None,
            None => Some(Order::Coord("time".into(), true)),
        }
    }

    fn holds_runs(&self, name: &str) -> Result<bool> {
        // what it hides and what it reads, in one snapshot
        self.with(|conn, meta| conn.snapshot(|_| meta.runs(conn, &self.shown, name)))
    }

    fn revision(&self) -> Option<u64> {
        self.verified_revision()
    }
}

/// What a sort needs of an index's coordinate variants.
pub fn variants(coords: &[CoordMeta]) -> Variants {
    let mut kinds: Vec<(Arc<str>, Vec<&'static str>)> = vec![];
    for c in coords {
        let kind: &'static str = match &*c.kind {
            "num" => "num",
            "str" => "str",
            _ => "time",
        };
        match kinds.iter_mut().find(|(n, _)| *n == c.name) {
            Some((_, k)) if !k.contains(&kind) => k.push(kind),
            Some(_) => {}
            None => kinds.push((c.name.clone(), vec![kind])),
        }
    }
    let time_elsewhere = coords
        .iter()
        .any(|c| &*c.name == "time" && (&*c.kind != "time" || c.relative == Some(true)));
    Variants {
        kinds,
        time_elsewhere,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rebuilt_index_hands_out_no_patch_row_its_last_version_did() {
        let dir = crate::tempdir::Dir::new("base");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        drop(Directory::open(dir.path(), &path, false, &fresh).unwrap());
        let older = rusqlite::Connection::open(&path).unwrap();
        older
            .execute_batch(
                "INSERT INTO sources (source_row, base_uri, source_path) VALUES (1, '', 'a.h5'); \
                 INSERT INTO patches (patch_row, source_row, dims) VALUES (9, 1, 'time')",
            )
            .unwrap();
        older
            .execute(
                "UPDATE meta_data SET index_version = ?",
                [crate::index::schema::MIGRATES_FROM - 1],
            )
            .unwrap();
        drop(older);
        let rebuilt = Directory::open(dir.path(), &path, false, &fresh).unwrap();
        let next = rebuilt.read(crate::index::write::floor).unwrap();
        assert_eq!(next, 10);
    }

    #[test]
    fn what_a_query_hides_is_decided_in_its_snapshot() {
        use crate::catalog::view::Base;
        let dir = crate::tempdir::Dir::new("base");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let mut base = Directory::open(dir.path(), &path, false, &fresh).unwrap();
        base.shown = Shown::Formats(vec![("DASDAE".into(), "1".into())]);
        let made = "INSERT INTO sources (source_row, base_uri, source_path, source_format, \
                    format_version, native) VALUES (1, '', 'a.x', 'DASDAE', '1', 1), \
                    (2, '', 'b.x', 'DASDAE', '1', 1); \
                    INSERT INTO patches (patch_row, source_row, dims) VALUES (1, 1, 'time'), \
                    (2, 2, 'time')";
        base.write(|c| Ok(c.execute_batch(made)?)).unwrap();
        // each commit of another connection moves between two states: b
        // a kernel's alone (2 rows shown, none hidden), or b dascore's
        // reader's beside a kernel's source of two patches (3 shown); no
        // state shows 4
        let hide = "BEGIN IMMEDIATE; UPDATE sources SET native = 0 WHERE source_row = 2; \
                    INSERT INTO sources (source_row, base_uri, source_path, source_format, \
                    format_version, native) VALUES (3, '', 't.x', 'DASDAE', '1', 1); \
                    INSERT INTO patches (patch_row, source_row, dims) VALUES (3, 3, 'time'), \
                    (4, 3, 'time'); COMMIT";
        let show = "BEGIN IMMEDIATE; UPDATE sources SET native = 1 WHERE source_row = 2; \
                    DELETE FROM patches WHERE source_row = 3; DELETE FROM sources WHERE \
                    source_row = 3; COMMIT";
        let done = std::sync::atomic::AtomicBool::new(false);
        let seen = std::thread::scope(|scope| {
            scope.spawn(|| {
                let other = rusqlite::Connection::open(&path).unwrap();
                other
                    .busy_timeout(std::time::Duration::from_secs(30))
                    .unwrap();
                other.execute_batch("PRAGMA synchronous = OFF").unwrap();
                let pause = std::time::Duration::from_micros(150);
                for _ in 0..1000 {
                    other.execute_batch(hide).unwrap();
                    std::thread::sleep(pause);
                    other.execute_batch(show).unwrap();
                    std::thread::sleep(pause);
                }
                done.store(true, Ordering::Relaxed);
            });
            let mut seen = std::collections::BTreeSet::new();
            while !done.load(Ordering::Relaxed) {
                seen.insert(base.count(&[], None).unwrap());
                seen.insert(base.candidates(&[], None).unwrap().len());
                seen.insert(base.by_time(&[]).unwrap().map_or(0, |ids| ids.len()));
            }
            seen
        });
        assert!(seen.iter().all(|n| [2, 3].contains(n)), "{seen:?}");
    }

    /// An index in memory of `n` patches: starts drawn from few values, so
    /// many tie, some missing, each patch of its own source with a shuffled
    /// ordinal.
    fn directory(seed: u64, n: i64) -> Directory {
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let dir = Directory::open(Path::new("."), Path::new(":memory:"), false, &fresh).unwrap();
        let mut state = seed;
        let mut draw = |below: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as i64
        };
        dir.write(|conn| {
            for row in 1..=n {
                let start = (draw(4) != 0).then(|| draw(5));
                conn.execute(
                    "INSERT INTO sources (source_row, base_uri, source_path, ordinal) \
                     VALUES (?, '', ?, ?)",
                    rusqlite::params![row, row.to_string(), draw(3)],
                )?;
                conn.execute(
                    "INSERT INTO patches (patch_row, source_row, source_patch_key, dims, \
                     time_min) VALUES (?, ?, '', '', ?)",
                    rusqlite::params![row, row, start],
                )?;
            }
            Ok(())
        })
        .unwrap();
        dir
    }

    #[test]
    fn unread_sources_are_those_stating_no_format() {
        let dir = directory(7, 0);
        let rows = [
            (1, "b.txt", None),
            (2, "a.h5", Some("DASDAE")),
            (3, "a/c", Some("")),
        ];
        dir.write(|conn| {
            for (row, path, format) in rows {
                conn.execute(
                    "INSERT INTO sources (source_row, base_uri, source_path, source_format, \
                     ordinal) VALUES (?, '', ?, ?, 0)",
                    rusqlite::params![row, path, format],
                )?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(dir.unread_sources().unwrap(), ["a/c", "b.txt"]);
    }

    #[test]
    fn a_seek_by_position_finds_the_time_order() {
        for seed in 1..=10u64 {
            let dir = directory(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 40);
            let order = dir.by_time(&[]).unwrap().unwrap();
            let sought: Vec<i64> = (0..order.len())
                .map(|at| dir.by_time_at(at).unwrap().unwrap().unwrap())
                .collect();
            assert_eq!(sought, order, "seed {seed}");
            assert_eq!(dir.by_time_at(order.len()).unwrap(), Some(None));
        }
    }

    #[test]
    fn a_base_busy_on_another_thread_keeps_its_revision() {
        let dir = directory(7, 0);
        let before = dir.revision();
        let busy = locked(&dir.db);
        assert_eq!(dir.revision(), before);
        assert_eq!(dir.verified_revision(), None);
        drop(busy);
        dir.write(|_| Ok(())).unwrap();
        assert_eq!(dir.revision(), before + 1);
    }

    const FRESH: Fresh<'static> = Fresh {
        snap: "null",
        max_shift: 0.5,
    };

    #[test]
    fn a_commit_through_another_connection_moves_the_revision_once() {
        let dir = crate::tempdir::Dir::new("base");
        let path = dir.path().join("index.sqlite3");
        let base = Directory::open(dir.path(), &path, false, &FRESH).unwrap();
        let before = base.revision();
        assert_eq!(base.revision(), before);
        rusqlite::Connection::open(&path)
            .unwrap()
            .execute_batch("UPDATE meta_data SET max_time_span = 5")
            .unwrap();
        assert_eq!(base.revision(), before + 1);
        assert_eq!(base.revision(), before + 1);
    }

    #[test]
    fn a_detached_base_stands_done() {
        let opened = directory(7, 0);
        assert_eq!(opened.standing(), Standing::default());
        let detached = Directory::detached(Path::new("."), &FRESH, true, false).unwrap();
        let done = Standing {
            initial_done: true,
            reset: false,
            ..Standing::default()
        };
        assert_eq!(detached.standing(), done);
        let reset = Standing {
            initial_done: false,
            reset: true,
            ..Standing::default()
        };
        detached.set_standing(reset);
        assert_eq!(detached.standing(), reset);
    }

    #[test]
    fn rows_asked_for_by_id_are_those_rows() {
        let dir = directory(7, 4);
        assert_eq!(dir.count(&[], Some(&[2, 4])).unwrap(), 2);
        let rel = dir.candidates(&[], Some(&[3])).unwrap();
        assert_eq!(rel.rows.patch_row.values().to_vec(), [3]);
        assert_eq!(dir.count(&[], Some(&[])).unwrap(), 0);
    }

    #[test]
    fn the_attr_columns_are_the_index_attr_meta() {
        let dir = directory(7, 0);
        assert!(dir.attr_meta().unwrap().is_empty());
        dir.write(|c| {
            Ok(c.execute_batch(
                "ALTER TABLE attrs ADD COLUMN gauge__num REAL; \
                 INSERT INTO attr_meta VALUES ('gauge', 'num', 'gauge__num', 'm', 0)",
            )?)
        })
        .unwrap();
        let want = AttrMeta {
            name: "gauge".into(),
            kind: "num".into(),
            column: "gauge__num".into(),
            units: Some("m".into()),
        };
        assert_eq!(*dir.attr_meta().unwrap(), std::slice::from_ref(&want));
        assert_eq!(dir.meta().unwrap().attrs, [want]);
    }

    #[test]
    fn tables_dropped_under_an_open_index_are_refused() {
        let dir = directory(7, 1);
        assert!(!dir.holds_runs("time").unwrap());
        dir.write(|c| {
            Ok(c.execute_batch(
                "DROP TABLE patch_coords; DROP TABLE coord_runs; DROP TABLE coord_variants; \
                 DROP TABLE coord_defs; ALTER TABLE sources RENAME TO gone",
            )?)
        })
        .unwrap();
        let message = |e: crate::error::Error| (e.kind, e.message());
        let gone = |table: &str| (Kind::InvalidIndex, format!("no such table: {table}"));
        assert_eq!(
            message(dir.holds_runs("time").unwrap_err()),
            gone("coord_defs")
        );
        assert_eq!(message(dir.unread_sources().unwrap_err()), gone("sources"));
        assert_eq!(
            message(dir.coord_meta().unwrap_err()),
            gone("coord_variants")
        );
        assert_eq!(
            message(dir.widest_steps("time").unwrap_err()),
            gone("coord_defs")
        );
    }
}
