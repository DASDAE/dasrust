//! A directory's index as a view's base: candidates by SQL, re-judged by
//! the one evaluator, presented by time.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::catalog::order::{Order, Variants};
use crate::catalog::pred::{Pred, mask};
use crate::catalog::view::Base;
use crate::error::{Error, Kind, Result};
use crate::index::conn::{Conn, Fresh, Metadata};
use crate::index::fetch::fetch;
use crate::index::meta::{AttrMeta, CoordMeta, Meta};
use crate::index::query::{FROM, Where, lower};
use crate::pool::locked;
use crate::relation::Relation;

/// Where a directory's index stands against the files: whether its first
/// update finished under the decode it is opened with, and whether it was
/// rebuilt or cleared, so it must be walked whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub initial_done: bool,
    pub reset: bool,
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
    /// Moved by every write, so views know their rows may be out of date.
    revision: AtomicU64,
}

impl Directory {
    /// Open the index at `path`, of the directory `root`. An index of an
    /// older schema is a cache to rebuild: deleted, made again and marked
    /// cleared, unless it is read-only.
    pub fn open(root: &Path, path: &Path, read_only: bool, fresh: &Fresh<'_>) -> Result<Directory> {
        let conn = match Conn::open(path, read_only, fresh) {
            Err(e) if e.kind == Kind::InvalidIndexVersion && !read_only => {
                std::fs::remove_file(path).map_err(|e| {
                    Error::text(Kind::InvalidIndex, format!("{}: {e}", path.display()))
                })?;
                let mut conn = Conn::open(path, read_only, fresh)?;
                conn.transaction(crate::index::write::clear)?;
                conn
            }
            other => other?,
        };
        Ok(Directory {
            root: root.to_path_buf(),
            db: Mutex::new((conn, Meta::default())),
            decode: (fresh.snap.to_string(), fresh.max_shift),
            standing: Mutex::new(Standing::default()),
            file: None,
            syncing: Mutex::new(()),
            revision: AtomicU64::new(0),
        })
    }

    fn with<T>(&self, f: impl FnOnce(&Conn, &mut Meta) -> Result<T>) -> Result<T> {
        let mut guard = locked(&self.db);
        let (conn, meta) = &mut *guard;
        f(conn, meta)
    }

    /// Read through the connection.
    pub fn read<T>(&self, f: impl FnOnce(&rusqlite::Connection) -> Result<T>) -> Result<T> {
        self.with(|conn, _| f(&conn.conn))
    }

    /// Run `f` in one write transaction.
    pub fn write<T>(&self, f: impl FnOnce(&rusqlite::Connection) -> Result<T>) -> Result<T> {
        let mut guard = locked(&self.db);
        self.revision.fetch_add(1, Ordering::Relaxed);
        guard.0.transaction(f)
    }

    /// How many writes the index has had through this base.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Relaxed)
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

    pub fn attr_meta(&self) -> Result<Arc<Vec<AttrMeta>>> {
        self.with(|conn, meta| meta.attrs(conn))
    }

    pub fn coord_meta(&self) -> Result<Arc<Vec<CoordMeta>>> {
        self.with(|conn, meta| meta.coords(conn))
    }

    pub fn path(&self) -> PathBuf {
        self.with(|conn, _| Ok(conn.path.clone()))
            .expect("the path is always there")
    }

    pub fn read_only(&self) -> bool {
        self.with(|conn, _| Ok(conn.read_only)).unwrap_or(false)
    }

    /// The distinct texts an attr holds, for a pattern matched at the edge.
    pub fn distinct_texts(&self, name: &str) -> Result<Vec<String>> {
        let attrs = self.attr_meta()?;
        self.with(|conn, _| {
            if name == "source_path" {
                let mut stmt = conn.conn.prepare(&format!(
                    "SELECT DISTINCT {} FROM sources s",
                    crate::index::query::SOURCE_PATH
                ))?;
                let out = stmt.query_map([], |r| r.get::<_, String>(0))?;
                return Ok(out.collect::<rusqlite::Result<_>>()?);
            }
            let Some(m) = attrs.iter().find(|m| &*m.name == name && &*m.kind == "str") else {
                return Ok(vec![]);
            };
            let sql = format!(
                "SELECT DISTINCT {col} FROM attrs WHERE {col} IS NOT NULL",
                col = crate::index::schema::quote(&m.column)
            );
            let mut stmt = conn.conn.prepare(&sql)?;
            let out = stmt.query_map([], |r| r.get::<_, String>(0))?;
            Ok(out.collect::<rusqlite::Result<_>>()?)
        })
    }

    fn lowered(&self, preds: &[Pred], ids: Option<&[i64]>, attrs: &[AttrMeta]) -> Where {
        let mut cond = lower(preds, attrs);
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
        let attrs = self.attr_meta()?;
        let cond = self.lowered(preds, ids, &attrs);
        let rel = self.with(|conn, _| fetch(conn, &cond, &attrs))?;
        // SQL narrows; the evaluator decides
        let keep = mask(&rel, preds);
        Ok(rel.filter(&keep))
    }

    fn count(&self, preds: &[Pred], ids: Option<&[i64]>) -> Result<usize> {
        if preds.is_empty() && ids.is_none() {
            return Ok(self.metadata()?.patch_count.max(0) as usize);
        }
        let attrs = self.attr_meta()?;
        let cond = self.lowered(preds, ids, &attrs);
        if !cond.exact {
            return Ok(self.candidates(preds, ids)?.len());
        }
        let sql = format!("SELECT COUNT(p.patch_row) {FROM}WHERE {}", cond.sql());
        self.with(|conn, _| {
            let n: i64 =
                conn.conn
                    .query_row(&sql, rusqlite::params_from_iter(cond.params.iter()), |r| {
                        r.get(0)
                    })?;
            Ok(n as usize)
        })
    }

    fn variants(&self) -> Result<Variants> {
        Ok(variants(&self.coord_meta()?))
    }

    fn nth_by_time(&self, preds: &[Pred], position: usize) -> Result<Option<Option<i64>>> {
        let attrs = self.attr_meta()?;
        let cond = self.lowered(preds, None, &attrs);
        if !cond.exact {
            return Ok(None);
        }
        // each candidate's place by the patches table's copy of its time
        // envelope: absolute times by their start, the rest after; read in
        // one transaction, so a writer elsewhere moves no row between reads
        let sql = format!("SELECT p.patch_row, p.time_min {FROM}WHERE {}", cond.sql());
        let ties = "SELECT s.ordinal, p.patch_row FROM patches p JOIN sources s \
                    ON s.source_row = p.source_row \
                    WHERE p.patch_row IN (SELECT value FROM json_each(?))";
        self.read(|conn| {
            let tx = conn.unchecked_transaction()?;
            let mut keys: Vec<((bool, i64), i64)> = vec![];
            {
                let mut stmt = tx.prepare(&sql)?;
                let mut rows = stmt.query(rusqlite::params_from_iter(cond.params.iter()))?;
                while let Some(row) = rows.next()? {
                    let start: Option<i64> = row.get(1)?;
                    keys.push(((start.is_none(), start.unwrap_or(0)), row.get(0)?));
                }
            }
            if position >= keys.len() {
                return Ok(Some(None));
            }
            let (_, &mut (at, _), _) = keys.select_nth_unstable_by_key(position, |k| k.0);
            let before = keys.iter().filter(|k| k.0 < at).count();
            let tied: Vec<i64> = keys.iter().filter(|k| k.0 == at).map(|k| k.1).collect();
            if let [one] = tied[..] {
                return Ok(Some(Some(one)));
            }
            // ties by the source's ordinal, then the row's id
            let json: Vec<String> = tied.iter().map(|x| x.to_string()).collect();
            let mut stmt = tx.prepare(ties)?;
            let found = stmt.query_map([format!("[{}]", json.join(","))], |r| {
                Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, i64>(1)?))
            })?;
            let mut ranked: Vec<(Option<i64>, i64)> = found.collect::<rusqlite::Result<_>>()?;
            ranked.sort_unstable();
            Ok(ranked.get(position - before).map(|r| Some(r.1)))
        })
    }

    fn default_order(&self) -> Option<Order> {
        // a file's patches present in the order its scan gives them
        match self.file {
            Some(_) => None,
            None => Some(Order::Coord("time".into(), true)),
        }
    }

    fn holds_runs(&self) -> Result<bool> {
        self.with(|conn, _| {
            let n: i64 = conn.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM coord_defs WHERE run_count > 1)",
                [],
                |r| r.get(0),
            )?;
            Ok(n != 0)
        })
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
