//! A directory's index as a view's base: candidates by SQL, re-judged by
//! the one evaluator, presented by time.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::catalog::order::{Order, Variants};
use crate::catalog::pred::{Pred, mask};
use crate::catalog::view::Base;
use crate::index::conn::{Conn, Fresh, Metadata};
use crate::index::error::Result;
use crate::index::fetch::fetch;
use crate::index::meta::{AttrMeta, CoordMeta, Meta};
use crate::index::query::{FROM, Where, lower};
use crate::relation::Relation;

/// An open index and its cached metadata.
pub struct Directory {
    pub root: PathBuf,
    db: Mutex<(Conn, Meta)>,
}

impl Directory {
    /// Open the index at `path`, of the directory `root`.
    pub fn open(root: &Path, path: &Path, read_only: bool, fresh: &Fresh<'_>) -> Result<Directory> {
        let conn = Conn::open(path, read_only, fresh)?;
        Ok(Directory {
            root: root.to_path_buf(),
            db: Mutex::new((conn, Meta::default())),
        })
    }

    fn with<T>(&self, f: impl FnOnce(&Conn, &mut Meta) -> Result<T>) -> Result<T> {
        let mut guard = self.db.lock().unwrap_or_else(|e| e.into_inner());
        let (conn, meta) = &mut *guard;
        f(conn, meta)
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

    fn default_order(&self) -> Option<Order> {
        Some(Order::Coord("time".into(), true))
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
