//! The index metadata the read path consults, cached until what the
//! connection reads may differ: its write count, its changes, and the
//! file's `data_version`, which another connection's commit moves. A base
//! that shows some rows only (`Shown`) reads it of those rows, where some
//! row is hidden; the tables it reads otherwise hold every row's.

use std::sync::Arc;

use crate::catalog::view::{AttrMeta, CoordMeta, Widest};
use crate::error::Result;
use crate::index::base::Shown;
use crate::index::conn::Conn;
use crate::index::schema::quote;

#[derive(Default)]
pub struct Meta {
    state: Option<(u64, u64, i64)>,
    attrs: Option<Arc<Vec<AttrMeta>>>,
    coords: Option<Arc<Vec<CoordMeta>>>,
    riders: Option<bool>,
    widest: std::collections::HashMap<Arc<str>, Arc<Vec<Widest>>>,
    associated: Option<Arc<Vec<Arc<str>>>>,
    /// The rows shown when it was read, and whether some row is hidden.
    shown: Shown,
    hidden: Option<bool>,
    runs: std::collections::HashMap<Arc<str>, bool>,
}

/// The joins from a link to its patch's source.
const LINKED: &str = "JOIN patches p ON p.patch_row = pc.patch_row \
                      JOIN sources s ON s.source_row = p.source_row";

fn text(row: &rusqlite::Row<'_>, i: usize) -> rusqlite::Result<Option<Arc<str>>> {
    Ok(row.get::<_, Option<String>>(i)?.map(Arc::from))
}

impl Meta {
    /// Drop every entry unless the connection reads what it read then, of
    /// the same rows.
    pub fn refresh(&mut self, conn: &Conn, shown: &Shown) -> Result<()> {
        let state = conn.state()?;
        if self.state != Some(state) || self.shown != *shown {
            *self = Meta {
                state: Some(state),
                shown: shown.clone(),
                ..Meta::default()
            };
        }
        Ok(())
    }

    /// The rows shown, as SQL over `sources s`, where some row is hidden.
    pub fn hiding(&mut self, conn: &Conn, shown: &Shown) -> Result<Option<String>> {
        self.refresh(conn, shown)?;
        let hidden = match self.hidden {
            Some(hidden) => hidden,
            None => *self.hidden.insert(shown.hides(&conn.conn)?),
        };
        Ok(shown.clause().filter(|_| hidden))
    }

    /// The `attr_meta` rows, in table order; to a base of some formats
    /// hiding a row, those a row shown holds a value of.
    pub fn attrs(&mut self, conn: &Conn, shown: &Shown) -> Result<Arc<Vec<AttrMeta>>> {
        self.refresh(conn, shown)?;
        if let Some(out) = &self.attrs {
            return Ok(out.clone());
        }
        let hiding = self.hiding(conn, shown)?;
        let mut stmt = conn.conn.prepare(
            "SELECT attr_name, value_kind, column_name, units FROM attr_meta ORDER BY rowid",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(AttrMeta {
                name: text(r, 0)?.unwrap_or_else(|| "".into()),
                kind: text(r, 1)?.unwrap_or_else(|| "".into()),
                column: text(r, 2)?.unwrap_or_else(|| "".into()),
                units: text(r, 3)?,
            })
        })?;
        let mut out = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        if let Some(shown) = hiding.filter(|_| !out.is_empty()) {
            let held: Vec<String> = (out.iter())
                .map(|m| format!("max(a.{} IS NOT NULL)", quote(&m.column)))
                .collect();
            let sql = format!(
                "SELECT {} FROM attrs a JOIN patches p ON p.patch_row = a.patch_row \
                 JOIN sources s ON s.source_row = p.source_row WHERE {shown}",
                held.join(", ")
            );
            let kept: Vec<bool> = conn.conn.query_row(&sql, [], |r| {
                (0..out.len())
                    .map(|i| Ok(r.get::<_, Option<bool>>(i)?.unwrap_or(false)))
                    .collect()
            })?;
            let mut kept = kept.into_iter();
            out.retain(|_| kept.next().unwrap_or(false));
        }
        Ok(self.attrs.insert(Arc::new(out)).clone())
    }

    /// The coordinate variants, ordered so a name's kinds sort in a fixed
    /// order (name, kind, units, relativity); where some row is hidden, those
    /// of the rows shown.
    pub fn coords(&mut self, conn: &Conn, shown: &Shown) -> Result<Arc<Vec<CoordMeta>>> {
        self.refresh(conn, shown)?;
        if let Some(out) = &self.coords {
            return Ok(out.clone());
        }
        let sql = match self.hiding(conn, shown)? {
            None => "SELECT coord_name, value_kind, units, is_relative, dtype FROM coord_variants \
                     ORDER BY 1, 2, 3, 4"
                .to_string(),
            Some(shown) => format!(
                "SELECT DISTINCT pc.coord_name, cd.value_kind, cd.units, cd.is_relative, \
                 pc.dtype FROM patch_coords pc JOIN coord_defs cd ON cd.coord_row = pc.coord_row \
                 {LINKED} WHERE {shown} ORDER BY 1, 2, 3, 4"
            ),
        };
        let mut stmt = conn.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok(CoordMeta {
                name: text(r, 0)?.unwrap_or_else(|| "".into()),
                kind: text(r, 1)?.unwrap_or_else(|| "".into()),
                units: text(r, 2)?,
                relative: r.get::<_, Option<i64>>(3)?.map(|x| x != 0),
                dtype: text(r, 4)?,
            })
        })?;
        let out = Arc::new(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        Ok(self.coords.insert(out).clone())
    }

    /// Whether some patch holds a coordinate on a dimension not its own
    /// (`associated_coord_names` is not empty).
    pub fn riders(&mut self, conn: &Conn, shown: &Shown) -> Result<bool> {
        self.refresh(conn, shown)?;
        if let Some(out) = self.riders {
            return Ok(out);
        }
        // `+` keeps SQLite scanning the table rather than the name index
        let sql = match self.hiding(conn, shown)? {
            None => "SELECT EXISTS (SELECT 1 FROM patch_coords WHERE +coord_dims != coord_name)"
                .to_string(),
            Some(shown) => format!(
                "SELECT EXISTS (SELECT 1 FROM patch_coords pc {LINKED} \
                 WHERE +pc.coord_dims != pc.coord_name AND {shown})"
            ),
        };
        let out = conn.conn.query_row(&sql, [], |r| r.get::<_, bool>(0))?;
        Ok(*self.riders.insert(out))
    }

    /// The largest step a coordinate's definitions state in each unit
    /// (`widest_steps`), read once per state: `len` asks on every
    /// selection.
    pub fn widest(&mut self, conn: &Conn, name: &str, shown: &Shown) -> Result<Arc<Vec<Widest>>> {
        self.refresh(conn, shown)?;
        if let Some(out) = self.widest.get(name) {
            return Ok(out.clone());
        }
        let linked = match self.hiding(conn, shown)? {
            None => "SELECT coord_row FROM patch_coords WHERE coord_name = ?".to_string(),
            Some(shown) => format!(
                "SELECT pc.coord_row FROM patch_coords pc {LINKED} \
                 WHERE pc.coord_name = ? AND {shown}"
            ),
        };
        let mut stmt = conn.conn.prepare_cached(&format!(
            "SELECT units, MAX(ABS(step_float)), MAX(ABS(step_int)) FROM coord_defs \
             WHERE coord_row IN ({linked}) GROUP BY units"
        ))?;
        let rows = stmt.query_map([name], |r| Ok((text(r, 0)?, r.get(1)?, r.get(2)?)))?;
        let out = Arc::new(rows.collect::<rusqlite::Result<Vec<Widest>>>()?);
        self.widest.insert(Arc::from(name), out.clone());
        Ok(out)
    }

    /// Whether some patch shown holds a coordinate in several runs, read
    /// once per state: positions ask on every selection of a range.
    pub fn runs(&mut self, conn: &Conn, shown: &Shown, name: &str) -> Result<bool> {
        self.refresh(conn, shown)?;
        if let Some(out) = self.runs.get(name) {
            return Ok(*out);
        }
        // the definitions of several runs, seldom any, are read first
        let sql = match self.hiding(conn, shown)? {
            None => "SELECT EXISTS (SELECT 1 FROM coord_defs WHERE run_count > 1 \
                     AND coord_row IN (SELECT coord_row FROM patch_coords WHERE coord_name = ?))"
                .to_string(),
            Some(shown) => format!(
                "SELECT EXISTS (SELECT 1 FROM coord_defs cd \
                 JOIN patch_coords pc ON pc.coord_row = cd.coord_row {LINKED} \
                 WHERE cd.run_count > 1 AND pc.coord_name = ? AND {shown})"
            ),
        };
        let mut stmt = conn.conn.prepare_cached(&sql)?;
        let out = stmt.query_row([name], |r| r.get::<_, bool>(0))?;
        self.runs.insert(Arc::from(name), out);
        Ok(out)
    }

    /// The coordinates some patch holds on a dimension not its own
    /// (`associated_coord_names`).
    pub fn associated(&mut self, conn: &Conn, shown: &Shown) -> Result<Arc<Vec<Arc<str>>>> {
        self.refresh(conn, shown)?;
        if let Some(out) = &self.associated {
            return Ok(out.clone());
        }
        // `+` keeps SQLite scanning the table rather than the name index
        let sql = match self.hiding(conn, shown)? {
            None => "SELECT DISTINCT +coord_name FROM patch_coords WHERE coord_dims != coord_name"
                .to_string(),
            Some(shown) => format!(
                "SELECT DISTINCT +pc.coord_name FROM patch_coords pc {LINKED} \
                 WHERE pc.coord_dims != pc.coord_name AND {shown}"
            ),
        };
        let mut stmt = conn.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| Ok(text(r, 0)?.unwrap_or_else(|| "".into())))?;
        let out = Arc::new(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        Ok(self.associated.insert(out).clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::conn::Fresh;

    fn names(attrs: &[AttrMeta]) -> Vec<&str> {
        attrs.iter().map(|m| &*m.name).collect()
    }

    #[test]
    fn the_attrs_are_read_again_after_any_write_to_the_file() {
        let dir = crate::tempdir::Dir::new("meta");
        let path = dir.path().join("index.sqlite3");
        let fresh = Fresh {
            snap: "null",
            max_shift: 0.5,
        };
        let mut conn = Conn::open(&path, false, &fresh).unwrap();
        let mut meta = Meta::default();
        assert!(meta.attrs(&conn, &Shown::All).unwrap().is_empty());
        let add = |c: &rusqlite::Connection, name: &str| {
            let sql = "INSERT INTO attr_meta VALUES (?, 'num', ?, 'm', 0)";
            c.execute(sql, [name, &format!("{name}__num")]).map(|_| ())
        };
        conn.transaction(|c| Ok(add(c, "a")?)).unwrap();
        let attrs = meta.attrs(&conn, &Shown::All).unwrap();
        assert_eq!(names(&attrs), ["a"]);
        assert_eq!(attrs[0].units.as_deref(), Some("m"));
        // another connection's commit
        add(&rusqlite::Connection::open(&path).unwrap(), "b").unwrap();
        assert_eq!(names(&meta.attrs(&conn, &Shown::All).unwrap()), ["a", "b"]);
    }
}
