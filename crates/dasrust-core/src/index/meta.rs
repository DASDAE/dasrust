//! The index metadata the read path consults, cached until what the
//! connection reads may differ: its write count, its changes, and the
//! file's `data_version`, which another connection's commit moves.

use std::sync::Arc;

use crate::catalog::view::{AttrMeta, CoordMeta, Widest};
use crate::error::Result;
use crate::index::conn::Conn;

#[derive(Default)]
pub struct Meta {
    state: Option<(u64, u64, i64)>,
    attrs: Option<Arc<Vec<AttrMeta>>>,
    coords: Option<Arc<Vec<CoordMeta>>>,
    riders: Option<bool>,
    widest: std::collections::HashMap<Arc<str>, Arc<Vec<Widest>>>,
    associated: Option<Arc<Vec<Arc<str>>>>,
    runs: std::collections::HashMap<Arc<str>, bool>,
}

fn text(row: &rusqlite::Row<'_>, i: usize) -> rusqlite::Result<Option<Arc<str>>> {
    Ok(row.get::<_, Option<String>>(i)?.map(Arc::from))
}

impl Meta {
    /// Drop every entry unless the connection reads what it read then.
    pub fn refresh(&mut self, conn: &Conn) -> Result<()> {
        let state = conn.state()?;
        if self.state != Some(state) {
            *self = Meta {
                state: Some(state),
                ..Meta::default()
            };
        }
        Ok(())
    }

    /// The `attr_meta` rows, in table order.
    pub fn attrs(&mut self, conn: &Conn) -> Result<Arc<Vec<AttrMeta>>> {
        self.refresh(conn)?;
        if let Some(out) = &self.attrs {
            return Ok(out.clone());
        }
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
        let out = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(self.attrs.insert(Arc::new(out)).clone())
    }

    /// The coordinate variants, ordered so a name's kinds sort in a fixed
    /// order (name, kind, units, relativity).
    pub fn coords(&mut self, conn: &Conn) -> Result<Arc<Vec<CoordMeta>>> {
        self.refresh(conn)?;
        if let Some(out) = &self.coords {
            return Ok(out.clone());
        }
        let mut stmt = conn.conn.prepare(
            "SELECT coord_name, value_kind, units, is_relative, dtype FROM coord_variants \
             ORDER BY 1, 2, 3, 4",
        )?;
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
    pub fn riders(&mut self, conn: &Conn) -> Result<bool> {
        self.refresh(conn)?;
        if let Some(out) = self.riders {
            return Ok(out);
        }
        // `+` keeps SQLite scanning the table rather than the name index
        let sql = "SELECT EXISTS (SELECT 1 FROM patch_coords WHERE +coord_dims != coord_name)";
        let out = conn.conn.query_row(sql, [], |r| r.get::<_, bool>(0))?;
        Ok(*self.riders.insert(out))
    }

    /// The largest step a coordinate's definitions state in each unit
    /// (`widest_steps`), read once per state: `len` asks on every
    /// selection.
    pub fn widest(&mut self, conn: &Conn, name: &str) -> Result<Arc<Vec<Widest>>> {
        self.refresh(conn)?;
        if let Some(out) = self.widest.get(name) {
            return Ok(out.clone());
        }
        let mut stmt = conn.conn.prepare_cached(
            "SELECT units, MAX(ABS(step_float)), MAX(ABS(step_int)) FROM coord_defs \
             WHERE coord_row IN (SELECT coord_row FROM patch_coords WHERE coord_name = ?) \
             GROUP BY units",
        )?;
        let rows = stmt.query_map([name], |r| Ok((text(r, 0)?, r.get(1)?, r.get(2)?)))?;
        let out = Arc::new(rows.collect::<rusqlite::Result<Vec<Widest>>>()?);
        self.widest.insert(Arc::from(name), out.clone());
        Ok(out)
    }

    /// Whether some patch holds a coordinate in several runs, read
    /// once per state: positions ask on every selection of a range.
    pub fn runs(&mut self, conn: &Conn, name: &str) -> Result<bool> {
        self.refresh(conn)?;
        if let Some(out) = self.runs.get(name) {
            return Ok(*out);
        }
        // the definitions of several runs, seldom any, are read first
        let mut stmt = conn.conn.prepare_cached(
            "SELECT EXISTS (SELECT 1 FROM coord_defs WHERE run_count > 1 \
             AND coord_row IN (SELECT coord_row FROM patch_coords WHERE coord_name = ?))",
        )?;
        let out = stmt.query_row([name], |r| r.get::<_, bool>(0))?;
        self.runs.insert(Arc::from(name), out);
        Ok(out)
    }

    /// The coordinates some patch holds on a dimension not its own
    /// (`associated_coord_names`).
    pub fn associated(&mut self, conn: &Conn) -> Result<Arc<Vec<Arc<str>>>> {
        self.refresh(conn)?;
        if let Some(out) = &self.associated {
            return Ok(out.clone());
        }
        // `+` keeps SQLite scanning the table rather than the name index
        let mut stmt = conn.conn.prepare(
            "SELECT DISTINCT +coord_name FROM patch_coords WHERE coord_dims != coord_name",
        )?;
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
        assert!(meta.attrs(&conn).unwrap().is_empty());
        let add = |c: &rusqlite::Connection, name: &str| {
            let sql = "INSERT INTO attr_meta VALUES (?, 'num', ?, 'm')";
            c.execute(sql, [name, &format!("{name}__num")]).map(|_| ())
        };
        conn.transaction(|c| Ok(add(c, "a")?)).unwrap();
        let attrs = meta.attrs(&conn).unwrap();
        assert_eq!(names(&attrs), ["a"]);
        assert_eq!(attrs[0].units.as_deref(), Some("m"));
        // another connection's commit
        add(&rusqlite::Connection::open(&path).unwrap(), "b").unwrap();
        assert_eq!(names(&meta.attrs(&conn).unwrap()), ["a", "b"]);
    }
}
