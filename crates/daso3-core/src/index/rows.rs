//! A directory's index as the rows lazy arrays' members are: what each
//! row states of its stored array, read for many rows in one query.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::Result;
use crate::index::base::Directory;
use crate::index::query::SOURCE_PATH;
use crate::index::schema::quote;
use crate::lazy::rows::{Row, RowIndex};
use crate::lazy::source::{Layout, Stat};

/// The query of rows, the attr column of their ids given (`NULL` for none),
/// and how they are named: one row by its number, many by a JSON list.
fn query(id: &str, one: bool) -> String {
    let joined = match id {
        "NULL" => "",
        _ => "LEFT JOIN attrs a ON a.patch_row = p.patch_row ",
    };
    let named = match one {
        true => "p.patch_row = ?",
        false => "p.patch_row IN (SELECT value FROM json_each(?))",
    };
    format!(
        "SELECT p.patch_row, {SOURCE_PATH}, s.source_format, s.format_version, s.mtime_ns, \
         s.size_bytes, p.source_patch_key, p.dims, p.data_size, p.data_offsets, \
         p.data_chunk_rows, {id} \
         FROM patches p JOIN sources s ON s.source_row = p.source_row {joined}WHERE {named}"
    )
}

/// The queries a fill makes, which read no id: of one row, and of many.
static UNNAMED: std::sync::LazyLock<[String; 2]> =
    std::sync::LazyLock::new(|| [query("NULL", true), query("NULL", false)]);

impl RowIndex for Directory {
    fn rows(&self, rows: &[i64], ids: bool) -> Result<Vec<Option<Row>>> {
        let one = rows.len() == 1;
        let named;
        let sql = match ids {
            false => &UNNAMED[!one as usize],
            true => {
                let attrs = self.attr_meta()?;
                let id = attrs
                    .iter()
                    .find(|m| &*m.name == "data_id" && &*m.kind == "str")
                    .map_or("NULL".into(), |m| format!("a.{}", quote(&m.column)));
                named = query(&id, one);
                &named
            }
        };
        let param = match one {
            true => rusqlite::types::Value::Integer(rows[0]),
            false => {
                let listed: Vec<String> = rows.iter().map(i64::to_string).collect();
                rusqlite::types::Value::Text(format!("[{}]", listed.join(",")))
            }
        };
        let mut found: HashMap<i64, Row> = HashMap::with_capacity(rows.len());
        self.read(|conn| {
            let mut stmt = conn.prepare_cached(sql)?;
            let mut out = stmt.query([param])?;
            let text = |r: &rusqlite::Row<'_>, i: usize| -> rusqlite::Result<Arc<str>> {
                Ok(Arc::from(
                    r.get::<_, Option<String>>(i)?.unwrap_or_default(),
                ))
            };
            while let Some(r) = out.next()? {
                let offsets: Option<String> = r.get(9)?;
                let offsets: Vec<i64> = (offsets.unwrap_or_default().split_whitespace())
                    .map_while(|x| x.parse().ok())
                    .collect();
                let layout = (!offsets.is_empty()).then(|| Layout {
                    offsets,
                    chunk_rows: r.get::<_, Option<i64>>(10).ok().flatten().unwrap_or(0),
                });
                let stat = match (r.get::<_, Option<i64>>(4)?, r.get::<_, Option<i64>>(5)?) {
                    (Some(mtime_ns), Some(size)) if layout.is_some() => Some(Stat {
                        mtime_ns,
                        size: size as u64,
                    }),
                    _ => None,
                };
                let dims: Option<String> = r.get(7)?;
                let stored: Arc<str> = text(r, 1)?;
                let row = Row {
                    path: Arc::from(self.file_path(&stored).to_string_lossy().as_ref()),
                    format: text(r, 2)?,
                    version: text(r, 3)?,
                    key: text(r, 6)?,
                    origin_id: text(r, 11)?,
                    layout,
                    stat,
                    ndim: dims
                        .unwrap_or_default()
                        .split(',')
                        .filter(|d| !d.is_empty())
                        .count(),
                    samples: r.get(8)?,
                };
                found.insert(r.get(0)?, row);
            }
            Ok(())
        })?;
        Ok(rows.iter().map(|r| found.get(r).cloned()).collect())
    }

    fn name(&self) -> String {
        self.path().display().to_string()
    }
}
