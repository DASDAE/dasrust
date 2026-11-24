//! Stored arrays left in an index: each member keeps only the index row it
//! reads, and a fill asks the index for the rows its window touches, all
//! in one query.

use std::sync::Arc;

use super::columns::{Coded, Ints};
use super::source::{Layout, OnChange, Stat, Stored};
use crate::coords::numeric::CoordDType;
use crate::error::{Error, Kind, Result};

/// What an index row states of its stored array.
#[derive(Clone, Debug)]
pub struct Row {
    pub path: Arc<str>,
    pub format: Arc<str>,
    pub version: Arc<str>,
    pub key: Arc<str>,
    pub origin_id: Arc<str>,
    pub layout: Option<Layout>,
    pub stat: Option<Stat>,
    /// The array's dimensions, and its samples where the row states them.
    pub ndim: usize,
    pub samples: Option<i64>,
}

/// An index a lazy array's members are rows of.
pub trait RowIndex: Send + Sync {
    /// What each of these rows states, in their order, their origin ids
    /// where `ids`; None for a row the index no longer holds.
    fn rows(&self, rows: &[i64], ids: bool) -> Result<Vec<Option<Row>>>;
    /// The index, as an error names it.
    fn name(&self) -> String;
}

/// Stored arrays as rows of an index, a row each.
pub struct Rows {
    pub index: Arc<dyn RowIndex>,
    pub len: usize,
    /// The index row each source is.
    pub row: Ints,
    /// The dtype each stored array is held in.
    pub dtype: Coded<CoordDType>,
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rows")
            .field("index", &self.index.name())
            .field("row", &self.row)
            .finish()
    }
}

impl Rows {
    /// The stored arrays of sources `codes`, each `samples[i]` samples of
    /// `ndim` dimensions, as their rows state them now: refused where a row
    /// is gone or no longer holds such an array. A file is read as it is
    /// now, as the index's other members are. Their origin ids are read
    /// where `ids`.
    pub fn stored(
        &self,
        codes: &[usize],
        (ndim, samples): (usize, &[i64]),
        ids: bool,
    ) -> Result<Vec<Stored>> {
        let rows: Vec<i64> = codes.iter().map(|&c| self.row.get(c)).collect();
        let found = self.index.rows(&rows, ids)?;
        let mut out = Vec::with_capacity(codes.len());
        for (((row, found), &code), &held) in rows.iter().zip(found).zip(codes).zip(samples) {
            let Some(found) = found else {
                let msg = format!(
                    "The index at {} no longer holds row {row}, which a lazy array reads: its \
                     file was removed or indexed again since; read it from the spool again.",
                    self.index.name()
                );
                return Err(Error::text(Kind::Patch, msg));
            };
            if found.ndim != ndim || found.samples.is_some_and(|n| n != held) {
                let msg = format!(
                    "Row {row} of the index at {} no longer holds the array of {held} samples a \
                     lazy array reads; read it from the spool again.",
                    self.index.name()
                );
                return Err(Error::text(Kind::Patch, msg));
            }
            out.push(Stored {
                path: found.path,
                format: found.format,
                version: found.version,
                key: found.key,
                origin_id: found.origin_id,
                dtype: self.dtype.get(code).clone(),
                layout: found.layout,
                stat: found.stat,
                on_change: OnChange::Reread,
                plain: None,
            });
        }
        Ok(out)
    }

    pub fn heap_bytes(&self) -> usize {
        self.row.heap_bytes() + self.dtype.heap_bytes()
    }
}
