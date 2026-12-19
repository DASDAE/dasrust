//! The side table: columns only a load reads, keyed by the row's id, so
//! selecting, sorting and slicing never copy them.

use std::collections::HashMap;
use std::sync::Arc;

/// What a load reads beside the row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideRow {
    /// Hive `key=value` pairs of the source's path, as JSON.
    pub path_attrs: Option<Arc<str>>,
    /// Numeric attrs' dtypes, as JSON.
    pub attr_dtypes: Option<Arc<str>>,
    /// A vendor attrs model's declared defaults, as JSON.
    pub attr_defaults: Option<Arc<str>>,
    /// Byte offsets of the data's chunks, space separated.
    pub data_offsets: Option<Arc<str>>,
    pub data_chunk_rows: Option<i64>,
}

/// The side rows of a base, by row id.
#[derive(Clone, Debug, Default)]
pub struct Side {
    rows: HashMap<i64, SideRow>,
}

impl Side {
    pub fn insert(&mut self, patch_row: i64, row: SideRow) {
        if row != SideRow::default() {
            self.rows.insert(patch_row, row);
        }
    }

    /// The row's side columns, all null where it has none.
    pub fn get(&self, patch_row: i64) -> SideRow {
        self.rows.get(&patch_row).cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_with_nothing_beside_them_are_not_kept() {
        let mut side = Side::default();
        side.insert(1, SideRow::default());
        let row = SideRow {
            data_chunk_rows: Some(8),
            ..SideRow::default()
        };
        side.insert(2, row.clone());
        assert_eq!(side.rows.len(), 1);
        assert_eq!(side.get(2), row);
        assert_eq!(side.get(1), SideRow::default());
    }
}
