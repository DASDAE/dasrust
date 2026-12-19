//! The index on disk: dasrust's SQLite file, opened through the engine's
//! own SQLite, its schema held here, read into relations and kept current
//! with the directory it indexes.

pub mod base;
pub mod conn;
pub mod fetch;
pub mod hive;
pub mod host;
pub mod ingest;
pub mod map;
pub mod meta;
pub mod order;
pub mod query;
pub mod records;
pub mod rows;
pub mod schema;
pub mod sync;
pub mod union;
pub mod update;
pub mod walk;
pub mod write;

impl From<rusqlite::Error> for crate::error::Error {
    /// SQLite's own failure, raised as dascore's `InvalidIndexError`.
    fn from(e: rusqlite::Error) -> crate::error::Error {
        crate::error::Error::text(crate::error::Kind::InvalidIndex, e.to_string())
    }
}
