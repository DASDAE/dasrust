//! The index on disk: dascore's SQLite file, opened through the engine's
//! own SQLite, its schema held here.

pub mod base;
pub mod conn;
pub mod error;
pub mod fetch;
pub mod meta;
pub mod query;
pub mod schema;
