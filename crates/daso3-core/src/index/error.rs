//! What opening or reading an index can fail with, as dascore names it.

/// An index failure; the bindings raise each as dascore's class.
#[derive(Debug)]
pub enum Error {
    /// `InvalidIndexError`: not an index, incomplete, or newer.
    Invalid(String),
    /// `InvalidIndexVersionError`: another schema version.
    Version(String),
    /// SQLite's own failure.
    Sqlite(String),
    /// A stored value the schema does not allow.
    Decode(String),
    /// A selection the rows cannot be judged by, as Python's TypeError.
    Type(String),
    /// An argument refused, as Python's ValueError.
    Value(String),
    /// The caller's side of an update failed; it holds the error.
    Host,
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Error {
        Error::Sqlite(e.to_string())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(m)
            | Error::Version(m)
            | Error::Sqlite(m)
            | Error::Decode(m)
            | Error::Type(m)
            | Error::Value(m) => f.write_str(m),
            Error::Host => f.write_str("the caller failed"),
        }
    }
}
