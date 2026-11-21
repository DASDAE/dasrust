//! What planning fails with, as dascore raises it, and what it warns.

/// The class an error is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Parameter,
    Chunk,
    Unit,
    InvalidSpoolQuery,
    CoordMerge,
    Value,
    Type,
    Overflow,
    ZeroDivision,
    Memory,
}

/// A planning failure. A message may hold `{value}`, `{overlap}` or
/// `{kwargs}`, which the bindings fill with the caller's own arguments as
/// Python prints them.
#[derive(Clone, Debug)]
pub struct Error {
    pub class: Class,
    pub message: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(class: Class, message: impl Into<String>) -> Error {
        Error {
            class,
            message: message.into(),
        }
    }

    pub fn parameter(message: impl Into<String>) -> Error {
        Error::new(Class::Parameter, message)
    }

    pub fn chunk(message: impl Into<String>) -> Error {
        Error::new(Class::Chunk, message)
    }

    pub fn overflow(message: impl Into<String>) -> Error {
        Error::new(Class::Overflow, message)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// A warning's category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    User,
    Deprecation,
    DasCore,
}

/// A warning a plan gives, issued by the bindings when it is made.
#[derive(Clone, Debug, PartialEq)]
pub struct Warning {
    pub category: Category,
    pub message: String,
}
