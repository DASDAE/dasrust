//! Errors of lazy arrays, as dascore raises them: a class and a message
//! already in dascore's words.

use std::fmt;

/// The class an error is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// dascore's `ParameterError`.
    Parameter,
    /// dascore's `PatchError`.
    Patch,
    /// numpy's `ValueError`.
    Value,
    /// numpy's `AxisError`.
    Axis,
    /// Python's `OSError`.
    Os,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
}

impl Error {
    pub fn new(kind: Kind, message: impl Into<String>) -> Error {
        Error {
            kind,
            message: message.into(),
        }
    }

    pub fn parameter(message: impl Into<String>) -> Error {
        Error::new(Kind::Parameter, message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A Python tuple's repr of integers: `(3,)`, `(2, 4)`, `()`.
pub fn py_tuple(values: &[i64]) -> String {
    match values {
        [] => "()".into(),
        [one] => format!("({one},)"),
        many => {
            let items: Vec<String> = many.iter().map(i64::to_string).collect();
            format!("({})", items.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuples_read_as_python_writes_them() {
        assert_eq!(py_tuple(&[]), "()");
        assert_eq!(py_tuple(&[3]), "(3,)");
        assert_eq!(py_tuple(&[2, -4]), "(2, -4)");
    }
}
