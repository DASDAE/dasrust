//! What can go wrong: reading a file, selecting from a patch, building one,
//! or the engine's own refusals, which carry dascore's message.

use std::fmt;
use std::path::PathBuf;

use dasrust_core::error::{Arg, Error as CoreError, Kind};
use dasrust_core::values::text::py_repr;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file that could not be opened or read.
    Io(std::io::Error),
    /// A file no native reader reads, and why.
    Unsupported { path: PathBuf, why: String },
    /// A file a native reader refused, and why.
    Declined { path: PathBuf, why: String },
    /// A file whose format a detector cannot tell without asking dascore.
    Undecided { path: PathBuf, why: String },
    /// A selection or transpose a patch refuses: what dascore raises (its
    /// exception's name less `Error`, or Python's `TypeError` for a value
    /// of a kind this crate does not read as dascore converts it), and why.
    Select { kind: Kind, message: String },
    /// Data whose shape is not the one expected of it.
    Shape {
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    /// Data viewed as a type other than the one it is held in.
    DType { asked: String, held: String },
    /// The engine's refusal, as dascore would raise it.
    Core(CoreError),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// A selection or transpose refused, raised as `kind`.
    pub(crate) fn select(kind: Kind, message: impl Into<String>) -> Error {
        Error::Select {
            kind,
            message: message.into(),
        }
    }
}

impl From<CoreError> for Error {
    fn from(error: CoreError) -> Error {
        Error::Core(error)
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error::Io(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Unsupported { path, why } => {
                write!(f, "No native reader reads {}: {why}.", path.display())
            }
            Error::Declined { path, why } => write!(f, "{} was not read: {why}.", path.display()),
            Error::Undecided { path, why } => {
                write!(f, "The format of {} is undecided: {why}.", path.display())
            }
            Error::Select { kind, message } => write!(f, "{kind:?}: {message}"),
            Error::Shape { expected, found } => {
                write!(f, "Data of shape {found:?} where {expected:?} is expected.")
            }
            Error::DType { asked, held } => write!(f, "Data of {held} viewed as {asked}."),
            Error::Core(e) => write!(f, "{:?}: {}", e.kind, message(e)),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Core(e) => Some(e),
            _ => None,
        }
    }
}

/// An engine error's message: each field of its template filled with its
/// argument in turn, as Rust shows it.
fn message(error: &CoreError) -> String {
    let mut args = error.args.iter();
    let mut out = String::new();
    let mut rest = error.template.as_str();
    while let Some(at) = rest.find(['{', '}']) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        if tail.starts_with("{{") || tail.starts_with("}}") {
            out.push_str(&tail[..1]);
            rest = &tail[2..];
            continue;
        }
        let end = tail.find('}').map_or(tail.len(), |e| e + 1);
        let repr = tail[..end].contains("!r");
        if let Some(arg) = args.next() {
            out.push_str(&arg_text(arg, repr));
        }
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

fn arg_text(arg: &Arg, repr: bool) -> String {
    match arg {
        Arg::Str(s) if repr => py_repr(s),
        Arg::Str(s) => s.clone(),
        Arg::Int(i) => i.to_string(),
        Arg::Float(x) => x.to_string(),
        Arg::DType(d) => d.to_string(),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dasrust_core::error::Kind;

    #[test]
    fn an_engine_error_shows_its_message_filled() {
        let error = CoreError::new(
            Kind::Coord,
            "No coordinate named {} in {{the}} manager; {!r} is.",
            vec!["depth".into(), "time".into()],
        );
        let shown = Error::from(error).to_string();
        assert_eq!(
            shown,
            "Coord: No coordinate named depth in {the} manager; 'time' is."
        );
    }
}
