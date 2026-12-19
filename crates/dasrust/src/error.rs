//! What can go wrong: reading a file, selecting from a patch, building one,
//! or the engine's own refusals, which carry dascore's message.

use std::fmt;
use std::path::PathBuf;

use dasrust_core::error::{Error as CoreError, Kind};

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file that could not be opened or read.
    Io(std::io::Error),
    /// A file no native reader reads, and why.
    #[non_exhaustive]
    Unsupported { path: PathBuf, why: String },
    /// A file a native reader refused, and why.
    #[non_exhaustive]
    Declined { path: PathBuf, why: String },
    /// A file whose format a detector cannot tell without asking dascore.
    #[non_exhaustive]
    Undecided { path: PathBuf, why: String },
    /// A selection or transpose a patch refuses: what dascore raises (its
    /// exception's name less `Error`, or Python's `TypeError` for a value
    /// of a kind this crate does not read as dascore converts it), and why.
    #[non_exhaustive]
    Select { kind: Kind, message: String },
    /// Data whose shape is not the one expected of it.
    #[non_exhaustive]
    Shape {
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    /// Data viewed as a type other than the one it is held in.
    #[non_exhaustive]
    DType { asked: String, held: String },
    /// Patches dascore would merge that this crate does not merge yet,
    /// why, and the output they would make, named by its first member's
    /// data id and station codes where it holds them
    /// (`docs/design/rust-api.md`, §2.7).
    #[non_exhaustive]
    Unmerged { why: String, output: Option<String> },
    /// What only dascore does, and why: a merge option set to what this
    /// crate does not merge by (`docs/design/rust-api.md`, §2.7). A caller
    /// with dascore installed may ask it instead.
    #[non_exhaustive]
    NeedsDascore { why: String },
    /// The engine's refusal, as dascore would raise it.
    Core(EngineError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A refusal of the engine's: the class dascore raises it as, and its
/// message.
#[derive(Clone, Debug)]
pub struct EngineError(CoreError);

impl EngineError {
    /// What dascore raises: its exception's name less `Error`, or
    /// Python's own.
    pub fn kind(&self) -> Kind {
        self.0.kind
    }

    /// The message as dascore's would read, filled without Python
    /// (`docs/design/rust-api.md`, §3).
    pub fn message(&self) -> String {
        self.0.message()
    }

    /// The engine's own error, for the bindings, which raise it as
    /// dascore does; not part of the stable surface.
    #[doc(hidden)]
    pub fn engine(&self) -> &CoreError {
        &self.0
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind(), self.message())
    }
}

impl std::error::Error for EngineError {}

impl Error {
    /// What dascore would raise, for a refusal it has one for: a
    /// selection's or the engine's.
    pub fn kind(&self) -> Option<Kind> {
        match self {
            Error::Select { kind, .. } => Some(*kind),
            Error::Core(e) => Some(e.kind()),
            _ => None,
        }
    }

    /// A merge this crate declines, and why.
    #[cfg(feature = "spool")]
    pub(crate) fn unmerged(why: impl Into<String>) -> Error {
        Error::Unmerged {
            why: why.into(),
            output: None,
        }
    }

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
        Error::Core(EngineError(error))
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
            Error::Declined { path, why } => {
                write!(f, "{} was not read: {why}{}", path.display(), stop(why))
            }
            Error::Undecided { path, why } => {
                let path = path.display();
                write!(f, "The format of {path} is undecided: {why}{}", stop(why))
            }
            Error::Select { kind, message } => write!(f, "{kind:?}: {message}"),
            Error::Shape { expected, found } => {
                write!(f, "Data of shape {found:?} where {expected:?} is expected.")
            }
            Error::DType { asked, held } => write!(f, "Data of {held} viewed as {asked}."),
            Error::Unmerged { why, output: None } => {
                write!(f, "The patches were not merged: {why}.")
            }
            Error::Unmerged {
                why,
                output: Some(output),
            } => write!(
                f,
                "The patches were not merged into the output of {output}: {why}."
            ),
            Error::NeedsDascore { why } => write!(f, "dascore is needed: {why}."),
            Error::Core(e) => write!(f, "{e}"),
        }
    }
}

/// The full stop a reason ends a sentence with: none where it ends in its
/// own, as the engine's messages do.
fn stop(why: &str) -> &'static str {
    if why.ends_with('.') { "" } else { "." }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::{exact_time, labels, manager, range};
    use crate::select::{End, Query, Range, select_indexers};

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

    #[test]
    fn a_reason_ends_its_sentence_once() {
        let path = PathBuf::from("a.mseed");
        let declined = |why: &str| Error::Declined {
            path: path.clone(),
            why: why.into(),
        };
        assert_eq!(
            declined("a group of no rows").to_string(),
            "a.mseed was not read: a group of no rows."
        );
        assert_eq!(
            declined("Coord: A grid exceeds the range.").to_string(),
            "a.mseed was not read: Coord: A grid exceeds the range."
        );
        let undecided = Error::Undecided {
            path,
            why: "Its header is cut short.".into(),
        };
        assert_eq!(
            undecided.to_string(),
            "The format of a.mseed is undecided: Its header is cut short."
        );
    }

    #[test]
    fn a_managers_refusals_read_as_dascores() {
        // dascore's messages for the same two coordinate managers
        let channel = || ("channel", None, range(0i64, 1, 2, None).unwrap());
        let station = ("station", Some("depth"), labels(&["A", "B"]).unwrap());
        let out = manager(&["channel"], vec![channel(), station]).unwrap_err();
        assert_eq!(
            out.to_string(),
            "Coord: Coordinate specified invalid dimension(s) {'depth'}. \
             Valid dimensions are ('channel',)"
        );
        let out = manager(&["channel", "time"], vec![channel()]).unwrap_err();
        assert!(
            (out.to_string())
                .ends_with("All dimensions must have coordinates, {'time'} are missing."),
            "{out}"
        );
    }

    #[test]
    fn an_end_of_another_kind_is_shown_as_a_caller_passes_it() {
        let coords = manager(
            &["time"],
            vec![("time", None, exact_time(0, 1.into(), 3).unwrap())],
        )
        .unwrap();
        let ends = [
            (End::Int(0), "0"),
            (End::Float(1.0), "1.0"),
            (End::Duration(5), "np.timedelta64(5,'ns')"),
        ];
        for (end, shown) in ends {
            let asked = [("time", Query::Range(Range::new(end, End::Open)))];
            let out = select_indexers(&coords, &asked).unwrap_err();
            let message =
                format!("A range end of {shown} does not select labels of datetime64[ns].");
            assert_eq!(out.to_string(), format!("Type: {message}"));
        }
    }
}
