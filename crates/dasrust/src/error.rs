//! What can go wrong: reading a file, selecting from a patch, building one,
//! or the engine's own refusals, which carry dascore's message.

use std::fmt;
use std::path::PathBuf;

use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::values::NumError;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file that could not be opened or read.
    Io(std::io::Error),
    /// A file no native reader reads, and why.
    #[non_exhaustive]
    Unsupported { path: PathBuf, why: String },
    /// A file a native reader refused, and why; `undecoded` where it holds
    /// waveforms in an encoding that is not read.
    #[non_exhaustive]
    Declined {
        path: PathBuf,
        why: String,
        undecoded: bool,
    },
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
    /// A directory's index opened under a decode other than the one its
    /// rows were made under, or made by dasrust's Python: the index, and why.
    #[non_exhaustive]
    Decode { index: PathBuf, why: String },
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
    /// A patch a file's format does not hold, or options it does not have:
    /// the format and its version, and what does not fit, with what would
    /// hold it (`docs/design/rust-api.md`, §2.10).
    #[non_exhaustive]
    Unwritable { format: String, why: String },
    /// Why a step that waited on the lazy backend (`Backend::Lazy`) was not
    /// done when its samples were first used: the step, and the error it met,
    /// be it of the file it reads.
    #[non_exhaustive]
    Step { step: String, why: Box<Error> },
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
            Error::Step { why, .. } => why.kind(),
            _ => None,
        }
    }

    /// This error as met in a step that waited; one that names its step
    /// already, as it is.
    pub(crate) fn in_step(self, step: &str) -> Error {
        match self {
            Error::Step { .. } => self,
            why => Error::Step {
                step: step.into(),
                why: Box::new(why),
            },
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

impl From<NumError> for Error {
    fn from(error: NumError) -> Error {
        CoreError::from(error).into()
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error::Io(error)
    }
}

/// An error of the file system's, naming the file.
#[cfg(feature = "readers")]
pub(crate) fn at(path: &std::path::Path, error: std::io::Error) -> std::io::Error {
    std::io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Unsupported { path, why } => {
                write!(f, "{} was not read: {why}.", path.display())
            }
            Error::Declined { path, why, .. } => {
                // an engine's message may end in its own full stop, or a space
                let why = why.trim_end();
                let stop = if why.ends_with('.') { "" } else { "." };
                write!(f, "{} was not read: {why}{stop}", path.display())
            }
            Error::Undecided { path, why } => {
                write!(f, "The format of {} is undecided: {why}.", path.display())
            }
            Error::Select { kind, message } => write!(f, "{kind:?}: {message}"),
            Error::Shape { expected, found } => {
                write!(f, "Data of shape {found:?} where {expected:?} is expected.")
            }
            Error::DType { asked, held } => write!(f, "Data of {held} viewed as {asked}."),
            Error::Decode { why, .. } => write!(f, "{why}"),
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
            Error::Unwritable { format, why } => write!(f, "Not written as {format}: {why}."),
            Error::Step { step, why } => write!(f, "{step}: {why}"),
            Error::Core(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Core(e) => Some(e),
            Error::Step { why, .. } => Some(why),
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
        let declined = |why: &str| Error::Declined {
            path: "a.mseed".into(),
            why: why.into(),
            undecoded: false,
        };
        for why in ["no rows", "no rows.", "no rows "] {
            assert_eq!(declined(why).to_string(), "a.mseed was not read: no rows.");
        }
        // dots which are the reason's own stay
        let path = declined("nothing at /tmp/..").to_string();
        assert_eq!(path, "a.mseed was not read: nothing at /tmp/..");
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
