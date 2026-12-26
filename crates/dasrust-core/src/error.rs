//! The engine's errors and warnings, as dascore raises and issues them. A
//! message is a Python format template and its arguments, so the bindings
//! format each number as numpy prints it, each coordinate as its repr and
//! each of the caller's arguments as Python shows it. An error may instead
//! carry the exception a caller's callback raised, which the bindings raise
//! as it was.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::values::{DType, Erased, Num, NumError};

mod text;

/// The class an error is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// dascore's exceptions, by their names less `Error`.
    Coord,
    Parameter,
    TimeOverflow,
    CoordSort,
    CoordData,
    CoordMerge,
    /// Attrs a merge finds in conflict (`AttributeMergeError`).
    AttributeMerge,
    PatchBroadcast,
    PatchCoordinate,
    Patch,
    /// A patch, or what it holds, that is not there to read.
    MissingPatch,
    Chunk,
    /// A chunk no stretch is long enough to feed an output
    /// (`chunk_plan._NoOutputError`, a `ChunkError`).
    NoOutput,
    Unit,
    FilterValue,
    InvalidSpoolQuery,
    /// A spool asked what only another kind does: `update` of one made
    /// from another (`InvalidSpoolError`).
    InvalidSpool,
    InvalidIndex,
    InvalidIndexVersion,
    /// Python's and numpy's.
    Value,
    Index,
    Type,
    Overflow,
    ZeroDivision,
    NotImplemented,
    Assertion,
    /// A missing key; the message is the key, which Python shows quoted.
    Key,
    /// An allocation the system refused, as numpy reports one.
    Memory,
    Os,
    /// numpy's `AxisError`.
    Axis,
}

/// One argument a message is formatted with.
#[derive(Clone, Debug)]
pub enum Arg {
    Num(Num),
    Int(i128),
    Float(f64),
    Str(String),
    /// The dtype, printed as `str(dtype)` (`repr` with `{!r}`).
    DType(DType),
    /// Several numbers, printed as the Python set of them.
    NumSet(Vec<Num>),
    /// The names in the first list and not the second, printed as Python's
    /// `set(first) - set(second)`, in the order it iterates them.
    Difference(Vec<String>, Vec<String>),
    /// Several dtypes, byte order kept, printed as the Python set of them.
    CoordDTypes(Vec<crate::values::CoordDType>),
    /// The coordinate the failing call was made on, printed as its repr.
    This,
    /// Another coordinate, printed as its repr: a `coords::Coord`, held
    /// erased, as error sits below coords.
    Coord(Erased),
    /// An array, printed as numpy prints it.
    Column(crate::values::Column),
    /// A value the bindings hold, by position among the call's inputs.
    Input(usize),
    /// An exception the bindings met converting an argument, or a caller's
    /// callback raised, which they raise as it was in place of this error.
    Given(Given),
}

/// An exception the bindings hold; the core only carries it.
#[derive(Clone)]
pub struct Given(pub Erased);

impl fmt::Debug for Given {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Given(..)")
    }
}

impl From<Num> for Arg {
    fn from(value: Num) -> Arg {
        Arg::Num(value)
    }
}

impl From<i128> for Arg {
    fn from(value: i128) -> Arg {
        Arg::Int(value)
    }
}

impl From<i64> for Arg {
    fn from(value: i64) -> Arg {
        Arg::Int(value as i128)
    }
}

impl From<usize> for Arg {
    fn from(value: usize) -> Arg {
        Arg::Int(value as i128)
    }
}

impl From<f64> for Arg {
    fn from(value: f64) -> Arg {
        Arg::Float(value)
    }
}

impl From<&str> for Arg {
    fn from(value: &str) -> Arg {
        Arg::Str(value.to_string())
    }
}

impl From<String> for Arg {
    fn from(value: String) -> Arg {
        Arg::Str(value)
    }
}

impl From<DType> for Arg {
    fn from(value: DType) -> Arg {
        Arg::DType(value)
    }
}

/// An error, as a class and a message to format.
#[derive(Clone, Debug)]
pub struct Error {
    pub kind: Kind,
    /// A Python `str.format` template; `{}` fields take `args` in order.
    pub template: String,
    pub args: Vec<Arg>,
    /// The pydantic model whose validator dascore raises it in, which wraps
    /// it in a `ValidationError` titled with the model's name.
    pub validated: Option<&'static str>,
}

impl Error {
    pub fn new(kind: Kind, template: impl Into<String>, args: Vec<Arg>) -> Error {
        Error {
            kind,
            template: template.into(),
            args,
            validated: None,
        }
    }

    /// This error as raised inside `NumericCoord`'s validator.
    pub fn validated(self) -> Error {
        self.validated_by("NumericCoord")
    }

    /// This error as raised inside a model's validator: the value and
    /// assertion errors pydantic wraps.
    pub fn validated_by(mut self, model: &'static str) -> Error {
        let wrapped = matches!(
            self.kind,
            Kind::Coord | Kind::Parameter | Kind::Value | Kind::Assertion | Kind::TimeOverflow
        );
        if wrapped && self.validated.is_none() {
            self.validated = Some(model);
        }
        self
    }

    /// An error with a fixed message.
    pub fn text(kind: Kind, message: impl Into<String>) -> Error {
        Error::new(kind, escape(&message.into()), vec![])
    }

    /// The exception a caller's callback raised, carried to the bindings.
    pub fn host(given: Given) -> Error {
        let message = "A caller's callback raised an exception";
        Error::new(Kind::Value, message, vec![Arg::Given(given)])
    }

    pub fn coord(message: impl Into<String>) -> Error {
        Error::text(Kind::Coord, message)
    }

    pub fn parameter(message: impl Into<String>) -> Error {
        Error::text(Kind::Parameter, message)
    }

    pub fn value(message: impl Into<String>) -> Error {
        Error::text(Kind::Value, message)
    }

    pub fn assertion(message: impl Into<String>) -> Error {
        Error::text(Kind::Assertion, message)
    }

    pub fn chunk(message: impl Into<String>) -> Error {
        Error::text(Kind::Chunk, message)
    }

    pub fn overflow(message: impl Into<String>) -> Error {
        Error::text(Kind::Overflow, message)
    }

    /// The message, filled without Python: each argument as `str.format`
    /// shows it, numbers as numpy prints them, but a set in sorted or
    /// given order, an array unpadded, and a coordinate or a caller's
    /// input as a placeholder.
    pub fn message(&self) -> String {
        text::filled(&self.template, &self.args)
    }
}

/// Literal text as a template: braces doubled.
pub fn escape(text: &str) -> String {
    text.replace('{', "{{").replace('}', "}}")
}

/// A template and its arguments: `err!(Coord, "{} of {}", a, b)`.
#[macro_export]
macro_rules! err {
    ($kind:ident, $template:expr $(, $arg:expr)* $(,)?) => {
        $crate::error::Error::new(
            $crate::error::Kind::$kind,
            $template,
            vec![$($crate::error::Arg::from($arg)),*],
        )
    };
}

impl fmt::Display for Error {
    /// The message with each argument in its Rust form; the bindings
    /// format it as Python does.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {} {:?}", self.kind, self.template, self.args)
    }
}

impl std::error::Error for Error {}

impl From<NumError> for Error {
    fn from(error: NumError) -> Error {
        match error {
            NumError::Types { op, a, b } => Error::new(
                Kind::Type,
                "ufunc '{}' cannot use operands with types {!r} and {!r}",
                vec![
                    Arg::Str(op.to_string()),
                    Arg::DType(a.dtype()),
                    Arg::DType(b.dtype()),
                ],
            ),
            NumError::Overflow { value, ty } => Error::new(
                Kind::Overflow,
                "Python integer {} out of bounds for {}",
                vec![Arg::Int(value), Arg::DType(DType::Int(ty))],
            ),
            NumError::ZeroDivision(message) => Error::new(Kind::ZeroDivision, message, vec![]),
            NumError::TimeOverflow => {
                Error::overflow("Overflow when converting between datetime64 units")
            }
            NumError::Overflows { op, ty } => {
                let message = match ty.dtype().itemsize() < 8 {
                    true => {
                        "{} overflows {}; convert the coordinate, with its units, to int64 first"
                    }
                    // no wider type to convert to
                    false => "{} overflows {}",
                };
                let args = vec![Arg::Str(op.to_string()), Arg::DType(ty.dtype())];
                Error::new(Kind::Overflow, message, args)
            }
            NumError::TimeArithmetic { op, a, b } => {
                let (sign, name) = match op {
                    "add" => ("+", "addition"),
                    "subtract" => ("-", "subtraction"),
                    _ => ("*", "multiplication"),
                };
                Error::overflow(format!("Overflow in {a} {sign} {b} {name}"))
            }
            NumError::Nonlinear { a, b } => Error::new(
                Kind::Type,
                "Cannot get a common metadata divisor for Numpy datetime metadata {} and {} \
                 because they have incompatible nonlinear base time units.",
                vec![Arg::Str(a.unit_text()), Arg::Str(b.unit_text())],
            ),
            NumError::Cast {
                op,
                input,
                from,
                to,
            } => Error::new(
                Kind::Type,
                "Cannot cast ufunc '{}' input {} from {!r} to {!r} with casting rule 'same_kind'",
                vec![
                    Arg::Str(op.to_string()),
                    Arg::Int(input as i128),
                    Arg::DType(DType::Time(from)),
                    Arg::DType(DType::Time(to)),
                ],
            ),
        }
    }
}

/// A warning's class: Python's `UserWarning` or dascore's `DASCoreWarning`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    User,
    DasCore,
}

/// A warning, as a class and a message to format.
#[derive(Clone, Debug)]
pub struct Warning {
    pub category: Category,
    pub template: String,
    pub args: Vec<Arg>,
}

pub type Result<T> = std::result::Result<T, Error>;

thread_local! {
    static WARNINGS: std::cell::RefCell<Vec<Warning>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether warnings are held: in a program of the Rust API alone no one
/// takes them, and they would pile up.
static TAKEN: AtomicBool = AtomicBool::new(false);

/// Hold warnings from now on: the caller takes them (`take_warnings`).
pub fn hold_warnings() {
    TAKEN.store(true, Ordering::Relaxed);
}

/// Hold a warning for the bindings to issue once the call returns.
pub fn warn(warning: Warning) {
    if TAKEN.load(Ordering::Relaxed) {
        WARNINGS.with(|w| w.borrow_mut().push(warning));
    }
}

/// The warnings issued on this thread since the last call, in order.
pub fn take_warnings() -> Vec<Warning> {
    WARNINGS.with(|w| w.borrow_mut().drain(..).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_callers_exception_debugs_without_its_value() {
        let given = Given(std::sync::Arc::new(5u8));
        assert_eq!(format!("{given:?}"), "Given(..)");
    }

    #[test]
    fn a_callers_exception_has_a_message_without_python() {
        let error = Error::host(Given(std::sync::Arc::new(5u8)));
        assert_eq!(error.message(), "A caller's callback raised an exception");
    }
}
