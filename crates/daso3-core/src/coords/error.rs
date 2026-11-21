//! Errors and warnings as dascore raises and issues them. A message is a
//! Python format template and its arguments, so the bindings format each
//! number as numpy prints it and each coordinate as its repr.

use std::fmt;

use crate::values::{DType, Num, NumError};

/// The class an error is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Coord,
    Parameter,
    TimeOverflow,
    CoordSort,
    CoordData,
    PatchBroadcast,
    Value,
    Index,
    Type,
    /// numpy refusing a ufunc for these operand types; the template's
    /// first argument names the ufunc and the next two the dtypes.
    UFunc,
    Overflow,
    ZeroDivision,
    NotImplemented,
    Assertion,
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
    /// Several dtypes, printed as the Python set of them.
    DTypeSet(Vec<DType>),
    /// Several coordinate dtypes, byte order kept, printed as a set.
    CoordDTypes(Vec<crate::coords::numeric::CoordDType>),
    /// The coordinate the failing call was made on, printed as its repr.
    This,
    /// An array, printed as numpy prints it.
    Column(crate::values::Column),
    /// A value the bindings hold, by position among the call's inputs.
    Input(usize),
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

/// Where dascore calls its coordinate constructor, which decides the input
/// a pydantic `ValidationError` shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// `_range_coord`: runs, units, dtype.
    Range,
    /// `_blank_coord`: runs, step, units, dtype.
    Blank,
    /// `from_labels` and `_exact_coord`: runs, units, dtype.
    Labels,
    /// `_with_runs`: runs, units, dtype, step, sources.
    WithRuns,
    /// `concat_coords`: runs, sources, dtype, units.
    Concat,
    /// `_convert_units`: runs, units, dtype, step.
    Units,
    /// `get_coord(runs=...)`: runs, sources, units, dtype, step.
    Runs,
}

/// The constructor input a validation error shows.
#[derive(Clone, Debug)]
pub struct Validator {
    pub site: Site,
    pub runs: Vec<crate::coords::run::Run>,
    /// Whether stored runs were given as the arrays they hold.
    pub arrays: bool,
    pub dtype: Option<crate::coords::numeric::CoordDType>,
    pub units: Option<std::sync::Arc<str>>,
    pub step: Option<Num>,
}

/// An error, as a class and a message to format.
#[derive(Clone, Debug)]
pub struct Error {
    pub kind: Kind,
    /// A Python `str.format` template; `{}` fields take `args` in order.
    pub template: String,
    pub args: Vec<Arg>,
    /// Set where dascore raises the error inside a pydantic validator,
    /// which wraps it in a `ValidationError`.
    pub validator: Option<Box<Validator>>,
}

impl Error {
    pub fn new(kind: Kind, template: impl Into<String>, args: Vec<Arg>) -> Error {
        Error {
            kind,
            template: template.into(),
            args,
            validator: None,
        }
    }

    /// This error as raised inside dascore's constructor: the value errors
    /// pydantic wraps.
    pub fn in_validator(mut self, validator: Validator) -> Error {
        let wrapped = matches!(
            self.kind,
            Kind::Coord | Kind::Parameter | Kind::Value | Kind::Assertion | Kind::TimeOverflow
        );
        if wrapped && self.validator.is_none() {
            self.validator = Some(Box::new(validator));
        }
        self
    }

    /// A `CoordError` with a fixed message.
    pub fn coord(message: impl Into<String>) -> Error {
        Error::new(Kind::Coord, escape(&message.into()), vec![])
    }

    pub fn parameter(message: impl Into<String>) -> Error {
        Error::new(Kind::Parameter, escape(&message.into()), vec![])
    }

    pub fn value(message: impl Into<String>) -> Error {
        Error::new(Kind::Value, escape(&message.into()), vec![])
    }

    pub fn assertion(message: impl Into<String>) -> Error {
        Error::new(Kind::Assertion, escape(&message.into()), vec![])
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
        $crate::coords::error::Error::new(
            $crate::coords::error::Kind::$kind,
            $template,
            vec![$($crate::coords::error::Arg::from($arg)),*],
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
                Kind::UFunc,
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
        }
    }
}

/// A warning's category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarningKind {
    DasCore,
    User,
    Runtime,
}

/// A warning to issue once the call returns.
#[derive(Clone, Debug)]
pub struct Warning {
    pub kind: WarningKind,
    pub template: String,
    pub args: Vec<Arg>,
}

pub type Result<T> = std::result::Result<T, Error>;

thread_local! {
    static WARNINGS: std::cell::RefCell<Vec<Warning>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Hold a warning for the bindings to issue once the call returns.
pub fn warn(warning: Warning) {
    WARNINGS.with(|w| w.borrow_mut().push(warning));
}

/// The warnings issued on this thread since the last call, in order,
/// numpy's own among them.
pub fn take_warnings() -> Vec<Warning> {
    let numpy = crate::values::num::take_numpy_warnings()
        .into_iter()
        .map(|message| Warning {
            kind: WarningKind::Runtime,
            template: message.to_string(),
            args: vec![],
        });
    let mut out: Vec<Warning> = numpy.collect();
    WARNINGS.with(|w| out.extend(w.borrow_mut().drain(..)));
    out
}
