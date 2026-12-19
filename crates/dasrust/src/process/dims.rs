//! The dimensions a method works along, as dascore's `dim` names them.

use super::call::Arg;

/// The dimensions of a method that works along several in turn.
///
/// ```
/// use dasrust::Dims;
///
/// let one: Dims = "time".into();
/// let two: Dims = ["time", "distance"].into();
/// let every = Dims::All;
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dims {
    /// Every dimension of the patch, in order.
    All,
    One(String),
    /// Each in turn; none of them leaves the samples as they are.
    Each(Vec<String>),
}

impl From<&str> for Dims {
    fn from(dim: &str) -> Dims {
        Dims::One(dim.into())
    }
}

impl From<&[&str]> for Dims {
    fn from(dims: &[&str]) -> Dims {
        Dims::Each(dims.iter().map(|dim| dim.to_string()).collect())
    }
}

impl<const N: usize> From<[&str; N]> for Dims {
    fn from(dims: [&str; N]) -> Dims {
        dims[..].into()
    }
}

impl From<Vec<String>> for Dims {
    fn from(dims: Vec<String>) -> Dims {
        Dims::Each(dims)
    }
}

impl Dims {
    /// The names, of the dimensions `held` where they are all.
    pub(super) fn names(&self, held: &[String]) -> Vec<String> {
        match self {
            Dims::All => held.to_vec(),
            Dims::One(dim) => vec![dim.clone()],
            Dims::Each(dims) => dims.clone(),
        }
    }

    /// dascore's `dim`.
    pub(super) fn arg(&self) -> Arg {
        match self {
            Dims::All => Arg::Null,
            Dims::One(dim) => Arg::Text(dim.clone()),
            Dims::Each(dims) => Arg::Tuple(dims.iter().cloned().map(Arg::Text).collect()),
        }
    }
}
