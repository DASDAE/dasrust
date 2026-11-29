//! Coordinates: runs, the numeric and string coordinates built from them,
//! and their operations.

pub mod blank;
pub mod build;
pub mod change;
pub mod concat;
pub mod exact_grid;
pub mod float_grid;
pub mod identity;
pub mod index;
pub mod lattice;
pub mod numbers;
pub mod numeric;
pub mod query;
pub mod request;
pub mod run;
pub mod seams;
pub mod select;
pub mod stored;
pub mod string;
pub mod summary;
pub mod units;
pub mod window;

use std::sync::Arc;

use crate::coords::numeric::NumericCoord;
use crate::coords::string::StringCoord;
use crate::error::{Error, Kind, Result};
use crate::values::{Column, Num};

/// A coordinate of either class.
#[derive(Clone)]
pub enum Coord {
    Numeric(Arc<NumericCoord>),
    Text(Arc<StringCoord>),
}

impl std::fmt::Debug for Coord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Coord::Numeric(c) => c.fmt(f),
            Coord::Text(t) => write!(f, "StringCoord{:?}", t.shape()),
        }
    }
}

impl From<NumericCoord> for Coord {
    fn from(coord: NumericCoord) -> Coord {
        Coord::Numeric(Arc::new(coord))
    }
}

impl From<Arc<NumericCoord>> for Coord {
    fn from(coord: Arc<NumericCoord>) -> Coord {
        Coord::Numeric(coord)
    }
}

impl Coord {
    pub fn shape(&self) -> &[usize] {
        match self {
            Coord::Numeric(c) => &c.shape,
            Coord::Text(t) => t.shape(),
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    pub fn size(&self) -> usize {
        crate::values::store::elements(self.shape())
    }

    /// `len(coord)`: the first axis, which a 0-d coordinate lacks.
    pub fn length(&self) -> Result<usize> {
        self.shape()
            .first()
            .copied()
            .ok_or_else(|| Error::new(Kind::Type, "len() of unsized object", vec![]))
    }

    pub fn degenerate(&self) -> bool {
        match self {
            Coord::Numeric(c) => c.degenerate(),
            Coord::Text(t) => t.degenerate(),
        }
    }

    pub fn numeric(&self) -> Option<&Arc<NumericCoord>> {
        match self {
            Coord::Numeric(c) => Some(c),
            Coord::Text(_) => None,
        }
    }

    /// A blank (dascore's `_partial`).
    pub fn partial(&self) -> bool {
        self.numeric().is_some_and(|c| c.is_blank())
    }

    pub fn evenly_sampled(&self) -> bool {
        self.numeric().is_some_and(|c| c.evenly_sampled())
    }

    pub fn sorted(&self) -> Result<bool> {
        match self {
            Coord::Numeric(c) => c.sorted(),
            Coord::Text(t) => Ok(t.sorted()),
        }
    }

    pub fn reverse_sorted(&self) -> Result<bool> {
        match self {
            Coord::Numeric(c) => c.reverse_sorted(),
            Coord::Text(t) => Ok(t.reverse_sorted()),
        }
    }

    pub fn units(&self) -> Option<&Arc<str>> {
        self.numeric().and_then(|c| c.units.as_ref())
    }

    /// The same coordinate object, not merely an equal one.
    pub fn same(&self, other: &Coord) -> bool {
        match (self, other) {
            (Coord::Numeric(a), Coord::Numeric(b)) => Arc::ptr_eq(a, b),
            (Coord::Text(a), Coord::Text(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// The numeric labels, flattened in C order.
    pub fn labels(&self) -> Result<&Column> {
        match self {
            Coord::Numeric(c) => c.labels(),
            Coord::Text(_) => Err(Error::new(
                Kind::Type,
                "string labels are not numbers",
                vec![],
            )),
        }
    }

    /// The least label, as `coord.min()` gives it; None for text.
    pub fn min(&self) -> Result<Option<Num>> {
        self.numeric().map(|c| c.min()).transpose()
    }
}
