//! The coordinate manager: named coordinates, the dimensions they ride and
//! the ways a manager is checked, asked and rebuilt (dascore's
//! `CoordManager`).

pub mod build;
pub mod index;
pub mod reshape;
pub mod select;
#[cfg(test)]
mod tests;
pub mod update;

use std::sync::Arc;

use crate::coords::error::{Arg, Error, Kind, Result};
use crate::coords::numeric::NumericCoord;
pub use crate::coords::request::Made as Coord;
use crate::values::{Column, DType, Num};

/// One coordinate: its name, the dimensions it rides and the coordinate.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dims: Vec<String>,
    pub coord: Coord,
}

/// Coordinates by name, in insertion order, and the dimensions of the data
/// they label. Immutable; every change gives a new manager.
#[derive(Clone, Debug)]
pub struct CoordManager {
    pub dims: Vec<String>,
    /// Scalar data, as against the dimensionless empty placeholder.
    pub scalar: bool,
    pub entries: Vec<Entry>,
}

/// What the manager's validator raises, as pydantic wraps it.
pub const MODEL: &str = "CoordManager";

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
        self.shape().iter().product()
    }

    /// `len(coord)`: the first axis, which a 0-d coordinate lacks.
    pub fn length(&self) -> Result<usize> {
        self.shape()
            .first()
            .copied()
            .ok_or_else(|| Error::new(Kind::Type, "len() of unsized object", vec![]))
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

impl CoordManager {
    /// A manager of these parts, validated as dascore's constructor
    /// validates one.
    pub fn new(dims: Vec<String>, entries: Vec<Entry>, scalar: bool) -> Result<CoordManager> {
        let out = CoordManager {
            scalar: scalar && dims.is_empty(),
            dims,
            entries,
        };
        out.validate().map_err(|e| e.validated_by(MODEL))?;
        Ok(out)
    }

    fn validate(&self) -> Result<()> {
        let missing: Vec<&String> = self
            .dims
            .iter()
            .filter(|d| self.entry(d).is_none())
            .collect();
        if !missing.is_empty() {
            let template = "All dimensions must have coordinates, {} are missing.";
            return Err(Error::new(
                Kind::Coord,
                template,
                vec![py_set(&missing).into()],
            ));
        }
        for dim in &self.dims {
            self.validate_cell_edges(dim)?;
        }
        for entry in &self.entries {
            let mut expected = vec![];
            for dim in &entry.dims {
                if !self.dims.contains(dim) {
                    return Err(Error::new(Kind::Key, "{}", vec![dim.as_str().into()]));
                }
                expected.push(self.dim_length(dim)?);
            }
            if expected.is_empty() || expected == entry.coord.shape() {
                continue;
            }
            let template = "coordinate: {} has a shape of {} which does not match the \
                            dimension(s) of {} which have a shape of {}";
            let args = vec![
                entry.name.as_str().into(),
                py_ints(entry.coord.shape()).into(),
                py_tuple(&entry.dims).into(),
                py_ints(&expected).into(),
            ];
            return Err(Error::new(Kind::Coord, template, args));
        }
        for dim in &self.dims {
            if self.entry(dim).map(|e| e.dims.as_slice()) != Some(std::slice::from_ref(dim)) {
                let template = "Incorrect dim association on {}";
                return Err(Error::new(
                    Kind::Assertion,
                    template,
                    vec![dim.as_str().into()],
                ));
            }
        }
        Ok(())
    }

    /// A dimension's length, from its coordinate's first axis.
    fn dim_length(&self, dim: &str) -> Result<usize> {
        let coord = &self.require(dim)?.coord;
        coord
            .shape()
            .first()
            .copied()
            .ok_or_else(|| Error::new(Kind::Index, "tuple index out of range", vec![]))
    }

    /// `_validate_cell_edges`: the edges are 1-D on the dimension, as long
    /// as it, in its units, monotone with it, and hold each label.
    fn validate_cell_edges(&self, dim: &str) -> Result<()> {
        let Some(names) = self.cell_edges(dim) else {
            return Ok(());
        };
        let label = &self.require(dim)?.coord;
        let fail = |what: &str| {
            let template = format!("Cell edges for {{!r}} must {what}");
            Err(Error::new(Kind::Coord, template, vec![dim.into()]))
        };
        for name in &names {
            let edge = self.require(name)?;
            if edge.coord.ndim() != 1 || edge.dims != [dim] {
                let template = "Cell edges for {!r} must be 1-D and associated with {!r}.";
                return Err(Error::new(
                    Kind::Coord,
                    template,
                    vec![dim.into(), dim.into()],
                ));
            }
            if edge.coord.shape() != label.shape() {
                return fail("have the same length as the dimension.");
            }
            if edge.coord.units() != label.units() {
                return fail("have the dimension's units.");
            }
            let together = (label.sorted()? && edge.coord.sorted()?)
                || (label.reverse_sorted()? && edge.coord.reverse_sorted()?);
            if label.length()? > 1 && !together {
                return fail("be monotone in the same direction as the labels.");
            }
        }
        let [start, stop] = names.map(|n| self.require(&n).map(|e| e.coord.clone()));
        let labels = label.labels()?;
        if !all_pairs(start?.labels()?, labels, Num::le)? {
            return fail("satisfy start <= label.");
        }
        if !all_pairs(labels, stop?.labels()?, Num::lt)? {
            return fail("satisfy label < stop.");
        }
        Ok(())
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The entry of a name, a KeyError where there is none.
    pub fn require(&self, name: &str) -> Result<&Entry> {
        self.entry(name)
            .ok_or_else(|| Error::new(Kind::Key, "{}", vec![name.into()]))
    }

    /// `get_coord`: the coordinate of a name, refused naming the others.
    pub fn coord(&self, name: &str) -> Result<&Coord> {
        if let Some(entry) = self.entry(name) {
            return Ok(&entry.coord);
        }
        let names: Vec<String> = self.names();
        let template = "No coordinate named {} in coord manager. Valid coordinates are {}.";
        Err(Error::new(
            Kind::Coord,
            template,
            vec![name.into(), py_list(&names).into()],
        ))
    }

    pub fn names(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.name.clone()).collect()
    }

    /// The data's shape: `(0,)` for the dimensionless placeholder.
    pub fn shape(&self) -> Result<Vec<usize>> {
        let out = self
            .dims
            .iter()
            .map(|d| self.require(d)?.coord.length())
            .collect::<Result<Vec<_>>>()?;
        if out.is_empty() && !self.scalar {
            return Ok(vec![0]);
        }
        Ok(out)
    }

    /// `get_axis`: where a dimension sits, refused naming the dimensions.
    pub fn axis(&self, dim: &str) -> Result<usize> {
        self.dims.iter().position(|d| d == dim).ok_or_else(|| {
            let template = "Patch has no dimension: {}. Its dimensions are: {}";
            Error::new(
                Kind::Coord,
                template,
                vec![dim.into(), py_tuple(&self.dims).into()],
            )
        })
    }

    /// Each dimension and the coordinates riding it, in coordinate order.
    pub fn dim_to_coord_map(&self) -> Vec<(String, Vec<String>)> {
        let mut out: Vec<(String, Vec<String>)> = vec![];
        for entry in &self.entries {
            for dim in &entry.dims {
                match out.iter_mut().find(|(d, _)| d == dim) {
                    Some((_, names)) => names.push(entry.name.clone()),
                    None => out.push((dim.clone(), vec![entry.name.clone()])),
                }
            }
        }
        out
    }

    /// The names of `{dim}_start` and `{dim}_stop`, held only both at once.
    pub fn cell_edges(&self, dim: &str) -> Option<[String; 2]> {
        let names = [format!("{dim}_start"), format!("{dim}_stop")];
        names
            .iter()
            .all(|n| self.entry(n).is_some())
            .then_some(names)
    }

    /// The coordinates riding a dimension, other than it.
    pub fn riders(&self, dim: &str) -> Vec<String> {
        self.entries
            .iter()
            .filter(|e| e.name != dim && e.dims.iter().any(|d| d == dim))
            .map(|e| e.name.clone())
            .collect()
    }
}

/// Whether `test` holds for every pair of labels, as numpy compares them
/// elementwise (a length mismatch is numpy's broadcast refusal).
fn all_pairs(a: &Column, b: &Column, test: fn(Num, Num) -> bool) -> Result<bool> {
    if !comparable(&a.dtype(), &b.dtype()) {
        let template = "ufunc 'less_equal' did not contain a loop with signature matching \
                        types ({!r}, {!r}) -> None";
        let args = vec![Arg::DType(a.dtype()), Arg::DType(b.dtype())];
        return Err(Error::new(Kind::Type, template, args));
    }
    if a.len() != b.len() {
        let template = "operands could not be broadcast together with shapes ({},) ({},)";
        return Err(Error::new(
            Kind::Value,
            template,
            vec![a.len().into(), b.len().into()],
        ));
    }
    Ok(a.nums().zip(b.nums()).all(|(x, y)| test(x, y)))
}

/// Whether numpy compares labels of two dtypes: datetimes only with
/// datetimes, and timedeltas with timedeltas and integers.
fn comparable(a: &DType, b: &DType) -> bool {
    let kind = |d: &DType| match d {
        DType::Time(t) if t.delta => 'm',
        DType::Time(_) => 'M',
        DType::Float(_) => 'f',
        _ => 'i',
    };
    match (kind(a), kind(b)) {
        ('M', other) | (other, 'M') => other == 'M',
        ('m', 'f') | ('f', 'm') => false,
        _ => true,
    }
}

/// A string as Python's `repr` shows it.
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn joined<T>(items: &[T], show: impl Fn(&T) -> String) -> String {
    items.iter().map(show).collect::<Vec<_>>().join(", ")
}

/// A tuple of strings as Python shows it: `('a',)`, `('a', 'b')`, `()`.
pub fn py_tuple<S: AsRef<str>>(items: &[S]) -> String {
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", joined(items, |s| py_repr(s.as_ref())))
}

/// A tuple of ints as Python shows it.
pub fn py_ints(items: &[usize]) -> String {
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", joined(items, |n| n.to_string()))
}

/// A list of strings as Python shows it.
pub fn py_list<S: AsRef<str>>(items: &[S]) -> String {
    format!("[{}]", joined(items, |s| py_repr(s.as_ref())))
}

/// A set of strings as Python shows it, in the order given.
pub fn py_set<S: AsRef<str>>(items: &[S]) -> String {
    if items.is_empty() {
        return "set()".to_string();
    }
    format!("{{{}}}", joined(items, |s| py_repr(s.as_ref())))
}

impl From<&String> for Arg {
    fn from(value: &String) -> Arg {
        Arg::Str(value.clone())
    }
}
