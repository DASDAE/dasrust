//! Building a manager from its inputs (`get_coord_manager`,
//! `_get_coord_dim_map`): each coordinate in its canonical form, the
//! dimensions it rides, and blanks for dimensions given only a length.

use std::sync::Arc;

use crate::coords::Coord;
use crate::coords::build::{self, Snap};
use crate::coords::index::stored_shaped;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::{Arg, Error, Kind, Result};
use crate::manager::{CoordManager, Entry, reshape};
use crate::values::text::{py_ints, py_repr, py_tuple};

/// How a coordinate was given.
#[derive(Clone, Debug)]
pub enum Form {
    /// `name: value`, for a dimension.
    Simple,
    /// `name: (dims, value)`, with the shape the value states.
    Nested {
        dims: Vec<String>,
        shape: Vec<usize>,
    },
    /// A tuple that is not a pair.
    Unpaired,
}

/// One coordinate input; the edge has made its value a coordinate.
#[derive(Clone, Debug)]
pub struct Input {
    pub name: String,
    pub form: Form,
    pub coord: Option<Coord>,
}

impl Input {
    /// An entry given again, as `(dims, coord)`.
    pub fn of(entry: &Entry) -> Input {
        reshape::nested(&entry.name, entry.dims.clone(), entry.coord.clone())
    }

    fn value(&self) -> Result<&Coord> {
        self.coord
            .as_ref()
            .ok_or_else(|| Error::new(Kind::Type, "a coordinate input has a value", vec![]))
    }
}

/// `_get_coord` of a coordinate: one grid as it is, a lone stored run
/// inferred again from its labels, anything else rebuilt from its runs.
pub fn canonical(coord: &Coord, limit: usize) -> Result<Coord> {
    let Coord::Numeric(c) = coord else {
        return Ok(coord.clone());
    };
    if c.evenly_sampled() {
        return Ok(coord.clone());
    }
    if let [Run::Labels(w)] = c.runs() {
        let own = w.store.dtype == c.dtype.dtype && w.store.big_endian == c.dtype.big_endian;
        let whole = w.offset == 0 && w.stride == 1 && w.count as usize == w.store.len();
        let store = if own && whole {
            w.store.clone()
        } else {
            Arc::new(stored_shaped(c.labels()?, &c.dtype, c.shape.clone()))
        };
        let out = build::from_data(store, None, Snap::Exact, c.units.clone(), None, limit)?;
        return Ok(Coord::Numeric(out));
    }
    let step = c.fraction_step.or(c.step.map(build::Step::Num));
    build::from_runs(
        c.runs().to_vec(),
        Some(c.dtype.clone()),
        c.units.clone(),
        step,
    )
    .map(|out| Coord::Numeric(Arc::new(out)))
}

/// `_get_coord_dim_map`: the entries the inputs give, and the dimensions
/// with any a coordinate named for itself adds.
pub fn coord_dim_map(
    inputs: &[Input],
    dims: &[String],
    limit: usize,
) -> Result<(Vec<Entry>, Vec<String>)> {
    let mut entries = vec![];
    let mut added = vec![];
    for input in inputs {
        let name = &input.name;
        let (coord, on) = match &input.form {
            Form::Simple => {
                if !dims.contains(name) {
                    let msg = "Coordinates that are not named the same as dimensions must \
                               be passed as a tuple of the form: (dimension, coord) ";
                    return Err(Error::coord(msg));
                }
                (canonical(input.value()?, limit)?, vec![name.clone()])
            }
            Form::Unpaired => {
                let msg = "Second input for coords must be length two of the form: \
                           (dimension, coord) or ((dimensions,...), coord)";
                return Err(Error::coord(msg));
            }
            Form::Nested { dims: on, shape } => {
                let bad: Vec<&String> = unique(on)
                    .into_iter()
                    .filter(|d| !dims.contains(d))
                    .collect();
                let own = !on.is_empty() && on.iter().all(|d| d == name);
                if !bad.is_empty() && !own {
                    let template =
                        "Coordinate specified invalid dimension(s) {}. Valid dimensions are {}";
                    let bad = Arg::Difference(on.clone(), dims.to_vec());
                    let args = vec![bad, py_tuple(dims).into()];
                    return Err(Error::new(Kind::Coord, template, args));
                }
                let coord = canonical(input.value()?, limit)?;
                if on.len() == 1 && on[0] == *name && !dims.contains(name) {
                    added.push(name.clone());
                }
                if coord.shape() != shape.as_slice() {
                    let msg = format!(
                        "Coordinate {} would have shape {}, not the shape {} of the value given for it.",
                        py_repr(name),
                        py_ints(coord.shape()),
                        py_ints(shape)
                    );
                    return Err(Error::coord(msg));
                }
                if !on.is_empty() && coord.shape().is_empty() {
                    let msg = format!(
                        "Coordinate {} is one label, so it cannot run along {}.",
                        py_repr(name),
                        py_tuple(on)
                    );
                    return Err(Error::coord(msg));
                }
                (coord, on.clone())
            }
        };
        entries.push(Entry {
            name: name.clone(),
            dims: on,
            coord,
        });
    }
    let dims = dims.iter().cloned().chain(added).collect();
    Ok((entries, dims))
}

/// Names in order, each once.
fn unique(names: &[String]) -> Vec<&String> {
    let mut out: Vec<&String> = vec![];
    for name in names {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// `get_coord_manager` of a mapping: `dims` default to the names given
/// simply, and the dimensions in `fill`, which no input names (in the
/// order Python's set gave them), become blanks of their length in `shape`.
pub fn get_coord_manager(
    inputs: &[Input],
    dims: Option<Vec<String>>,
    shape: Option<Vec<i64>>,
    fill: &[String],
    limit: usize,
) -> Result<CoordManager> {
    let dims = dims.unwrap_or_else(|| {
        inputs
            .iter()
            .filter(|i| matches!(i.form, Form::Simple))
            .map(|i| i.name.clone())
            .collect()
    });
    let (mut entries, dims) = coord_dim_map(inputs, &dims, limit)?;
    if let Some(shape) = shape.as_ref().filter(|s| !s.is_empty()) {
        for name in fill {
            let axis = dims.iter().position(|d| d == name).unwrap_or(usize::MAX);
            let length = *shape
                .get(axis)
                .ok_or_else(|| Error::new(Kind::Index, "tuple index out of range", vec![]))?;
            if length < 0 {
                let template = "A shape holds non-negative integers, not ({},).";
                return Err(Error::new(Kind::Coord, template, vec![length.into()]));
            }
            let blank = NumericCoord::blank(vec![length as usize], None, None, None, None, None)?;
            entries.push(Entry {
                name: name.clone(),
                dims: vec![name.clone()],
                coord: Coord::Numeric(Arc::new(blank)),
            });
        }
    }
    let scalar = dims.is_empty() && shape.as_deref() == Some(&[]);
    CoordManager::new(dims, entries, scalar)
}

/// `get_coord_manager` of coordinates each on the dimension named, or a
/// dimension of its own name where none is (`{name: coord}` and `{name:
/// (dim, coord)}`), the dims in order.
pub fn of_coords(
    coords: Vec<(&str, Option<&str>, Coord)>,
    dims: &[impl AsRef<str>],
    limit: usize,
) -> Result<CoordManager> {
    let inputs: Vec<Input> = coords
        .into_iter()
        .map(|(name, on, coord)| {
            let form = match on {
                None => Form::Simple,
                Some(dim) => Form::Nested {
                    dims: vec![dim.into()],
                    shape: coord.shape().to_vec(),
                },
            };
            Input {
                name: name.into(),
                form,
                coord: Some(coord),
            }
        })
        .collect();
    let dims = dims.iter().map(|d| d.as_ref().to_string()).collect();
    get_coord_manager(&inputs, Some(dims), None, &[], limit)
}

/// `get_coord_manager` of a manager: its dimensions renamed in order where
/// others are given, and scalar set from `shape` where it has none.
pub fn renamed(
    cm: &Arc<CoordManager>,
    dims: Option<Vec<String>>,
    shape: Option<Vec<i64>>,
) -> Result<Arc<CoordManager>> {
    let mut out = cm.clone();
    if let Some(dims) = dims.filter(|d| *d != cm.dims) {
        if dims.len() != cm.dims.len() {
            let side = if dims.len() < cm.dims.len() {
                "shorter"
            } else {
                "longer"
            };
            let msg = format!("zip() argument 2 is {side} than argument 1");
            return Err(Error::value(msg));
        }
        // as dascore's dict of them: a name twice keeps its place, its last value
        let mut pairs: Vec<(String, String)> = vec![];
        for (old, new) in cm.dims.iter().cloned().zip(dims) {
            match pairs.iter_mut().find(|(o, _)| *o == old) {
                Some(pair) => pair.1 = new,
                None => pairs.push((old, new)),
            }
        }
        out = reshape::rename(&out, &pairs)?;
    }
    if let Some(shape) = shape {
        let scalar = shape.is_empty();
        if out.dims.is_empty() && out.scalar != scalar {
            let mut copied = (*out).clone();
            copied.scalar = scalar;
            out = Arc::new(copied);
        }
    }
    Ok(out)
}
