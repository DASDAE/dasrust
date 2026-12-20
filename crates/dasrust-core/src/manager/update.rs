//! `CoordManager.update`: coordinates added, replaced and dropped, limits
//! of a dimension moved, cell edges carried along by a translation, and
//! the riders of a resized dimension dropped with a warning.

use std::sync::Arc;

use crate::coords::Coord;
use crate::coords::build::{self, Snap};
use crate::coords::index::stored;
use crate::coords::request::{self, Request};
use crate::coords::{change, numeric::NumericCoord};
use crate::error::{self, Category, Error, Kind, Result, Warning};
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, coord_dim_map, get_coord_manager};
use crate::manager::reshape::drop_coords;
use crate::values::text::py_repr;
use crate::values::{Column, DType, FloatTy, IntTy, Num, NumTy, TimeTy};

/// Which limit a `{dim}_{attr}` key moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attr {
    Step,
    Min,
    Max,
}

/// A `{dim}_{attr}` key: `coord.update(attr=value)` on that coordinate,
/// its arguments as the edge made them (all of them, and those changed).
#[derive(Clone)]
pub struct Limit {
    pub target: String,
    pub attr: Attr,
    pub all: Request,
    pub changed: Request,
}

/// What an update asks for. `grid` names the dimensions whose cell edges
/// drop first (`_update_grid`).
#[derive(Clone, Default)]
pub struct Update {
    pub adds: Vec<Input>,
    pub drops: Vec<String>,
    pub limits: Vec<Limit>,
    pub grid: Vec<String>,
}

impl Update {
    pub fn adding(adds: Vec<Input>) -> Update {
        Update {
            adds,
            ..Update::default()
        }
    }
}

/// `_warn_dropped`.
fn warn_dropped(dim: &str, names: &[String], action: &str) {
    let mut names = names.to_vec();
    names.sort();
    error::warn(Warning {
        category: Category::DasCore,
        template: "{} dimension {} dropped associated coordinates: {}.".to_string(),
        args: vec![action.into(), py_repr(dim).into(), names.join(", ").into()],
    });
}

/// `drop_associated`: a dimension's riders dropped (cell edges and the
/// dimension kept), warning for public ones where an action is given.
pub fn drop_associated(
    cm: &Arc<CoordManager>,
    dim: &str,
    action: Option<&str>,
) -> Result<Arc<CoordManager>> {
    let edges = cm.cell_edges(dim);
    let names: Vec<String> = cm
        .riders(dim)
        .into_iter()
        .filter(|n| !edges.as_ref().is_some_and(|e| e.contains(n)))
        .collect();
    if names.is_empty() {
        return Ok(cm.clone());
    }
    let public: Vec<String> = names
        .iter()
        .filter(|n| !n.starts_with('_'))
        .cloned()
        .collect();
    if let (false, Some(action)) = (public.is_empty(), action) {
        warn_dropped(dim, &public, action);
    }
    Ok(drop_coords(cm, &names)?.0)
}

/// A float dtype's machine epsilon.
fn eps(width: FloatTy) -> f64 {
    match width {
        FloatTy::F32 => f32::EPSILON as f64,
        FloatTy::F64 => f64::EPSILON,
    }
}

/// `np.result_type` of two numeric dtypes' float, if either is a float.
fn float_of(a: &DType, b: &DType) -> Option<FloatTy> {
    match DType::promote(a, b)? {
        DType::Float(w) => Some(w),
        _ => None,
    }
}

/// `.item()` of a label: a Python number.
fn item(value: Num) -> Num {
    match value {
        Num::Float(x, _) => Num::PyFloat(x),
        other => other.int_value().map_or(other, Num::PyInt),
    }
}

/// `_translation_delta`: the offset carrying one coordinate's labels onto
/// another's, allowing floating roundoff; None if there is none.
pub fn translation_delta(old: &Coord, new: &Coord) -> Result<Option<Num>> {
    let (Coord::Numeric(a), Coord::Numeric(b)) = (old, new) else {
        return Ok(None);
    };
    if a.shape != b.shape || a.size() == 0 || !(b.units.is_none() || b.units == a.units) {
        return Ok(None);
    }
    let (ka, kb) = (a.num_dtype().kind(), b.num_dtype().kind());
    let numeric = "iuf".contains(ka) && "iuf".contains(kb);
    let temporal = "mM".contains(ka) && kb == ka;
    if !(numeric || temporal) {
        return Ok(None);
    }
    let (x, y) = (a.labels()?, b.labels()?);
    if temporal {
        let delta = (y.get(0) - x.get(0))?;
        let same = (0..x.len()).all(|i| {
            let shifted = x.get(i) + delta;
            let same = shifted.map(|s| s.compare(y.get(i)) == Some(std::cmp::Ordering::Equal));
            !y.get(i).is_null() && same.unwrap_or(false)
        });
        return Ok(same.then_some(delta));
    }
    let delta = (item(y.get(0)) - item(x.get(0)))?;
    let Some(width) = float_of(a.num_dtype(), b.num_dtype()) else {
        let d = delta.int_value().unwrap_or(0);
        let same = (0..x.len()).all(|i| {
            let (p, q) = (x.get(i).int_value(), y.get(i).int_value());
            matches!((p, q), (Some(p), Some(q)) if p + d == q)
        });
        return Ok(same.then_some(delta));
    };
    let step = delta.as_f64();
    let narrow = matches!(a.num_dtype(), DType::Float(FloatTy::F32));
    let same = (0..x.len()).all(|i| {
        let label = x.get(i).as_f64();
        let shifted = if narrow {
            (label as f32 + step as f32) as f64
        } else {
            label + step
        };
        let tolerance = 4.0 * eps(width) * (label.abs() + step.abs());
        (y.get(i).as_f64() - shifted).abs() <= tolerance
    });
    Ok(same.then_some(delta))
}

/// `_shift_cell_edge`: an edge moved by `delta`, an integer edge promoted
/// where its dtype cannot hold the result.
fn shift_cell_edge(edge: &Coord, delta: Num, limit: usize) -> Result<Coord> {
    // edges given beside the limit may be text
    let Coord::Numeric(e) = edge else {
        return Err(Error::coord(
            "String coordinates do not support limit updates.",
        ));
    };
    if let DType::Int(ty) = e.num_dtype() {
        return shift_ints(e, *ty, delta, limit);
    }
    let mut low = (e.min()? + delta)?;
    if low.is_null() && low.is_time() {
        // a null time limit leaves the edge's labels, unit and all; a NaN
        // one updates an empty edge into floats, as numpy promotes it
        return Ok(edge.clone());
    }
    if let Num::Time(_, ty) = low {
        // a time bound is read in nanoseconds (`get_compatible_values`)
        low = low.cast(NumTy::Time(TimeTy::ns(ty.delta)));
    }
    let all = Request {
        min: Some(Some(low)),
        limit,
        ..Request::default()
    };
    request::update(e, &all, &all)
}

/// Python's `int(x)` of an integer edge's limit, which an empty edge
/// states as given (a float, NaN or infinite).
fn int_of(value: Num) -> Result<Num> {
    if let Some(i) = value.int_value() {
        return Ok(Num::PyInt(i));
    }
    cut(value.as_f64()).map(Num::PyInt)
}

/// Python's `int(x)`.
pub fn cut(x: f64) -> Result<i128> {
    if x.is_nan() {
        return Err(Error::value("cannot convert float NaN to integer"));
    }
    if x.is_infinite() {
        let msg = "cannot convert float infinity to integer";
        return Err(Error::new(Kind::Overflow, msg, vec![]));
    }
    Ok(x.trunc() as i128)
}

fn shift_ints(e: &Arc<NumericCoord>, ty: IntTy, delta: Num, limit: usize) -> Result<Coord> {
    let add = |v: Num| item(v) + delta;
    let (low, high) = ((int_of(e.min()?)? + delta)?, (int_of(e.max()?)? + delta)?);
    let fits = |v: Num| match v.int_value() {
        Some(i) => ty.holds(i),
        None => v.as_f64() >= ty.min() as f64 && v.as_f64() <= ty.max() as f64,
    };
    let whole = delta.int_value().or_else(|| {
        let f = delta.as_f64();
        (f.fract() == 0.0 && f.is_finite()).then_some(f as i128)
    });
    if let (true, Some(whole), true) = (e.evenly_sampled(), whole, fits(low) && fits(high)) {
        return Ok(Coord::Numeric(change::shifted(e, Num::PyInt(whole))?));
    }
    let values = e
        .labels()?
        .nums()
        .map(add)
        .collect::<std::result::Result<Vec<Num>, _>>()?;
    // np.asarray of the sums: numpy scalars keep their dtype; Python ints
    // are int64, uint64 past it (the two together float64), objects past
    // both, which dasrust refuses; Python floats float64
    let typed = values
        .iter()
        .find(|v| !matches!(v, Num::PyInt(_) | Num::PyFloat(_)));
    let fits = |v: &Num| {
        v.int_value()
            .map(|i| (IntTy::I64.holds(i), IntTy::U64.holds(i)))
    };
    let dtype = if let Some(v) = typed {
        v.dtype()
    } else if values.iter().any(|v| fits(v) == Some((false, false))) {
        return Err(crate::coords::lattice::overflow());
    } else if values.iter().all(|v| matches!(fits(v), Some((true, _)))) {
        DType::I64
    } else if values.iter().all(|v| fits(v) == Some((false, true))) {
        DType::Int(IntTy::U64)
    } else {
        DType::F64
    };
    let column = Column::from_nums(&dtype, values).expect("sums of a numeric dtype");
    let store = Arc::new(stored(&column, &crate::values::CoordDType::native(dtype)));
    let out = build::from_data(store, None, Snap::Exact, e.units.clone(), None, limit)?;
    Ok(Coord::Numeric(out))
}

/// One update's coordinates by name, in order, before they are read again.
struct Pending(Vec<Input>);

impl Pending {
    fn set(&mut self, input: Input) {
        match self.0.iter_mut().find(|i| i.name == input.name) {
            Some(slot) => *slot = input,
            None => self.0.push(input),
        }
    }

    fn get(&self, name: &str) -> Option<&Input> {
        self.0.iter().find(|i| i.name == name)
    }

    fn remove(&mut self, name: &str) {
        self.0.retain(|i| i.name != name);
    }
}

/// `update` (and `_update_grid`, through `grid`).
pub fn update(cm: &Arc<CoordManager>, change: Update, limit: usize) -> Result<Arc<CoordManager>> {
    let Update {
        adds,
        mut drops,
        limits,
        grid,
    } = change;
    let grid_edges: Vec<String> = grid
        .iter()
        .flat_map(|d| cm.cell_edges(d).into_iter().flatten())
        .collect();
    let cm = drop_coords(cm, &grid_edges)?.0;
    let adds: Vec<Input> = adds
        .into_iter()
        .filter(|i| !grid_edges.contains(&i.name))
        .collect();
    let (added, dims) = coord_dim_map(&adds, &cm.dims, limit)?;
    let mut given = Pending(adds);
    let given_names: Vec<String> = given.0.iter().map(|i| i.name.clone()).collect();
    // a replacement that only translates labels translates their cells
    for dim in cm.dims.iter() {
        let Some(new) = added.iter().find(|e| e.name == *dim) else {
            continue;
        };
        let Some(edges) = cm.cell_edges(dim) else {
            continue;
        };
        if edges
            .iter()
            .any(|n| given_names.contains(n) || drops.contains(n))
        {
            continue;
        }
        let old = &cm.require(dim)?.coord;
        let Some(delta) = translation_delta(old, &new.coord)? else {
            drops.extend(edges);
            continue;
        };
        let units = old.units().cloned();
        let relabelled = match &new.coord {
            Coord::Numeric(c) if c.units != units => Coord::Numeric(change::with_units(c, units)?),
            other => other.clone(),
        };
        given.set(super::reshape::nested(dim, new.dims.clone(), relabelled));
        for name in edges {
            let edge = cm.require(&name)?;
            let shifted = shift_cell_edge(&edge.coord, delta, limit)?;
            given.set(super::reshape::nested(&name, edge.dims.clone(), shifted));
        }
    }
    let resized = resized_drops(&cm, &added)?;
    warn_resized(&cm, &added, &resized, &given, &drops)?;
    let mut gone = drops.clone();
    gone.extend(resized);
    let (kept, _) = drop_coords(&cm, &gone)?;
    let mut out = Pending(kept.entries.iter().map(Input::of).collect());
    for input in given.0 {
        if !drops.contains(&input.name) {
            out.set(input);
        }
    }
    for lim in limits {
        move_limit(&mut out, lim, limit)?;
    }
    let dims: Vec<String> = dims.into_iter().filter(|d| !drops.contains(d)).collect();
    let shape = (cm.scalar && dims.is_empty()).then(Vec::new);
    get_coord_manager(&out.0, Some(dims), shape, &[], limit).map(Arc::new)
}

/// The coordinates riding each dimension whose replacement changed its
/// length (`_get_dim_change_drop`).
fn resized_drops(cm: &CoordManager, added: &[super::Entry]) -> Result<Vec<String>> {
    let mut out = vec![];
    for entry in added {
        if !cm.dims.contains(&entry.name) {
            continue;
        }
        if entry.dims.len() != 1 {
            return Err(Error::assertion("only dealing with 1D dimensions"));
        }
        if entry.coord.length()? == cm.require(&entry.name)?.coord.length()? {
            continue;
        }
        for e in &cm.entries {
            if e.dims.contains(&entry.name) {
                out.push(e.name.clone());
            }
        }
    }
    Ok(out)
}

/// `_warn_resized`: a resized dimension's public riders lost, not replaced.
fn warn_resized(
    cm: &CoordManager,
    added: &[super::Entry],
    dropped: &[String],
    given: &Pending,
    drops: &[String],
) -> Result<()> {
    for dim in &cm.dims {
        let Some(new) = added.iter().find(|e| e.name == *dim) else {
            continue;
        };
        if new.coord.length()? == cm.require(dim)?.coord.length()? {
            continue;
        }
        let edges = cm.cell_edges(dim);
        let skip = |x: &String| {
            x == dim
                || given.get(x).is_some()
                || drops.contains(x)
                || edges.as_ref().is_some_and(|e| e.contains(x))
                || x.starts_with('_')
        };
        let names: Vec<String> = dropped
            .iter()
            .filter(|x| cm.require(x).is_ok_and(|e| e.dims.contains(dim)) && !skip(x))
            .cloned()
            .collect();
        if !names.is_empty() {
            warn_dropped(dim, &names, "Changing the length of");
        }
    }
    Ok(())
}

/// One `{dim}_{attr}` key applied to the coordinate as it now stands, its
/// cell edges moved with it (or dropped, for a step).
fn move_limit(out: &mut Pending, lim: Limit, limit: usize) -> Result<()> {
    let input = out
        .get(&lim.target)
        .ok_or_else(|| Error::new(Kind::Key, "{}", vec![lim.target.as_str().into()]))?
        .clone();
    let (dims, coord) = unpacked(&input)?;
    let new = match &coord {
        Coord::Numeric(c) => request::update(c, &lim.all, &lim.changed)?,
        Coord::Text(_) if request_is_empty(&lim.changed) => coord.clone(),
        Coord::Text(_) => {
            return Err(Error::coord(
                "String coordinates do not support limit updates.",
            ));
        }
    };
    out.set(super::reshape::nested(&lim.target, dims, new.clone()));
    let edges = [
        format!("{}_start", lim.target),
        format!("{}_stop", lim.target),
    ];
    if !edges.iter().all(|e| out.get(e).is_some()) {
        return Ok(());
    }
    if lim.attr == Attr::Step {
        edges.iter().for_each(|e| out.remove(e));
        return Ok(());
    }
    let (Some(now), Some(was)) = (new.min()?, coord.min()?) else {
        return Ok(());
    };
    let delta = (now - was)?;
    for name in edges {
        let (dims, coord) = unpacked(out.get(&name).expect("both edges are present"))?;
        let shifted = shift_cell_edge(&coord, delta, limit)?;
        out.set(super::reshape::nested(&name, dims, shifted));
    }
    Ok(())
}

/// An update's `(dims, coord)`, unpacked as dascore unpacks it.
fn unpacked(input: &Input) -> Result<(Vec<String>, Coord)> {
    match (&input.form, &input.coord) {
        (Form::Nested { dims, .. }, Some(coord)) => Ok((dims.clone(), coord.clone())),
        _ => Err(Error::value("too many values to unpack (expected 2)")),
    }
}

/// Whether an update request asks for nothing.
fn request_is_empty(req: &Request) -> bool {
    req.min.is_none() && req.max.is_none() && req.step.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::string::StringCoord;
    use crate::values::Store;

    #[test]
    fn a_limit_moves_no_text_edge() {
        let bytes: Vec<u8> = "ab"
            .chars()
            .flat_map(|c| (c as u32).to_le_bytes())
            .collect();
        let store = Arc::new(Store::new(DType::Str(1), false, vec![2], bytes));
        let edge = Coord::Text(Arc::new(StringCoord::new(store).expect("text")));
        let refused = shift_cell_edge(&edge, Num::PyInt(1), 100).expect_err("text");
        assert_eq!(refused.kind, Kind::Coord);
    }

    #[test]
    fn an_empty_edges_limit_is_an_int_as_python_takes_one() {
        assert!(matches!(int_of(Num::f64(2.7)), Ok(Num::PyInt(2))));
        assert!(matches!(int_of(Num::f64(-2.7)), Ok(Num::PyInt(-2))));
        let infinite = int_of(Num::f64(f64::INFINITY)).expect_err("infinite");
        assert_eq!(infinite.kind, Kind::Overflow);
        assert_eq!(
            int_of(Num::f64(f64::NAN)).expect_err("NaN").kind,
            Kind::Value
        );
    }
}
