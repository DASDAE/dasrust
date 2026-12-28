//! Manager changes that keep the coordinates as they are or index them:
//! renaming, transposing, dropping, squeezing, sorting, snapping, flipping,
//! decimating and broadcasting.

use std::sync::Arc;

use crate::coords::Coord;
use crate::coords::index::Slice;
use crate::coords::numeric::NumericCoord;
use crate::coords::query;
use crate::error::{Arg, Error, Kind, Result};
use crate::manager::build::{Form, Input};
use crate::manager::index::{Item, Key, index_coord};
use crate::manager::update::{self, Update};
use crate::manager::{CoordManager, Entry};
use crate::units;
use crate::values::text::{py_ints, py_list, py_repr, py_tuple};

/// A manager of these entries with the dims and scalar flag of `cm`.
fn with_entries(
    cm: &CoordManager,
    dims: Vec<String>,
    entries: Vec<Entry>,
) -> Result<Arc<CoordManager>> {
    CoordManager::new(dims, entries, cm.scalar).map(Arc::new)
}

/// `rename_coord`: each name moved to its new one; a dimension's renaming
/// renames its cell edges and every coordinate's association with it.
pub fn rename(cm: &Arc<CoordManager>, pairs: &[(String, String)]) -> Result<Arc<CoordManager>> {
    let mut pairs = pairs.to_vec();
    for dim in &cm.dims {
        let Some((_, new)) = pairs.iter().find(|(old, _)| old == dim).cloned() else {
            continue;
        };
        for (edge, side) in cm
            .cell_edges(dim)
            .into_iter()
            .flatten()
            .zip(["start", "stop"])
        {
            if !pairs.iter().any(|(old, _)| *old == edge) {
                pairs.push((edge, format!("{new}_{side}")));
            }
        }
    }
    let mut dims = cm.dims.clone();
    let mut entries = cm.entries.clone();
    for (old, new) in &pairs {
        if old == new {
            continue;
        }
        if let Some(at) = dims.iter().position(|d| d == old) {
            dims[at] = new.clone();
            for entry in &mut entries {
                for d in &mut entry.dims {
                    if d == old {
                        *d = new.clone();
                    }
                }
            }
        }
        let at = entries
            .iter()
            .position(|e| e.name == *old)
            .ok_or_else(|| Error::new(Kind::Key, "{}", vec![old.into()]))?;
        let mut entry = entries.remove(at);
        entry.name = new.clone();
        match entries.iter_mut().find(|e| e.name == *new) {
            Some(existing) => *existing = entry,
            None => entries.push(entry),
        }
    }
    with_entries(cm, dims, entries)
}

/// A transpose's dimensions as Python shows the tuple given (None is `...`).
fn shown(dims: &[Option<String>]) -> String {
    let items: Vec<String> = dims
        .iter()
        .map(|d| d.as_deref().map_or("Ellipsis".to_string(), py_repr))
        .collect();
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", items.join(", "))
}

/// `transpose`: the dimensions in a new order, `...` (None) standing for
/// those not named; none given reverses them.
pub fn transpose(cm: &Arc<CoordManager>, given: &[Option<String>]) -> Result<Arc<CoordManager>> {
    let new: Vec<Option<String>> = if given.is_empty() {
        cm.dims.iter().rev().cloned().map(Some).collect()
    } else {
        given.to_vec()
    };
    let distinct = new.iter().enumerate().all(|(i, d)| !new[..i].contains(d));
    if !distinct {
        let msg = "Transpose cannot use duplicate dimensions or ... more than once.";
        return Err(Error::parameter(msg));
    }
    let mut rest = cm.dims.clone();
    for name in new.iter().flatten() {
        let at = rest
            .iter()
            .position(|d| d == name)
            .ok_or_else(|| Error::value("list.remove(x): x not in list"))?;
        rest.remove(at);
    }
    let mut dims = vec![];
    for d in &new {
        match d {
            Some(name) => dims.push(name.clone()),
            None => dims.extend(rest.iter().cloned()),
        }
    }
    let mut a = dims.clone();
    let mut b = cm.dims.clone();
    a.sort();
    a.dedup();
    b.sort();
    b.dedup();
    if a != b {
        let template = "You must specify all dimensions in a transpose operation or use ... \
                        You passed {} but dimensions are {}";
        let args = vec![shown(&new).into(), py_tuple(&cm.dims).into()];
        return Err(Error::new(Kind::Parameter, template, args));
    }
    if dims == cm.dims {
        return Ok(cm.clone());
    }
    with_entries(cm, dims, cm.entries.clone())
}

/// `set_dims`: dimensions replaced by coordinates of their length.
pub fn set_dims(cm: &Arc<CoordManager>, pairs: &[(String, String)]) -> Result<Arc<CoordManager>> {
    let mut dims = cm.dims.clone();
    for (old, new) in pairs {
        let (Some(at), Some(replacement)) = (dims.iter().position(|d| d == old), cm.entry(new))
        else {
            let template = "{} is not a dimension or {} is not a coordinate.";
            return Err(Error::new(
                Kind::Coord,
                template,
                vec![old.into(), new.into()],
            ));
        };
        let current = &cm.require(old)?.coord;
        let fits = current.shape() == replacement.coord.shape() && replacement.coord.ndim() == 1;
        if !fits {
            let template =
                "New coordinate {} with a shape of {} does not match the shape of {} ({})";
            let args = vec![
                Arg::Coord(Arc::new(replacement.coord.clone())),
                py_ints(replacement.coord.shape()).into(),
                Arg::Coord(Arc::new(current.clone())),
                py_ints(current.shape()).into(),
            ];
            return Err(Error::new(Kind::Coord, template, args));
        }
        dims[at] = new.clone();
    }
    let mut entries = cm.entries.clone();
    for entry in &mut entries {
        for d in &mut entry.dims {
            if let Some(at) = cm.dims.iter().position(|x| x == d) {
                *d = dims[at].clone();
            }
        }
    }
    with_entries(cm, dims, entries)
}

/// `drop_coords`: the coordinates named, and those riding a dimension
/// named; for each dimension, whether the data's axis is emptied. None
/// where nothing is dropped.
pub fn drop_coords(
    cm: &Arc<CoordManager>,
    names: &[String],
) -> Result<(Arc<CoordManager>, Option<Vec<bool>>)> {
    if !names.iter().any(|n| cm.entry(n).is_some()) {
        return Ok((cm.clone(), None));
    }
    let riding: Vec<&String> = cm
        .entries
        .iter()
        .filter(|e| e.dims.iter().any(|d| names.contains(d)))
        .map(|e| &e.name)
        .collect();
    let gone = |n: &String| names.contains(n) || riding.contains(&n);
    let entries = cm
        .entries
        .iter()
        .filter(|e| !gone(&e.name))
        .cloned()
        .collect();
    let dims = cm
        .dims
        .iter()
        .filter(|d| !riding.contains(d))
        .cloned()
        .collect();
    let emptied = cm.dims.iter().map(|d| names.contains(d)).collect();
    Ok((with_entries(cm, dims, entries)?, Some(emptied)))
}

/// The coordinates named with an underscore, dimensions apart.
pub fn private_names(cm: &CoordManager) -> Vec<String> {
    cm.names()
        .into_iter()
        .filter(|n| n.starts_with('_') && !cm.dims.contains(n))
        .collect()
}

/// The coordinates riding no dimension.
pub fn disassociated_names(cm: &CoordManager) -> Vec<String> {
    cm.entries
        .iter()
        .filter(|e| e.dims.is_empty())
        .map(|e| e.name.clone())
        .collect()
}

/// `squeeze`: dimensions of length one or less (those named, else all)
/// dropped.
pub fn squeeze(cm: &Arc<CoordManager>, given: Option<Vec<String>>) -> Result<Arc<CoordManager>> {
    let names = match given {
        Some(names) => names,
        None => {
            let mut out = vec![];
            for d in &cm.dims {
                if cm.require(d)?.coord.length()? <= 1 {
                    out.push(d.clone());
                }
            }
            out
        }
    };
    let bad: Vec<&String> = names.iter().filter(|n| !cm.dims.contains(n)).collect();
    if !bad.is_empty() {
        let template = "The following dims cannot be dropped because they don't exist in \
                        the coordinate manager {}";
        return Err(Error::new(
            Kind::Coord,
            template,
            vec![Arg::Difference(names.clone(), cm.dims.clone())],
        ));
    }
    for name in &names {
        if cm.require(name)?.coord.length()? > 1 {
            let template = "cant squeeze dim {} because it has non-zero length";
            return Err(Error::new(Kind::Coord, template, vec![name.into()]));
        }
    }
    if names.is_empty() {
        return Ok(cm.clone());
    }
    Ok(drop_coords(cm, &names)?.0)
}

/// `disassociate_coord`: the coordinates named, riding nothing; a
/// dimension's riders not named are dropped.
pub fn disassociate(
    cm: &Arc<CoordManager>,
    names: &[String],
    limit: usize,
) -> Result<Arc<CoordManager>> {
    let inputs = names
        .iter()
        .map(|n| {
            let coord = cm.require(n)?.coord.clone();
            Ok(nested(n, vec![], coord))
        })
        .collect::<Result<Vec<_>>>()?;
    let (dropped, _) = drop_coords(cm, names)?;
    update::update(&dropped, Update::adding(inputs), limit)
}

/// An input `name: (dims, coord)`.
pub fn nested(name: &str, dims: Vec<String>, coord: Coord) -> Input {
    Input {
        name: name.to_string(),
        form: Form::Nested {
            dims,
            shape: coord.shape().to_vec(),
        },
        coord: Some(coord),
    }
}

/// `coord.index(indexer, axis)` of a slice: the slice itself on axis 0.
fn on_axis(coord: &Coord, slice: Slice, axis: usize, limit: usize) -> Result<Coord> {
    let item = if axis == 0 {
        Item::Plain(slice)
    } else {
        let mut keys = vec![Key::ALL; coord.ndim()];
        keys[axis] = Key::Slice(slice);
        Item::Tuple(keys)
    };
    index_coord(coord, &item, limit)
}

/// `decimate(dim=step)`: every coordinate on the dimension takes every
/// step-th sample.
pub fn decimate(
    cm: &Arc<CoordManager>,
    given: &[(String, i64)],
    limit: usize,
) -> Result<Arc<CoordManager>> {
    let [(dim, step)] = given else {
        return Err(Error::assertion(""));
    };
    if !cm.dims.contains(dim) {
        return Err(Error::assertion(""));
    }
    let slice = Slice {
        step: Some(*step),
        ..Slice::ALL
    };
    let mut inputs = vec![];
    for entry in &cm.entries {
        if let Some(axis) = entry.dims.iter().position(|d| d == dim) {
            let coord = on_axis(&entry.coord, slice, axis, limit)?;
            inputs.push(nested(&entry.name, entry.dims.clone(), coord));
        }
    }
    update::update(cm, Update::adding(inputs), limit)
}

/// `flip`: 1-D coordinates reversed, and whatever rides a flipped
/// dimension reversed along it.
pub fn flip(cm: &Arc<CoordManager>, names: &[String], limit: usize) -> Result<Arc<CoordManager>> {
    let back = Slice {
        step: Some(-1),
        ..Slice::ALL
    };
    let mut out: Vec<(String, Vec<String>, Coord)> = vec![];
    let set = |out: &mut Vec<(String, Vec<String>, Coord)>, name: &str, dims, coord| match out
        .iter_mut()
        .find(|(n, _, _)| n == name)
    {
        Some(slot) => slot.2 = coord,
        None => out.push((name.to_string(), dims, coord)),
    };
    let riding = cm.dim_to_coord_map();
    let mut seen: Vec<&String> = vec![];
    for name in names {
        if seen.contains(&name) {
            continue;
        }
        seen.push(name);
        let coord = cm.coord(name)?;
        if coord.ndim() != 1 {
            let msg = "CoordManager can only flip 1D coords directly. Flipping associated \
                       dimensions will flip multidimensional coords.";
            return Err(Error::coord(msg));
        }
        let dims = cm.require(name)?.dims.clone();
        set(&mut out, name, dims, on_axis(coord, back, 0, limit)?);
        for (_, riders) in riding.iter().filter(|(dim, _)| dim == name) {
            for rider in riders.iter().filter(|r| *r != name) {
                let current = match out.iter().find(|(n, _, _)| n == rider) {
                    Some((_, _, c)) => c.clone(),
                    None => cm.coord(rider)?.clone(),
                };
                let dims = cm.require(rider)?.dims.clone();
                let axis = dims.iter().position(|d| d == name).unwrap_or(0);
                set(&mut out, rider, dims, on_axis(&current, back, axis, limit)?);
            }
        }
    }
    let inputs = out.into_iter().map(|(n, d, c)| nested(&n, d, c)).collect();
    update::update(cm, Update::adding(inputs), limit)
}

/// `make_broadcastable_to`, given the shape numpy broadcasts to: each
/// dimension shorter than it grows, as a blank, where it is one (or
/// coordinates may be dropped).
pub fn broadcast(
    cm: &Arc<CoordManager>,
    target: &[usize],
    drop: bool,
    limit: usize,
) -> Result<Arc<CoordManager>> {
    let mut inputs = vec![];
    for (axis, (current, new)) in cm
        .shape()?
        .into_iter()
        .zip(target.iter().copied())
        .enumerate()
    {
        if current >= new {
            continue;
        }
        let name = cm
            .dims
            .get(axis)
            .ok_or_else(|| Error::new(Kind::Index, "tuple index out of range", vec![]))?;
        if !(cm.coord(name)?.partial() || drop) {
            let template = "Cannot broadcast non-empty coord {} to shape {}.";
            return Err(Error::new(
                Kind::PatchBroadcast,
                template,
                vec![name.into(), new.into()],
            ));
        }
        let blank = NumericCoord::blank(vec![current.max(new)], None, None, None, None, None)?;
        inputs.push(Input {
            name: name.clone(),
            form: Form::Simple,
            coord: Some(Coord::Numeric(Arc::new(blank))),
        });
    }
    update::update(cm, Update::adding(inputs), limit)
}

/// `sort`'s checks, and the coordinates (those named, else the
/// dimensions) not already in the order asked for.
pub fn sort_plan(
    cm: &CoordManager,
    given: Option<Vec<String>>,
    reverse: bool,
) -> Result<Vec<String>> {
    let names = given.unwrap_or_else(|| cm.dims.clone());
    let dims = names
        .iter()
        .map(|n| cm.require(n).map(|e| e.dims.clone()))
        .collect::<Result<Vec<_>>>()?;
    let wide: Vec<&String> = names
        .iter()
        .zip(&dims)
        .filter(|(_, d)| d.len() > 1)
        .map(|(n, _)| n)
        .collect();
    if !wide.is_empty() {
        let template = "cannot simultaneously sort coordinate(s) {} because they are \
                        associated with more than one dimension.";
        return Err(Error::new(
            Kind::CoordSort,
            template,
            vec![py_list(&wide).into()],
        ));
    }
    let flat: Vec<&String> = dims.iter().flatten().collect();
    let shared = flat.iter().enumerate().any(|(i, d)| flat[..i].contains(d));
    if names.len() != 1 && shared {
        let template = "cannot merge {} because they share a dimension";
        return Err(Error::new(
            Kind::CoordSort,
            template,
            vec![py_tuple(&names).into()],
        ));
    }
    let mut out: Vec<String> = vec![];
    for name in &names {
        let coord = &cm.require(name)?.coord;
        let done = if reverse {
            coord.reverse_sorted()?
        } else {
            coord.sorted()?
        };
        if !done && !out.contains(name) {
            if cm.require(name)?.dims.is_empty() {
                return Err(Error::new(Kind::Index, "tuple index out of range", vec![]));
            }
            out.push(name.clone());
        }
    }
    Ok(out)
}

/// `sort` applied: each coordinate sorted (with its indexer), the
/// coordinates riding its dimension indexed alike; with the data axis each
/// indexer applies to.
pub fn sorted(
    cm: &Arc<CoordManager>,
    results: Vec<(String, Coord, Key)>,
    limit: usize,
) -> Result<(Arc<CoordManager>, Vec<usize>)> {
    let mut entries = cm.entries.clone();
    let mut axes = vec![];
    for (name, coord, key) in results {
        let dim = cm
            .require(&name)?
            .dims
            .first()
            .cloned()
            .ok_or_else(|| Error::new(Kind::Index, "tuple index out of range", vec![]))?;
        axes.push(cm.axis(&dim)?);
        for entry in entries.iter_mut() {
            if entry.name == name {
                entry.coord = coord.clone();
                continue;
            }
            let Some(at) = entry.dims.iter().position(|d| *d == dim) else {
                continue;
            };
            let mut keys = vec![Key::ALL; entry.coord.ndim()];
            keys[at] = key.clone();
            entry.coord = index_coord(&entry.coord, &Item::Tuple(keys), limit)?;
        }
    }
    Ok((with_entries(cm, cm.dims.clone(), entries)?, axes))
}

/// `snap` applied to sorted coordinates: those its snap changed replace
/// theirs, a dimension's cell edges dropped.
pub fn snapped(
    cm: &Arc<CoordManager>,
    results: Vec<(String, Coord)>,
    limit: usize,
) -> Result<Arc<CoordManager>> {
    let mut inputs = vec![];
    let mut grid = vec![];
    for (name, coord) in results {
        let entry = cm.require(&name)?;
        if coord.same(&entry.coord) {
            continue;
        }
        if cm.dims.contains(&name) {
            grid.push(name.clone());
        }
        inputs.push(nested(&name, entry.dims.clone(), coord));
    }
    if inputs.is_empty() {
        return Ok(cm.clone());
    }
    let change = Update {
        grid,
        ..Update::adding(inputs)
    };
    update::update(cm, change, limit)
}

/// `_replace_coords`: these coordinates in place of theirs.
pub fn replaced(cm: &Arc<CoordManager>, new: Vec<(String, Coord)>) -> Result<Arc<CoordManager>> {
    if new.is_empty() {
        return Ok(cm.clone());
    }
    let mut entries = cm.entries.clone();
    for (name, coord) in new {
        let entry = entries
            .iter_mut()
            .find(|e| e.name == name)
            .ok_or_else(|| Error::new(Kind::Key, "{}", vec![name.as_str().into()]))?;
        entry.coord = coord;
    }
    with_entries(cm, cm.dims.clone(), entries)
}

/// `_with_cell_edge_units`: the coordinates a unit request names, a
/// dimension's cell edges added unless named; each with the name whose
/// units it takes.
pub fn unit_targets(cm: &CoordManager, names: &[String]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = names.iter().map(|n| (n.clone(), n.clone())).collect();
    for dim in names.iter().filter(|n| cm.dims.contains(n)) {
        for edge in cm.cell_edges(dim).into_iter().flatten() {
            if !out.iter().any(|(n, _)| *n == edge) {
                out.push((edge, dim.clone()));
            }
        }
    }
    out
}

/// `approx_equal` of two coordinates of either class.
fn approx_equal(a: &Coord, b: &Coord) -> Result<bool> {
    match (a, b) {
        (Coord::Numeric(x), Coord::Numeric(y)) => Ok(query::approx_equal(x, y)?),
        (Coord::Text(x), Coord::Text(y)) => Ok(x.shape() == y.shape() && x.values() == y.values()),
        _ => Ok(false),
    }
}

/// Whether two coordinates state the same units, or neither any: as text
/// where the core leaves them to pint.
fn units_match(a: &Coord, b: &Coord) -> bool {
    let (a, b) = (a.units().map(|u| &**u), b.units().map(|u| &**u));
    a == b || units::matched(a, b) == Some(true)
}

/// `equals`: dimensions as sets, the scalar flag, the public coordinates
/// and dimensions by name, each approximately equal, in the same units.
pub fn equals(a: &CoordManager, b: &CoordManager) -> Result<bool> {
    let set = |names: &[String]| {
        let mut out = names.to_vec();
        out.sort();
        out.dedup();
        out
    };
    if set(&a.dims) != set(&b.dims) || a.scalar != b.scalar {
        return Ok(false);
    }
    let public = |cm: &CoordManager| {
        let names: Vec<String> = cm
            .names()
            .into_iter()
            .filter(|n| cm.dims.contains(n) || !n.starts_with('_'))
            .collect();
        set(&names)
    };
    let names = public(a);
    if names != public(b) {
        return Ok(false);
    }
    for name in &names {
        let (x, y) = (a.coord(name)?, b.coord(name)?);
        if !units_match(x, y) || !approx_equal(x, y)? {
            return Ok(false);
        }
    }
    Ok(true)
}
