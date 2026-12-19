//! One output of a merge, assembled from its members as dascore's
//! assembler joins them: each member cut to its window, the members in
//! the order their coordinate runs, put in the first one's dimension
//! order, their data joined lazily along the dimension, their coordinates
//! merged (`merge_coord_managers`) and their attrs combined.

use std::sync::Arc;

use dasrust_core::assemble::Planned;
use dasrust_core::coords::Coord;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query;
use dasrust_core::coords::request::{Item, concat_items};
use dasrust_core::coords::string::StringCoord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::build::{Input, get_coord_manager};
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::plan::output::Member;
use dasrust_core::relation::defs::Bound;

use super::{attrs, grid};
use crate::attrs::Attrs;
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::select::{End, Range};

/// Output `output` of the plan, its members taken from `patches`, which
/// the plan's rows are in order.
pub(crate) fn assembled(plan: &Planned, output: usize, patches: &[Patch]) -> Result<Patch> {
    let members = &plan.members[output];
    let mut ordered = vec![];
    for k in plan.order(output) {
        ordered.push(trimmed(plan, &members[k], &patches[members[k].row])?);
    }
    let one = match <[Patch; 1]>::try_from(ordered) {
        Ok([one]) => one,
        Err(ordered) => merged(&plan.dim, ordered)?,
    };
    grid::placed(plan, output, one)
}

/// A member as the assembler loads it (`_load_trimmed_patch`): in the
/// units the plan states it in, cut to its window where planning cut its
/// row.
fn trimmed(plan: &Planned, m: &Member, patch: &Patch) -> Result<Patch> {
    let dim = plan.dim.as_str();
    let coord = patch.coords().entry(dim).map(|e| &e.coord);
    if let (Some(planned), Some(own)) = (&m.units, coord.and_then(Coord::units))
        && planned != own
    {
        let why = format!("a member's {dim:?} in {own:?} would be converted to {planned:?}");
        return Err(Error::unmerged(why));
    }
    let labelled = coord.is_some_and(|c| c.shape().iter().product::<usize>() > 0);
    let Some((lo, hi)) = plan.window(m).filter(|_| labelled) else {
        return Ok(patch.clone());
    };
    let time = plan.time(m);
    let range = Range::new(end(lo, time, dim)?, end(hi, time, dim)?);
    patch.select(&[(dim, range.into())])
}

/// A window's end as a range end: a time or a duration for ticks, a float
/// for a number.
fn end(bound: Bound, time: Option<bool>, dim: &str) -> Result<End> {
    Ok(match bound {
        Bound::Num(x) => End::Float(x),
        Bound::Ticks(t) if time == Some(true) => End::Time(t),
        Bound::Ticks(t) => End::Duration(t),
        Bound::Str(_) => {
            let why = format!("its members are cut along {dim:?}, which holds text");
            return Err(Error::unmerged(why));
        }
    })
}

/// Members, in the order their coordinate runs, merged into one patch
/// (`merge_patches`): each in the first one's dimension order, of one
/// dtype; their coordinates merged, their data joined in that order, their
/// attrs combined. The planner has refused members whose attrs, data
/// units among them, differ.
fn merged(dim: &str, members: Vec<Patch>) -> Result<Patch> {
    let dims: Vec<&str> = members[0].dims().iter().map(String::as_str).collect();
    let members = (members.iter())
        .map(|p| match p.dims() == members[0].dims() {
            true => Ok(p.clone()),
            false => p.transpose(&dims),
        })
        .collect::<Result<Vec<Patch>>>()?;
    let dtype = members[0].dtype();
    if let Some(other) = members.iter().find(|p| p.dtype() != dtype) {
        let why = format!(
            "its members hold data of {} and {}, which would be promoted",
            dtype.name(),
            other.dtype().name()
        );
        return Err(Error::unmerged(why));
    }
    let axis = members[0].coords().axis(dim)?;
    let order = data_order(&members, dim)?;
    let mut offsets = vec![0; members.len()];
    let mut offset = 0;
    for &k in &order {
        offsets[k] = offset;
        offset += members[k].shape()[axis];
    }
    let parts: Vec<&Data> = order.iter().map(|&k| members[k].data()).collect();
    let data = Data::joined(&parts, axis)?;
    let coords = merged_coords(dim, &members)?;
    let held: Vec<&Attrs> = members.iter().map(Patch::attrs).collect();
    let attrs = attrs::combined(&held, dim, &offsets)?;
    Patch::new(data, coords, attrs)
}

/// The order members' data join in (`_order`): by their first label along
/// `dim`, from the top where any runs down; ties keep their order.
fn data_order(members: &[Patch], dim: &str) -> Result<Vec<usize>> {
    let mut minima = vec![];
    let mut down = false;
    for p in members {
        let coord = p.coords().coord(dim)?;
        let Coord::Numeric(c) = coord else {
            let why = format!("its members' {dim:?} holds text");
            return Err(Error::unmerged(why));
        };
        down |= c.reverse_sorted()?;
        minima.push(c.min()?);
    }
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_by(|&a, &b| {
        let o = minima[a]
            .compare(minima[b])
            .unwrap_or(std::cmp::Ordering::Equal);
        if down { o.reverse() } else { o }
    });
    Ok(order)
}

/// The members' coordinates merged along `dim` (`merge_coord_managers`
/// under `conflict="raise"`), in the first member's order: those not every
/// member holds on the same dimensions left out, each other one equal
/// across the members, and the dimension's joined (`concat_coords`). A
/// coordinate riding the dimension beside it is not joined here.
fn merged_coords(dim: &str, members: &[Patch]) -> Result<CoordManager> {
    let first = members[0].coords();
    let held = |p: &Patch, e: &Entry| {
        p.coords()
            .entry(&e.name)
            .filter(|o| o.dims == e.dims)
            .cloned()
    };
    let shared =
        (first.entries.iter()).filter(|e| members[1..].iter().all(|p| held(p, e).is_some()));
    let mut inputs = vec![];
    for e in shared {
        if e.name == dim {
            inputs.push(Input::of(&Entry {
                coord: Coord::Numeric(joined(dim, members)?),
                ..e.clone()
            }));
            continue;
        }
        if e.dims.iter().any(|d| d == dim) {
            let why = format!("{:?} rides {dim:?}, and would be joined beside it", e.name);
            return Err(Error::unmerged(why));
        }
        for p in &members[1..] {
            if !held(p, e).is_some_and(|o| same(&o.coord, &e.coord)) {
                return Err(unequal(&e.name, first.dims.contains(&e.name)));
            }
        }
        inputs.push(Input::of(e));
    }
    let dims = first.dims.clone();
    Ok(get_coord_manager(
        &inputs,
        Some(dims),
        None,
        &[],
        MAX_INDEX_RUNS,
    )?)
}

/// The members' coordinates along `dim` joined in their order, each in
/// turn (`concat_coords`); a join the engine cannot make is declined,
/// which dascore makes of the labels themselves.
fn joined(dim: &str, members: &[Patch]) -> Result<Arc<NumericCoord>> {
    let items = (members.iter())
        .map(|p| Ok(Item::Coord(p.coords().coord(dim)?.clone())))
        .collect::<Result<Vec<Item>>>()?;
    concat_items(items).map_err(|e| match e.kind {
        Kind::Coord => {
            let why = format!("its members' {dim:?} join as no coordinate, but as their labels");
            Error::unmerged(why)
        }
        _ => e.into(),
    })
}

/// Whether two coordinates are equal, as dascore's `==` compares them; a
/// pair it cannot compare is not.
fn same(a: &Coord, b: &Coord) -> bool {
    match (a, b) {
        (Coord::Numeric(x), Coord::Numeric(y)) => {
            Arc::ptr_eq(x, y) || query::equal(x, y).unwrap_or(false)
        }
        (Coord::Text(x), Coord::Text(y)) => {
            let width = |c: &StringCoord| (c.store.dtype.clone(), c.store.big_endian);
            width(x) == width(y) && x.shape() == y.shape() && x.values() == y.values()
        }
        _ => false,
    }
}

/// dascore's refusal of a coordinate the members hold differently.
fn unequal(name: &str, dimension: bool) -> Error {
    let message = match dimension {
        true => format!(
            "Non merging coordinates {name} are not equal. {name} is a dimension, so no \
             conflict policy can merge the coordinate managers."
        ),
        false => format!(
            "Non merging coordinates {name} are not equal. Coordinate managers cannot be \
             merged. Try using spool.chunk with conflict='drop'."
        ),
    };
    CoreError::text(Kind::CoordMerge, message).into()
}
