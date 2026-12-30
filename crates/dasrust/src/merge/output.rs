//! One output of a merge, assembled from its members as dascore's
//! assembler joins them: each member cut to its window, the members in
//! the order their coordinate runs, their data joined lazily along the
//! dimension, their coordinates merged (`merge_coord_managers`) and their
//! attrs combined. The planner puts members of other dimension orders,
//! units or text dimensions in other outputs, or refuses them.

use std::sync::Arc;

use dasrust_core::assemble::Planned;
use dasrust_core::coords::Coord;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query;
use dasrust_core::coords::string::StringCoord;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::build::{Input, get_coord_manager};
use dasrust_core::manager::{CoordManager, Entry};
use dasrust_core::plan::output::{Conflict, Member};
use dasrust_core::relation::defs::Bound;
use dasrust_core::units::{self};

use super::grid::{self, Regrid};
use super::{attrs, labels};
use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::patch::Patch;
use crate::select::{End, Range};

/// Output `output` of the plan, `member` making each member of a row of
/// the plan's; a merge declined names the output.
pub(crate) fn assembled(
    plan: &Planned,
    (output, regrid): (usize, &Regrid),
    member: impl Fn(&Member) -> Result<Patch>,
) -> Result<Patch> {
    let members = &plan.members[output];
    let order = plan.order(output);
    let made = || {
        let mut ordered = vec![];
        for &k in &order {
            let m = &members[k];
            ordered.push(trimmed(plan, m, &member(m)?)?);
        }
        match <[Patch; 1]>::try_from(ordered) {
            Ok([one]) => grid::placed(plan, output, one, regrid),
            Err(ordered) => merged(plan, (output, regrid), ordered),
        }
    };
    made().map_err(|e| match e {
        Error::Unmerged { why, output: None } => Error::Unmerged {
            why,
            output: member(&members[order[0]]).ok().as_ref().and_then(named),
        },
        other => other,
    })
}

/// An output named by its first member: its data id, and its station's
/// codes where it holds one of each, as a MiniSEED trace does.
fn named(first: &Patch) -> Option<String> {
    let id = match first.attrs().get("data_id") {
        Some(Value::Str(id)) if !id.is_empty() => Some(format!("data id {id:?}")),
        _ => None,
    };
    let code = |name: &str| match first.coords().entry(name).map(|e| &e.coord) {
        Some(Coord::Text(t)) if t.values().len() == 1 => Some(t.text(0)),
        _ => None,
    };
    let codes = ["network", "station", "location", "channel"].map(code);
    let codes = codes
        .iter()
        .all(Option::is_some)
        .then(|| codes.map(Option::unwrap_or_default).join("."));
    match (id, codes) {
        (Some(id), Some(codes)) => Some(format!("{codes}, {id}")),
        (id, codes) => id.or(codes),
    }
}

/// Declines members whose data would be converted to one unit: under "raise"
/// the planner has refused them.
pub(super) fn alike_units(plan: &Planned, members: &[Patch]) -> Result<()> {
    if plan.conflict != Conflict::Raise && !attrs::agree(members, "data_units") {
        let why = "its members state unlike data units, or some none, which would be converted";
        return Err(Error::unmerged(why));
    }
    Ok(())
}

/// A member as the assembler loads it (`_load_trimmed_patch`): cut to its
/// window where planning cut its row; declined where its labels would be
/// converted to the units its output is planned in (`_convert_coord`).
pub(super) fn trimmed(plan: &Planned, m: &Member, patch: &Patch) -> Result<Patch> {
    let dim = plan.dim.as_str();
    let coord = patch.coords().entry(dim).map(|e| &e.coord);
    let planned = m.units.as_deref().filter(|u| !u.is_empty());
    if let (Some(to), Some(own)) = (planned, coord.and_then(Coord::units))
        && !one_quantity(own, to)
    {
        let why = format!(
            "its members state {dim:?} in several units, {own:?} and {to:?}, which would be \
             converted to one"
        );
        return Err(Error::unmerged(why));
    }
    let labelled = coord.is_some_and(|c| c.shape().iter().product::<usize>() > 0);
    let Some((lo, hi)) = plan.window(m).filter(|_| labelled) else {
        return Ok(patch.clone());
    };
    let time = plan.time(m);
    let range = Range::new(end(lo, time), end(hi, time));
    patch.select(&[(dim, range.into())])
}

/// Whether two unit strings read as one quantity, as pint's `==` compares
/// the quantities dascore holds: the same text, or units the core's table
/// converts one to the other by a factor of one, with no offset, so `Hz`
/// is `1/s` but `km` is not `m`. Units it leaves to pint, or of other
/// dimensionalities, compare as text.
fn one_quantity(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    // the core reads units of magnitude one, so the factor alone decides;
    // units it reads alike need none
    match units::factors(Some(a), Some(b)) {
        Some(Some([mult, add, then])) => (mult.float() + add.float()) * then.float() == 1.0,
        Some(None) => true,
        None => false,
    }
}

/// A window's end as a range end: a time, a duration or a whole number for
/// ticks, a float for a number.
fn end(bound: Bound, time: Option<bool>) -> End {
    match bound {
        Bound::Num(x) => End::Float(x),
        Bound::Ticks(t) => match time {
            Some(true) => End::Time(t),
            Some(false) => End::Duration(t),
            None => End::Int(t),
        },
        Bound::Str(_) => unreachable!("the planner refuses chunking along text"),
    }
}

/// Members, in the order their coordinate runs, merged into one patch
/// (`merge_patches`) and put on output `output`'s grid: of one dtype; their
/// coordinates merged, their data joined in that order, their attrs
/// combined. Where they lie apart, `dim` is labelled by the grid's slice
/// at once rather than by their coordinates joined. The planner has
/// settled which members join: under "raise" none whose attrs differ, and
/// none whose data would be converted to other units.
fn merged(
    plan: &Planned,
    (output, regrid): (usize, &Regrid),
    members: Vec<Patch>,
) -> Result<Patch> {
    let dim = plan.dim.as_str();
    let dtype = members[0].dtype();
    if let Some(other) = members.iter().find(|p| p.dtype() != dtype) {
        let why = format!(
            "its members hold data of {} and {}, which would be promoted",
            dtype.name(),
            other.dtype().name()
        );
        return Err(Error::unmerged(why));
    }
    alike_units(plan, &members)?;
    let axis = members[0].coords().axis(dim)?;
    let order = data_order(&members, dim, plan.descends(output))?;
    let mut offsets = vec![0; members.len()];
    let mut offset = 0;
    for &k in &order {
        offsets[k] = offset;
        offset += members[k].shape()[axis];
    }
    let parts: Vec<&Data> = order.iter().map(|&k| members[k].data()).collect();
    let data = Data::joined(&parts, axis)?;
    let stretched = grid::stretched(plan, output, &members, &order)?;
    let on_grid = stretched.as_ref().map(|(coord, _)| coord);
    let coords = merged_coords(plan, &members, &order, on_grid)?;
    let held: Vec<&Attrs> = members.iter().map(Patch::attrs).collect();
    let attrs = attrs::combined(&held, dim, &offsets, plan.conflict)?;
    match stretched {
        Some((coord, moved)) => {
            let regrid = moved.then_some((&coord, regrid));
            grid::on_grid(data, coords, attrs, dim, regrid)
        }
        None => grid::placed(plan, output, Patch::new(data, coords, attrs)?, regrid),
    }
}

/// The order members' data join in (`_order`): by their first label along
/// `dim`, from the top where any runs down or the output's grid descends;
/// ties keep their order.
fn data_order(members: &[Patch], dim: &str, descends: bool) -> Result<Vec<usize>> {
    let mut minima = vec![];
    let mut down = descends;
    for p in members {
        let Coord::Numeric(c) = p.coords().coord(dim)? else {
            unreachable!("the planner refuses chunking along text")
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

/// The members' coordinates merged along the plan's dimension
/// (`merge_coord_managers`), in the first member's order: its own joined
/// (`concat_coords`), those riding it joined as their labels in the data's
/// `order`, and each other one carried where the members hold it alike.
/// One they do not is settled by the plan's `conflict`: refused, left out,
/// or the first member's kept; a dimension is refused whatever it says.
/// Under "raise" one not every member holds on the same dimensions is left
/// out. Where the dimension is labelled `on_grid`, its cell edges are left
/// out, as a grid's update drops them (`_update_grid`).
fn merged_coords(
    plan: &Planned,
    members: &[Patch],
    order: &[usize],
    on_grid: Option<&Arc<NumericCoord>>,
) -> Result<CoordManager> {
    let dim = plan.dim.as_str();
    let keep_first = plan.conflict == Conflict::KeepFirst;
    let first = members[0].coords();
    let held = |p: &Patch, e: &Entry| {
        p.coords()
            .entry(&e.name)
            .filter(|o| o.dims == e.dims)
            .cloned()
    };
    let shared = |e: &Entry| members[1..].iter().all(|p| held(p, e).is_some());
    let edges = on_grid.and(first.cell_edges(dim)).filter(|names| {
        let both = |e: &&Entry| names.contains(&e.name);
        first.entries.iter().filter(both).all(shared)
    });
    let edges = edges.map_or(vec![], Vec::from);
    let off = |e: &Entry| e.dims.iter().all(|d| d != dim);
    let carried = (first.entries.iter())
        .filter(|e| !edges.contains(&e.name))
        .filter(|e| shared(e) || (keep_first && off(e) && !e.name.starts_with('_')));
    let mut inputs = vec![];
    for e in carried {
        let coord = match e.dims.iter().position(|d| d == dim) {
            Some(_) if e.name == dim => match on_grid {
                Some(grid) => Coord::Numeric(grid.clone()),
                None => joined(dim, members, order)?,
            },
            Some(axis) => ridden(e, axis, members, order)?,
            None => {
                let mut others = members[1..].iter();
                if !others.all(|p| held(p, e).is_some_and(|o| same(&o.coord, &e.coord))) {
                    let dimension = first.dims.contains(&e.name);
                    if dimension || plan.conflict == Conflict::Raise {
                        return Err(unequal(&e.name, dimension));
                    }
                    if !keep_first || e.name.starts_with('_') {
                        continue;
                    }
                }
                e.coord.clone()
            }
        };
        inputs.push(Input::of(&Entry { coord, ..e.clone() }));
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
/// turn (`concat_coords`); where it cannot join them, joined as their
/// labels in the data's `order`, as dascore then joins them. The planner
/// keeps members of other units apart, so theirs are one.
fn joined(dim: &str, members: &[Patch], order: &[usize]) -> Result<Coord> {
    if let Some(coord) = grid::ranged(dim, members)? {
        return Ok(Coord::Numeric(coord));
    }
    let entry = members[0]
        .coords()
        .entry(dim)
        .expect("members hold the dimension");
    ridden(entry, 0, members, order)
}

/// A coordinate along `dim`'s `axis` of its dimensions joined as the
/// members' labels in the data's `order`, which must all state one
/// quantity, as dascore compares their units, or all state none; in the
/// first's units.
pub(super) fn ridden(
    entry: &Entry,
    axis: usize,
    members: &[Patch],
    order: &[usize],
) -> Result<Coord> {
    let mut parts = vec![];
    for &k in order {
        parts.push(members[k].coords().coord(&entry.name)?);
    }
    let alike = |a: Option<&Arc<str>>, b: Option<&Arc<str>>| match (a, b) {
        (Some(a), Some(b)) => one_quantity(a, b),
        (a, b) => a == b,
    };
    let mut units: Vec<Option<&Arc<str>>> = vec![];
    for c in &parts {
        if !units.iter().any(|&u| alike(u, c.units())) {
            units.push(c.units());
        }
    }
    if let [one] = units[..] {
        return labels::joined(&entry.name, axis, &parts, one.cloned());
    }
    let shown: Vec<String> = (units.iter())
        .map(|u| u.map_or("None".to_string(), |u| format!("{u:?}")))
        .collect();
    let message = format!(
        "Cannot merge coordinates {}, they don't all share the same units. Units found are: \
         {{{}}}",
        entry.name,
        shown.join(", ")
    );
    Err(CoreError::text(Kind::CoordMerge, message).into())
}

/// Whether two coordinates are equal, as dascore's `==` compares them; a
/// pair it cannot compare is not.
pub(super) fn same(a: &Coord, b: &Coord) -> bool {
    match (a, b) {
        (Coord::Numeric(x), Coord::Numeric(y)) => {
            Arc::ptr_eq(x, y) || query::equal(x, y).unwrap_or(false)
        }
        (Coord::Text(x), Coord::Text(y)) => {
            let width = |c: &StringCoord| (c.store().dtype.clone(), c.store().big_endian);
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
            "Non merging coordinates {name} are not equal. Drop them first, or merge under the \
             conflict policy \"drop\"."
        ),
    };
    CoreError::text(Kind::CoordMerge, message).into()
}
