//! An output on its stretch's grid (`on_stretch_grid`): the planner fits
//! one grid to each stretch of joined members and gives each output its
//! slice, which labels the output's dimension in place of its members'.
//! Where that moves a label, the grid joins the data id (`_regridded`).

use std::sync::{Arc, OnceLock};

use dasrust_core::assemble::Planned;
use dasrust_core::coords::Coord;
use dasrust_core::coords::build::labelled;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::float_grid::FloatGrid;
use dasrust_core::coords::index::{self, Span};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::request::{Item, Items, concat_items};
use dasrust_core::coords::run::Run;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::{CoordManager, reshape};
use dasrust_core::plan::output::Stretch;
use dasrust_core::pool;
use dasrust_core::values::ids::Json;
use dasrust_core::values::{Column, CoordDType, DType, Num, TimeTy};

use crate::attrs::{Attrs, Value};
use crate::coords::MAX_INDEX_RUNS;
use crate::data::Data;
use crate::error::{Error, Result};
use crate::ids;
use crate::patch::Patch;

/// Labels hashed and compared a block at a time (`_label_blocks`), so no
/// grid is spelled out whole.
const BLOCK: usize = 1 << 18;

/// Output `output`, its dimension labelled by its slice of its stretch's
/// grid, or by one list of its labels where they lie on none; as it is
/// where its stretch keeps its one member's own labels, or where the slice
/// is not its samples' length, as where planning numbered samples a
/// member's cut envelope spans but its labels do not hold.
pub(crate) fn placed(
    plan: &Planned,
    output: usize,
    patch: Patch,
    regrid: &Regrid,
) -> Result<Patch> {
    let dim = plan.dim.as_str();
    let Some(Coord::Numeric(current)) = patch.coords().entry(dim).map(|e| &e.coord) else {
        return Ok(patch);
    };
    let units = current.units.clone();
    let coord = match &plan.stretches[output] {
        None => return Ok(patch),
        Some(Stretch::Labels) if current.runs_count() > 1 => {
            match labelled(current.labels()?, units, MAX_INDEX_RUNS)? {
                Coord::Numeric(c) => c,
                Coord::Text(_) => unreachable!("numbers read as numbers"),
            }
        }
        Some(Stretch::Labels) => return Ok(patch),
        Some(_) => sliced(plan, output, &current.dtype, units)?.expect("a stretch of a grid"),
    };
    if coord.len()? != current.len()? {
        return Ok(patch);
    }
    let moved = !same_labels(&coord, current)?;
    let coords = Arc::new(patch.coords().clone());
    let edges = coords.cell_edges(dim).map_or(vec![], Vec::from);
    let (coords, _) = reshape::drop_coords(&coords, &edges)?;
    let coords = reshape::replaced(&coords, vec![(dim.into(), Coord::Numeric(coord.clone()))])?;
    let (data, attrs) = (patch.data().clone(), patch.attrs().clone());
    let regrid = moved.then_some((&coord, regrid));
    on_grid(data, Arc::unwrap_or_clone(coords), attrs, dim, regrid)
}

/// Output `output`'s slice of its stretch's grid, made from the stretch
/// rather than from its members' labels joined, and whether it moves any
/// of theirs: None where the stretch holds no grid or not their samples'
/// length (`placed`), or where its members, in their data `order`, are not
/// of one dtype and apart along `dim`, whose labels joined are then not
/// simply each member's in turn.
pub(crate) fn stretched(
    plan: &Planned,
    output: usize,
    members: &[Patch],
    order: &[usize],
) -> Result<Option<(Arc<NumericCoord>, bool)>> {
    let dim = plan.dim.as_str();
    let mut held = vec![];
    for &k in order {
        match members[k].coords().coord(dim)? {
            Coord::Numeric(c) => held.push(c),
            Coord::Text(_) => unreachable!("the planner refuses chunking along text"),
        }
    }
    let first = held[0];
    if held.iter().any(|c| c.dtype != first.dtype) || !apart(&held)? {
        return Ok(None);
    }
    let Some(grid) = sliced(plan, output, &first.dtype, first.units.clone())? else {
        return Ok(None);
    };
    let mut total = 0;
    for c in &held {
        total += c.len()?;
    }
    if total != grid.len()? {
        return Ok(None);
    }
    if held
        .iter()
        .any(|c| c.runs().iter().any(|r| matches!(r, Run::Float(_))))
        && let Some(joined) = ranged(dim, members)?
    {
        let moved = !same_labels(&grid, &joined)?;
        return Ok(Some((grid, moved)));
    }
    let (mut at, mut moved) = (0, false);
    for c in held {
        let n = c.len()?;
        let span = Span {
            start: at as i64,
            stop: (at + n) as i64,
            step: 1,
        };
        moved = moved || !same_labels(&index::slice_runs(&grid, span)?, c)?;
        at += n;
    }
    Ok(Some((grid, moved)))
}

/// The members' coordinates along `dim` joined as ranges, in their order
/// (`concat_coords`), None where they do not line up as one. Float labels
/// are what the grid is compared with there: a range joined from the first
/// member's start labels each sample anew, a bit off a member's own labels.
/// Where they do not join, their labels are joined as each member's in
/// turn.
pub(crate) fn ranged(dim: &str, members: &[Patch]) -> Result<Option<Arc<NumericCoord>>> {
    let items = (members.iter())
        .map(|p| Ok(Item::Coord(p.coords().coord(dim)?.clone())))
        .collect::<Result<Vec<Item>>>()?;
    let items = Items {
        items,
        same_units: true,
    };
    match concat_items(items) {
        Ok(joined) => Ok(Some(joined)),
        Err(e) if e.kind == Kind::Coord => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Whether coordinates, in their data order, each hold labels, all past
/// the one before's along their direction.
fn apart(held: &[&Arc<NumericCoord>]) -> Result<bool> {
    let down = held[0].reverse_sorted()?;
    for pair in held.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.len()? == 0 || b.len()? == 0 {
            return Ok(false);
        }
        let past = match down {
            true => b.max()?.compare(a.min()?) == Some(std::cmp::Ordering::Less),
            false => b.min()?.compare(a.max()?) == Some(std::cmp::Ordering::Greater),
        };
        if !past {
            return Ok(false);
        }
    }
    Ok(true)
}

/// An output's regrid operation, worked out once whichever of its
/// assemblies reads it first.
pub(crate) type Regrid = Arc<OnceLock<String>>;

/// The patch of an output whose `dim` is labelled by its grid, with these
/// attrs; where the grid moved a label, given with it and the output's
/// `Regrid`, the grid joins their data id (`_regridded`) when the attrs are
/// first read, as nothing that reads its samples needs it. A time grid
/// nanoseconds cannot hold is refused at once, as dascore refuses it, and
/// one in units whose quantity only pint can say (`km/2`) is declined
/// where the id would hold it.
pub(crate) fn on_grid(
    data: Data,
    coords: CoordManager,
    attrs: Attrs,
    dim: &str,
    regrid: Option<(&Arc<NumericCoord>, &Regrid)>,
) -> Result<Patch> {
    let Some((grid, operation)) = regrid else {
        return Patch::new(data, coords, attrs);
    };
    held_in_ns(grid)?;
    let units = match grid.units.as_deref() {
        None => Json::Null,
        Some(units) => match ids::grid_quantity(units) {
            Some(quantity) => quantity,
            None if !identified(&attrs) => Json::Null,
            None => {
                let why = format!(
                    "its grid in {units:?} would join the data id as a quantity this crate \
                     cannot read"
                );
                return Err(Error::unmerged(why));
            }
        },
    };
    let (dim, grid, operation) = (dim.to_string(), grid.clone(), operation.clone());
    Patch::stamped(data, coords, move || {
        let operation = operation.get_or_init(|| {
            regrid_operation(&dim, &grid, units.clone())
                .expect("a grid whose ends nanoseconds hold")
        });
        ids::restamped(&attrs, |base| ids::derived(base, operation))
    })
}

/// Refuse a time grid whose labels nanoseconds cannot hold
/// (`_times_as_nanoseconds`): one run, so its ends tell.
fn held_in_ns(grid: &Arc<NumericCoord>) -> Result<()> {
    let DType::Time(ty) = grid.num_dtype() else {
        return Ok(());
    };
    let ns = DType::Time(TimeTy::ns(ty.delta));
    let n = grid.len()?;
    for at in [0, n.saturating_sub(1)].into_iter().filter(|_| n > 0) {
        if labels_in(grid, at, at + 1)?
            .try_cast(&ns)
            .ok()
            .flatten()
            .is_none()
        {
            return Err(past_ns());
        }
    }
    Ok(())
}

/// Output `output`'s slice of its stretch's grid in the members' `dtype`
/// and `units`, None where the stretch holds no grid.
fn sliced(
    plan: &Planned,
    output: usize,
    dtype: &CoordDType,
    units: Option<Arc<str>>,
) -> Result<Option<Arc<NumericCoord>>> {
    let (run, dtype) = match &plan.stretches[output] {
        Some(Stretch::Exact {
            grid, first, size, ..
        }) => exact(grid, (*first, *size), dtype, &plan.dim)?,
        Some(Stretch::Float {
            grid, first, size, ..
        }) => {
            let (origin, step) = (Num::f64(grid.origin), Num::f64(grid.step));
            let whole = FloatGrid::new(origin, step, grid.count, 0, None, 1)?;
            (Run::Float(whole.sliced(*first, 1, *size)?), dtype.clone())
        }
        _ => return Ok(None),
    };
    Ok(Some(Arc::new(NumericCoord::new(
        vec![run],
        Some(dtype),
        units,
        None,
    )?)))
}

/// An exact stretch's slice of `count` samples from `first`, in the
/// members' dtype; a time they count in a unit coarser than the plan's
/// nanoseconds keeps that unit where every label is whole in it, and
/// takes nanoseconds otherwise.
fn exact(
    grid: &ExactGrid,
    (first, count): (i64, i64),
    dtype: &CoordDType,
    dim: &str,
) -> Result<(Run, CoordDType)> {
    let sliced = Run::Exact(grid.sliced(first as i128, 1, count)?);
    let DType::Time(ty) = dtype.dtype else {
        return Ok((sliced, dtype.clone()));
    };
    let ns = TimeTy::ns(ty.delta);
    if ty == ns {
        return Ok((sliced, dtype.clone()));
    }
    let Some(per) = ty.tick_scale().map(i128::from) else {
        let why = format!(
            "its times along {dim:?} count {}, finer than a nanosecond",
            dtype.name()
        );
        return Err(Error::unmerged(why));
    };
    if grid.den != 1 || grid.origin % per != 0 || grid.num % per != 0 {
        let ns = CoordDType {
            dtype: DType::Time(ns),
            big_endian: false,
        };
        return Ok((sliced, ns));
    }
    let ticks = |t: i128, ty| Num::Time((t / per) as i64, ty);
    let (origin, step) = (ticks(grid.origin, ty), ticks(grid.num, ty.with_delta(true)));
    let own = FloatGrid::new(origin, step, grid.count, 0, None, 1)?;
    Ok((Run::Float(own.sliced(first, 1, count)?), dtype.clone()))
}

/// Whether two coordinates hold exactly the same labels in the same dtype
/// (`_same_labels`), compared a block at a time; a grid is made in its
/// members' units, so theirs are not compared.
fn same_labels(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> Result<bool> {
    if (&a.shape, &a.dtype) != (&b.shape, &b.dtype) {
        return Ok(false);
    }
    if let Some(same) = same_terms(a, b)? {
        return Ok(same);
    }
    if a.id()? == b.id()? {
        return Ok(true);
    }
    let n = a.len()?;
    for start in (0..n).step_by(BLOCK) {
        let stop = (start + BLOCK).min(n);
        if !labels_in(a, start, stop)?.array_equal(&labels_in(b, start, stop)?, false) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether two coordinates of one shape and dtype, each a single run,
/// label alike by their terms alone: they do where the terms are equal,
/// and do not where their first or second labels differ; None where only
/// the rest of their labels can tell.
fn same_terms(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> Result<Option<bool>> {
    let ([x], [y]) = (a.runs(), b.runs()) else {
        return Ok(None);
    };
    let equal = match (x, y) {
        (Run::Exact(x), Run::Exact(y)) => x == y,
        (Run::Float(x), Run::Float(y)) => {
            let terms = |g: &FloatGrid| (g.count, g.k0, g.stride, g.parent);
            x.origin.same(y.origin) && x.step.same(y.step) && terms(x) == terms(y)
        }
        _ => false,
    };
    if equal {
        return Ok(Some(true));
    }
    let n = a.len()?.min(2);
    match labels_in(a, 0, n)?.array_equal(&labels_in(b, 0, n)?, false) {
        true => Ok(None),
        false => Ok(Some(false)),
    }
}

/// A coordinate's labels from sample `start` to `stop`, made from its
/// runs' slices there, none of them cached.
fn labels_in(coord: &Arc<NumericCoord>, start: usize, stop: usize) -> Result<Column> {
    let span = Span {
        start: start as i64,
        stop: stop as i64,
        step: 1,
    };
    Ok(index::slice_runs(coord, span)?.labels()?.clone())
}

/// The id of labelling `dim` with this grid (`_regridded`): by the grid's
/// own id where its labels are whole steps apart, and by the labels where
/// they are not, as that id then tells which stretch the grid was cut from.
fn regrid_operation(dim: &str, grid: &Arc<NumericCoord>, units: Json) -> Result<String> {
    let labels = match grid.runs() {
        [Run::Exact(g)] if g.den == 1 => Json::str(grid.id()?),
        _ => Json::List(label_blocks(grid)?),
    };
    Ok(ids::regrid_operation(
        dim,
        (&grid.dtype.name(), units),
        labels,
    ))
}

/// A grid's labels, hashed a block at a time, times as nanoseconds whatever
/// unit they count (`_normalize_array`).
fn label_blocks(grid: &Arc<NumericCoord>) -> Result<Vec<Json>> {
    let hashed = match grid.num_dtype() {
        DType::Time(ty) => DType::Time(TimeTy::ns(ty.delta)),
        other => other.clone(),
    };
    let descr = hashed.descr(false);
    let n = grid.len()?;
    let starts: Vec<usize> = (0..n).step_by(BLOCK).collect();
    // each block is hashed apart, so the blocks are hashed on the pool
    let blocks = pool::each(starts.len(), |b| {
        let (start, stop) = (starts[b], (starts[b] + BLOCK).min(n));
        let labels = labels_in(grid, start, stop)?.try_cast(&hashed);
        let labels = labels.ok().flatten().ok_or_else(past_ns)?;
        Ok(ids::label_block(&descr, stop - start, &labels.to_bytes()))
    });
    blocks.into_iter().collect()
}

/// Whether attrs name their data, so an operation derives their id.
fn identified(attrs: &Attrs) -> bool {
    matches!(attrs.get("data_id"), Some(Value::Str(id)) if !id.is_empty())
}

/// `_times_as_nanoseconds`' refusal of times nanoseconds cannot hold.
fn past_ns() -> Error {
    let why = "Some times in the array cannot be represented in nanoseconds.";
    CoreError::text(Kind::Parameter, why).into()
}
