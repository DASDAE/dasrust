//! An output on its stretch's grid (`on_stretch_grid`): the planner fits
//! one grid to each stretch of joined members and gives each output its
//! slice, which labels the output's dimension in place of its members'.
//! Where that moves a label, the grid joins the data id (`_regridded`).

use std::sync::Arc;

use dasrust_core::assemble::Planned;
use dasrust_core::coords::Coord;
use dasrust_core::coords::build::labelled;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::float_grid::FloatGrid;
use dasrust_core::coords::index::{self, Span};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::run::Run;
use dasrust_core::error::{Error as CoreError, Kind};
use dasrust_core::manager::reshape;
use dasrust_core::plan::output::Stretch;
use dasrust_core::values::{Column, CoordDType, DType, Num, TimeTy};

use crate::coords::MAX_INDEX_RUNS;
use crate::error::{Error, Result};
use crate::ids;
use crate::patch::Patch;

/// Labels hashed and compared a block at a time (`_label_blocks`), so no
/// grid is spelled out whole.
const BLOCK: usize = 1 << 18;

/// Output `output`, its dimension labelled by its slice of its stretch's
/// grid, or by one list of its labels where they lie on none; as it is
/// where its stretch keeps its one member's own labels, or where the slice
/// is not its samples' length, which planning did not number.
pub(crate) fn placed(plan: &Planned, output: usize, patch: Patch) -> Result<Patch> {
    let dim = plan.dim.as_str();
    let Some(Coord::Numeric(current)) = patch.coords().entry(dim).map(|e| &e.coord) else {
        return Ok(patch);
    };
    let run = match &plan.stretches[output] {
        None => return Ok(patch),
        Some(Stretch::Labels) if current.runs_count() > 1 => None,
        Some(Stretch::Labels) => return Ok(patch),
        Some(Stretch::Exact {
            grid, first, size, ..
        }) => Some(exact(grid, (*first, *size), &current.dtype, dim)?),
        Some(Stretch::Float {
            grid, first, size, ..
        }) => {
            let (origin, step) = (Num::f64(grid.origin), Num::f64(grid.step));
            let whole = FloatGrid::new(origin, step, grid.count, 0, None, 1)?;
            Some((
                Run::Float(whole.sliced(*first, 1, *size)?),
                current.dtype.clone(),
            ))
        }
    };
    let coord = match run {
        Some((run, dtype)) => Arc::new(NumericCoord::new(
            vec![run],
            Some(dtype),
            current.units.clone(),
            None,
        )?),
        None => match labelled(current.labels()?, current.units.clone(), MAX_INDEX_RUNS)? {
            Coord::Numeric(c) => c,
            Coord::Text(_) => unreachable!("numbers read as numbers"),
        },
    };
    if coord.len()? != current.len()? {
        return Ok(patch);
    }
    let moved = !same_labels(&coord, current)?;
    let operation = match moved {
        true => Some(regrid_operation(dim, &coord)?),
        false => None,
    };
    let coords = Arc::new(patch.coords().clone());
    let edges = coords.cell_edges(dim).map_or(vec![], Vec::from);
    let (coords, _) = reshape::drop_coords(&coords, &edges)?;
    let coords = reshape::replaced(&coords, vec![(dim.into(), Coord::Numeric(coord))])?;
    let attrs = match operation {
        Some(op) => ids::restamped(patch.attrs(), |base| ids::derived(base, &op)),
        None => patch.attrs().clone(),
    };
    Patch::new(patch.data().clone(), Arc::unwrap_or_clone(coords), attrs)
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

/// Whether two coordinates hold exactly the same labels, dtype and units
/// (`_same_labels`), compared a run at a time.
fn same_labels(a: &Arc<NumericCoord>, b: &Arc<NumericCoord>) -> Result<bool> {
    if a.data_id()? == b.data_id()? {
        return Ok(true);
    }
    if (&a.shape, &a.dtype, &a.units) != (&b.shape, &b.dtype, &b.units) {
        return Ok(false);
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

/// The id of labelling `dim` with this grid (`_regridded`), its labels
/// hashed a block at a time, times as nanoseconds whatever unit they count
/// (`_normalize_array`).
fn regrid_operation(dim: &str, grid: &Arc<NumericCoord>) -> Result<String> {
    let hashed = match grid.num_dtype() {
        DType::Time(ty) => DType::Time(TimeTy::ns(ty.delta)),
        other => other.clone(),
    };
    let descr = hashed.descr(false);
    let n = grid.len()?;
    let mut blocks = vec![];
    for start in (0..n).step_by(BLOCK) {
        let stop = (start + BLOCK).min(n);
        let labels = labels_in(grid, start, stop)?.try_cast(&hashed);
        let labels = labels.ok().flatten().ok_or_else(past_ns)?;
        blocks.push(ids::label_block(&descr, stop - start, &labels.to_bytes()));
    }
    let shown = (grid.dtype.name(), grid.units.as_deref());
    Ok(ids::regrid_operation(dim, (&shown.0, shown.1), blocks))
}

/// `_times_as_nanoseconds`' refusal of times nanoseconds cannot hold.
fn past_ns() -> Error {
    let why = "Some times in the array cannot be represented in nanoseconds.";
    CoreError::text(Kind::Parameter, why).into()
}
