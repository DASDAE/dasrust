//! A coordinate's summary: the fields `CoordSummary` is built from.

use crate::coords::float_grid::FloatTerms;
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::seams::{Record, run_records};
use crate::error::Result;
use crate::values::{DType, Num};

pub struct Summary {
    pub min: Num,
    pub max: Num,
    /// One grid's step; None for anything else, and for an exact grid on a
    /// coarse time unit, whose labels floor a nanosecond grid.
    pub step: Option<Num>,
    pub len: usize,
    pub data_id: String,
    pub run_count: usize,
    /// Which way labels stating no step run: 1, -1, or 0 for neither; only
    /// for one dimension of more than one number or time.
    pub direction: Option<i64>,
    /// The segments, kept for more than one and at most `max_index_runs`.
    pub runs: Option<Vec<Record>>,
    /// `step_numerator`, `step_denominator`, `origin_offset` of an exact grid.
    pub terms: Option<(i128, i128, i128)>,
    /// A float grid's own terms (`_FLOAT_GRID_FIELDS`).
    pub float: Option<FloatTerms>,
}

/// The summary fields of a coordinate (`to_summary`).
pub fn summary(coord: &NumericCoord, limit: usize) -> Result<Summary> {
    let records = run_records(coord)?;
    let mut step = if coord.evenly_sampled() {
        coord.step
    } else {
        None
    };
    let (mut terms, mut float) = (None, None);
    match coord.grid() {
        Some(Run::Exact(_)) if coord.num_dtype().tick_scale() != Some(1) => step = None,
        Some(Run::Exact(g)) => terms = Some((g.num, g.den, g.phase)),
        Some(Run::Float(g)) => float = FloatTerms::of(g, coord.num_dtype()),
        _ => {}
    }
    let run_count = records.len();
    // a grid states no step only on a coarse time unit
    let direction = if (coord.grid().is_none() || step.is_none())
        && !coord.is_blank()
        && coord.ndim() == 1
        && coord.size() > 1
        && matches!(
            coord.num_dtype(),
            DType::Int(_) | DType::Float(_) | DType::Time(_)
        ) {
        Some(i64::from(coord.direction()?))
    } else {
        None
    };
    Ok(Summary {
        min: coord.min()?,
        max: coord.max()?,
        step,
        len: coord.shape.first().copied().unwrap_or(1),
        data_id: coord.data_id()?,
        run_count,
        direction,
        runs: (1 < run_count && run_count <= limit).then_some(records),
        terms,
        float,
    })
}
