//! Converting a coordinate's units: each run converts in its own form, so
//! a seam is never erased. The bindings apply the conversion factors, as
//! dascore applies them; this module states what to convert and rebuilds.

use std::sync::Arc;

use crate::coords::blank::Blank;
use crate::coords::build::{Range, Step, frac_text, range_run};
use crate::coords::error::Result;
use crate::coords::index::stored_shaped;
use crate::coords::numeric::{CoordDType, NumericCoord};
use crate::coords::run::Run;
use crate::coords::window::Window;
use crate::err;
use crate::values::{Column, DType, Num};

/// What one run needs converted.
pub enum Piece {
    /// A blank's ends.
    Blank(Option<Num>, Option<Num>),
    /// Stored labels.
    Labels(Column),
    /// A grid's first label, step and count; the step converts as a
    /// difference (`convert(step) - convert(step * 0)`).
    Grid(Num, Num, i64),
}

/// The values to convert, run by run (`_converted_run`'s inputs).
pub fn plan(coord: &NumericCoord) -> Result<Vec<Piece>> {
    let dtype = coord.num_dtype();
    coord
        .runs()
        .iter()
        .map(|run| {
            Ok(match run {
                Run::Blank(b) => Piece::Blank(b.start, b.stop),
                Run::Labels(_) => Piece::Labels(coord.run_labels(run, None)?),
                Run::Exact(g) if g.den != 1 => {
                    let exact = frac_text(coord.step_exact().unwrap_or(g.step_ticks()));
                    let msg = "Cannot convert the units of an integer coordinate with a fractional step ({}); the result is not an integer grid.";
                    return Err(err!(Coord, msg, exact));
                }
                grid => Piece::Grid(grid.grid_labels(&[0], dtype)?.get(0), grid.grid_step(dtype)?, grid.len() as i64),
            })
        })
        .collect()
}

/// A run's converted values: a blank's ends, labels, or a grid's first
/// label and step.
pub enum Converted {
    Blank(Option<Num>, Option<Num>),
    Labels(Column),
    Grid(Num, Num),
}

/// The coordinate rebuilt from its converted runs, in `units`.
pub fn rebuild(
    coord: &NumericCoord,
    pieces: Vec<Converted>,
    units: Option<Arc<str>>,
    step: Option<Num>,
) -> Result<Arc<NumericCoord>> {
    let mut runs = vec![];
    let mut dtypes = vec![];
    for (piece, run) in pieces.into_iter().zip(coord.runs()) {
        match piece {
            Converted::Blank(start, stop) => {
                let Run::Blank(b) = run else {
                    unreachable!("a blank converts as a blank")
                };
                // a converted end can need a wider dtype, as an int in cm does in m
                let mut known = vec![coord.num_dtype().clone()];
                known.extend([start, stop].iter().flatten().map(|x| x.dtype()));
                dtypes.push(DType::promote_all(&known).unwrap_or(DType::F64));
                runs.push(Run::Blank(Blank::new(b.shape.clone(), start, stop)));
            }
            Converted::Labels(values) => {
                dtypes.push(values.dtype());
                let shape = match run {
                    Run::Labels(w) => w.shape(),
                    _ => vec![values.len()],
                };
                let store = stored_shaped(&values, &CoordDType::native(values.dtype()), shape);
                runs.push(Run::Labels(Window::whole(Arc::new(store))));
            }
            Converted::Grid(start, grid_step) => {
                let range = Range::new(
                    Some(start),
                    None,
                    Some(Step::Num(grid_step)),
                    Some(vec![run.len()]),
                );
                let (grid, dtype) = range_run(&range)?;
                dtypes.push(dtype);
                runs.push(grid);
            }
        }
    }
    let dtype = DType::promote_all(&dtypes).unwrap_or(DType::F64);
    let site = crate::coords::error::Site::Units;
    let out = NumericCoord::shown(
        site,
        true,
        runs,
        Some(CoordDType::native(dtype)),
        units,
        step,
    )?;
    Ok(Arc::new(out))
}
