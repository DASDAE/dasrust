//! Indexing a coordinate by position (`__getitem__`): one label, a slice of
//! runs, or the samples at an array of positions.

use std::sync::Arc;

use crate::coords::blank::Blank;
use crate::coords::build::{
    self, Range, Snap, Step, diffs, grid_holds, past_grids, range_run, too_many_segments,
};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::coords::window::Window;
use crate::err;
use crate::error::{Error, Result};
use crate::values::{Column, CoordDType, Num, Store};

/// A Python `range`: `start, start + step, ...` short of `stop`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: i64,
    pub stop: i64,
    pub step: i64,
}

impl Span {
    pub fn len(&self) -> usize {
        let (start, stop, step) = (self.start as i128, self.stop as i128, self.step as i128);
        let n = if step > 0 {
            (stop - start + step - 1).div_euclid(step)
        } else {
            (start - stop - step - 1).div_euclid(-step)
        };
        n.max(0) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, i: usize) -> i64 {
        self.start + i as i64 * self.step
    }

    pub fn last(&self) -> i64 {
        self.get(self.len() - 1)
    }

    /// `range(length)[slice(start, stop, step)]`, as CPython adjusts a slice.
    pub fn of_slice(
        length: usize,
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    ) -> Result<Span> {
        let step = step.unwrap_or(1);
        if step == 0 {
            return Err(err!(Value, "slice step cannot be zero"));
        }
        let n = length as i64;
        let adjust = |value: Option<i64>, low: i64, high: i64, default: i64| match value {
            None => default,
            Some(v) if v < 0 => (v + n).max(low),
            Some(v) => v.min(high),
        };
        let (start, stop) = if step > 0 {
            (adjust(start, 0, n, 0), adjust(stop, 0, n, n))
        } else {
            (adjust(start, -1, n - 1, n - 1), adjust(stop, -1, n - 1, -1))
        };
        Ok(Span { start, stop, step })
    }
}

/// A slice as Python holds one, open ends None.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Slice {
    pub start: Option<i64>,
    pub stop: Option<i64>,
    pub step: Option<i64>,
}

impl Slice {
    pub const ALL: Slice = Slice {
        start: None,
        stop: None,
        step: None,
    };

    pub fn new(start: Option<i64>, stop: Option<i64>) -> Slice {
        Slice {
            start,
            stop,
            step: None,
        }
    }
}

/// The label at one position, as the numpy scalar it is.
pub fn label_at(coord: &NumericCoord, item: i128) -> Result<Num> {
    let n = coord.len()? as i128;
    if item >= n || item < -n {
        return Err(Error::new(
            crate::error::Kind::Index,
            "{} exceeds coord length of {}",
            vec![item.into(), crate::error::Arg::This],
        ));
    }
    Ok(coord.index_values(&[item as i64])?.get(0))
}

/// `coord[slice]` on a 1-D coordinate.
pub fn sliced(coord: &Arc<NumericCoord>, slice: Slice) -> Result<Arc<NumericCoord>> {
    let span = Span::of_slice(coord.len()?, slice.start, slice.stop, slice.step)?;
    if span.is_empty() {
        let dtype = coord.dtype.clone();
        return Ok(Arc::new(NumericCoord::blank(
            vec![0],
            None,
            None,
            None,
            coord.units.clone(),
            Some(dtype),
        )?));
    }
    slice_runs(coord, span)
}

/// The coordinate holding the samples a span of positions names.
pub fn slice_runs(coord: &Arc<NumericCoord>, span: Span) -> Result<Arc<NumericCoord>> {
    Ok(Arc::new(coord.with_runs(window_runs(coord, span)?, None)?))
}

/// The runs holding the samples a span of positions names, in order
/// (`_window_runs`).
fn window_runs(coord: &NumericCoord, span: Span) -> Result<Vec<Run>> {
    let offsets = coord.offsets();
    let (a, b) = if span.is_empty() {
        (0, -1)
    } else {
        (span.start, span.last())
    };
    let right = |x: i64| offsets.partition_point(|o| *o as i64 <= x);
    let lo = right(a.min(b)).saturating_sub(1);
    let hi = right(a.max(b));
    let mut out = vec![];
    for (run, offset) in coord.runs()[lo..hi].iter().zip(&offsets[lo..hi]) {
        let (first, count) = run_span(span, *offset as i64, run.len() as i64);
        if count == 0 {
            continue;
        }
        if (first, span.step, count) == (0, 1, run.len() as i64) {
            // an untouched run still states the break it was held apart by
            out.push(run.clone());
        } else if run.is_grid() {
            out.push(run.grid_sliced(first, span.step, count)?);
        } else if let Run::Labels(w) = run {
            let window = w.window(first, span.step, count);
            // a trimmed window may be the grid it is
            let labels = coord.run_labels(&Run::Labels(window.clone()), None);
            let grid = match labels {
                Ok(values) => promoted(&values, coord)?,
                Err(_) => None,
            };
            out.push(grid.unwrap_or(Run::Labels(window)));
        }
    }
    if span.step < 0 {
        out.reverse();
    }
    Ok(out)
}

/// The first sample and the count a span of positions takes from one run
/// (`_run_span`).
fn run_span(span: Span, offset: i64, length: i64) -> (i64, i64) {
    let step = span.step;
    let (low, high) = (offset - span.start, offset + length - span.start);
    let floor = |a: i64, b: i64| crate::values::exact::floor_div(a as i128, b as i128) as i64;
    let (first, stop) = if step > 0 {
        (-floor(-low, step), -floor(-high, step))
    } else {
        (floor(high, step) + 1, floor(low, step) + 1)
    };
    let (first, stop) = (first.max(0), stop.min(span.len() as i64));
    (span.start + first * step - offset, (stop - first).max(0))
}

/// The grid these labels are exactly, or None (`_promoted`): any two or
/// more labels with one nonzero spacing that a grid holds. Labels in years
/// or months stay labels: a grid's arithmetic cannot place bounds among
/// their uneven lengths. So do labels which need not subtract, as booleans.
pub fn promoted(values: &Column, coord: &NumericCoord) -> Result<Option<Run>> {
    let calendar = matches!(
        coord.dtype.dtype.num_ty(),
        Some(crate::values::NumTy::Time(t)) if crate::values::calendar::months(t).is_some()
    );
    let subtracts = "iufmM".contains(coord.dtype.dtype.kind());
    if values.len() < 2 || !subtracts || calendar || past_grids(values) {
        return Ok(None);
    }
    let spacing = diffs(values)?;
    let first = spacing.get(0);
    let unique = spacing
        .nums()
        .all(|d| d.num_eq(first) || (d.is_null() && first.is_null()));
    let zero = first.zero();
    if !unique || first.is_null() || first.num_eq(zero) {
        return Ok(None);
    }
    let range = Range::new(
        Some(values.get(0)),
        None,
        Some(Step::Num(first)),
        Some(vec![values.len()]),
    );
    let (grid, _) = range_run(&range)?;
    Ok(grid_holds(&grid, values, coord.num_dtype()).then_some(grid))
}

/// The samples at an array of positions (`_take`), or None where they are
/// no positions in a 1-D coordinate.
pub fn take(
    coord: &Arc<NumericCoord>,
    positions: &[i64],
    limit: usize,
) -> Result<Option<Arc<NumericCoord>>> {
    let n = coord.len()? as i64;
    if positions.is_empty() {
        return Ok(None);
    }
    let positions: Vec<i64> = positions
        .iter()
        .map(|i| if *i < 0 { i + n } else { *i })
        .collect();
    if positions.iter().any(|i| *i < 0 || *i >= n) {
        return Ok(None);
    }
    let steps = || positions.windows(2).map(|w| w[1] - w[0]);
    if let Some(first) = steps().next()
        && first != 0
        && steps().all(|d| d == first)
    {
        // positions one stride apart are that stride, as a slice states it
        let span = Span {
            start: positions[0],
            stop: positions[positions.len() - 1] + first.signum(),
            step: first,
        };
        return slice_runs(coord, span).map(Some);
    }
    let stride = if steps().all(|d| d > 0) {
        1
    } else if steps().all(|d| d < 0) {
        -1
    } else {
        0
    };
    let lone = coord.lone_window().is_some();
    if stride == 0 || coord.direction()? == 0 || lone {
        let values = coord.index_values(&positions)?;
        return relabel(coord, values, Snap::Exact, limit).map(Some);
    }
    let offsets = coord.offsets();
    let which: Vec<usize> = positions
        .iter()
        .map(|i| offsets.partition_point(|o| *o as i64 <= *i))
        .collect();
    let edges: Vec<usize> = steps()
        .enumerate()
        .filter(|&(k, d)| d != stride || which[k + 1] != which[k])
        .map(|(k, _)| k + 1)
        .collect();
    if too_many_segments(edges.len() + 1, limit) {
        let values = coord.index_values(&positions)?;
        let store = Arc::new(stored(&values, &coord.dtype));
        return Ok(Some(Arc::new(
            coord.with_runs(vec![Run::Labels(Window::whole(store))], None)?,
        )));
    }
    let mut runs = vec![];
    let bounds: Vec<usize> = std::iter::once(0)
        .chain(edges)
        .chain(std::iter::once(positions.len()))
        .collect();
    for pair in bounds.windows(2) {
        let (first, last) = (positions[pair[0]], positions[pair[1] - 1]);
        runs.extend(window_runs(
            coord,
            Span {
                start: first,
                stop: last + stride,
                step: stride,
            },
        )?);
    }
    Ok(Some(Arc::new(coord.with_runs(runs, None)?)))
}

/// Labels computed for a coordinate, stored in its dtype and byte order.
pub fn stored(values: &Column, dtype: &CoordDType) -> Store {
    stored_shaped(values, dtype, vec![values.len()])
}

/// Labels stored with a shape, as an N-d window's labels are.
pub fn stored_shaped(values: &Column, dtype: &CoordDType, shape: Vec<usize>) -> Store {
    let mut bytes = values.to_bytes();
    let width = values.dtype().itemsize();
    if dtype.big_endian && width > 1 {
        bytes.chunks_exact_mut(width).for_each(<[u8]>::reverse);
    }
    Store::new(values.dtype(), dtype.big_endian, shape, bytes)
}

/// `get_coord(data=values, units=coord.units, snap=...)` of labels computed
/// from a coordinate.
pub fn relabel(
    coord: &NumericCoord,
    values: Column,
    snap: Snap,
    limit: usize,
) -> Result<Arc<NumericCoord>> {
    let store = Arc::new(stored(&values, &coord.dtype));
    build::from_data(store, None, snap, coord.units.clone(), None, limit)
}

/// A blank indexed to a new shape, by a slice where one is given: itself
/// where every sample is kept in order (a one-sample blank either way),
/// else a blank of that shape, keeping the label of each end sample a 1-D
/// slice keeps, wherever it now sits.
pub fn blank_index(
    coord: &Arc<NumericCoord>,
    shape: Vec<usize>,
    slice: Option<Slice>,
) -> Result<Arc<NumericCoord>> {
    let blank = coord.blank_run().expect("a blank coordinate");
    if let Some(s) = slice
        && shape == coord.shape
        && (s.step.is_none_or(|x| x == 1) || coord.len()? == 1)
    {
        return Ok(coord.clone());
    }
    let (mut start, mut stop) = (None, None);
    if let Some(s) = slice
        && coord.ndim() == 1
        && shape[0] > 0
    {
        let n = coord.len()?;
        let kept = Span::of_slice(n, s.start, s.stop, s.step)?;
        let label = |i: i64| match i {
            0 => blank.start,
            i if i == n as i64 - 1 => blank.stop,
            _ => None,
        };
        (start, stop) = (label(kept.get(0)), label(kept.last()));
    }
    let run = Run::Blank(Blank::new(shape, start, stop));
    let out = NumericCoord::new(
        vec![run],
        Some(coord.dtype.clone()),
        coord.units.clone(),
        None,
    )?;
    Ok(Arc::new(out))
}

/// `coord.empty(axes)`: a blank of the dtype with those axes (or all) zeroed,
/// and no units; an axis counts from the end where negative.
pub fn empty(coord: &NumericCoord, axes: Option<&[i64]>) -> Result<Arc<NumericCoord>> {
    let shape = emptied_shape(&coord.shape, axes)?;
    let (units, dtype) = (coord.units.clone(), Some(coord.dtype.clone()));
    let out = NumericCoord::blank(shape, None, None, None, units, dtype)?;
    Ok(Arc::new(out))
}

/// A shape with these axes (or all) zeroed, refusing an axis it lacks.
pub fn emptied_shape(shape: &[usize], axes: Option<&[i64]>) -> Result<Vec<usize>> {
    let Some(axes) = axes else {
        return Ok(vec![0; shape.len()]);
    };
    let (ndim, mut out) = (shape.len() as i64, shape.to_vec());
    for &axis in axes {
        if !(-ndim..ndim).contains(&axis) {
            let msg = format!("Axis {axis} is not an axis of a {ndim}-D coordinate.");
            return Err(Error::coord(msg));
        }
        out[axis.rem_euclid(ndim) as usize] = 0;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_slice_as_python_does() {
        let span = |s, e, k| Span::of_slice(10, s, e, k).unwrap();
        assert_eq!(span(None, None, None).len(), 10);
        assert_eq!(
            span(Some(-3), None, None),
            Span {
                start: 7,
                stop: 10,
                step: 1
            }
        );
        assert_eq!(
            span(None, None, Some(-1)),
            Span {
                start: 9,
                stop: -1,
                step: -1
            }
        );
        assert_eq!(span(Some(8), Some(2), Some(-3)).len(), 2);
        // range(10)[8:2:-3][-1] is 5
        assert_eq!(span(Some(8), Some(2), Some(-3)).last(), 5);
        assert_eq!(span(Some(20), None, None).len(), 0);
        assert!(Span::of_slice(10, None, None, Some(0)).is_err());
    }

    #[test]
    fn run_spans_cover_their_runs() {
        // positions 1, 4, 7, 10, 13 against runs of lengths 5 and 10
        let span = Span {
            start: 1,
            stop: 14,
            step: 3,
        };
        assert_eq!(run_span(span, 0, 5), (1, 2));
        assert_eq!(run_span(span, 5, 10), (2, 3));
        let back = Span {
            start: 13,
            stop: -1,
            step: -3,
        };
        assert_eq!(run_span(back, 5, 10), (8, 3));
        assert_eq!(run_span(back, 0, 5), (4, 2));
        // positions 3, 1 in one run of four
        assert_eq!(
            run_span(
                Span {
                    start: 3,
                    stop: 0,
                    step: -2
                },
                0,
                4
            ),
            (3, 2)
        );
    }
}
