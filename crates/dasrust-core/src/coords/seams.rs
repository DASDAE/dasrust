//! Seams: where a coordinate's labels break (`get_discontinuities`), and
//! its segments as run records.

use crate::coords::build::{diffs, float_allowance, median};
use crate::coords::numeric::NumericCoord;
use crate::coords::run::Run;
use crate::error::Result;
use crate::values::{Column, FloatTy, Num};

/// One discontinuity: the first index after it, the labels either side,
/// and the spacing the run before expects (None where it states none).
pub type Seam = (i64, Num, Num, Option<Num>);

/// Every discontinuity (`_seams`): spacings off the median of one list of
/// labels, or each boundary between runs.
pub fn seams(coord: &NumericCoord) -> Result<Vec<Seam>> {
    if coord.direction()? == 0 || coord.ndim() != 1 {
        return Ok(vec![]);
    }
    if let [run] = coord.runs() {
        if run.is_grid() || coord.len()? < 2 {
            return Ok(vec![]);
        }
        let values = coord.labels()?;
        let spacing = diffs(values)?;
        let expected = expected_spacing(&spacing, coord.sorted()?);
        let off = spacing_off(values, expected);
        let mut rows = vec![];
        for (i, d) in spacing.nums().enumerate() {
            if off(d) {
                rows.push((
                    i as i64 + 1,
                    values.get(i),
                    values.get(i + 1),
                    Some(expected),
                ));
            }
        }
        return Ok(rows);
    }
    let offsets = coord.offsets();
    let mut rows = vec![];
    for (pair, offset) in coord.runs().windows(2).zip(&offsets[1..]) {
        let (prev, next) = (&pair[0], &pair[1]);
        let before = coord
            .run_labels(prev, Some(&[prev.len() as i64 - 1]))?
            .get(0);
        let after = coord.run_labels(next, Some(&[0]))?.get(0);
        rows.push((*offset as i64, before, after, run_step(coord, prev)?));
    }
    Ok(rows)
}

/// Whether a spacing is off the expected one: within float rounding of it
/// for float labels (`_float_allowance`), exactly for any other.
fn spacing_off(values: &Column, expected: Num) -> impl Fn(Num) -> bool {
    let want = expected.as_f64();
    let allowance = match values {
        Column::F32(_) | Column::F64(_) => Some(float_allowance(values, want, None)),
        _ => None,
    };
    let single = matches!(values, Column::F32(_));
    move |d: Num| match allowance {
        // the difference taken in the labels' own width
        Some(a) if single => ((d.as_f64() as f32 - want as f32).abs() as f64) > a,
        Some(a) => (d.as_f64() - want).abs() > a,
        None => !d.num_eq(expected),
    }
}

/// The median spacing magnitude, signed with the labels' direction
/// (`_expected_spacing`).
fn expected_spacing(spacing: &Column, sorted: bool) -> Num {
    let out = match spacing {
        Column::Time(v, t) => {
            let mut magnitudes: Vec<i64> = v.iter().map(i64::abs).collect();
            magnitudes.sort();
            let n = magnitudes.len();
            let mid = if n % 2 == 1 {
                magnitudes[n / 2]
            } else {
                // numpy averages the middle two, truncating as a mean does
                ((magnitudes[n / 2 - 1] as i128 + magnitudes[n / 2] as i128) / 2) as i64
            };
            Num::Time(mid, *t)
        }
        Column::F32(v) => {
            let magnitudes: Vec<f32> = v.iter().map(f32::abs).collect();
            Num::Float(median_f32(magnitudes).into(), FloatTy::F32)
        }
        other => {
            let magnitudes: Vec<f64> = other.nums().map(|x| x.as_f64().abs()).collect();
            Num::f64(median(&magnitudes))
        }
    };
    if sorted { out } else { -out }
}

/// `np.median` of float32 values: the middle two averaged in float32.
fn median_f32(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// The spacing a run expects after itself, or None (`_run_step`).
fn run_step(coord: &NumericCoord, run: &Run) -> Result<Option<Num>> {
    if run.is_grid() {
        return Ok(Some(run.grid_step(coord.num_dtype())?));
    }
    if run.len() > 1 {
        let values = coord.run_labels(run, Some(&[-2, -1]))?;
        return Ok(Some((values.get(1) - values.get(0))?));
    }
    Ok(None)
}

/// One segment as a spool index stores it.
pub type Record = (usize, Num, Num, Option<Num>);

/// Each segment as a run record (`_run_records`).
pub fn run_records(coord: &NumericCoord) -> Result<Vec<Record>> {
    if coord.is_blank() || coord.ndim() != 1 || coord.len()? == 0 {
        let count = coord.shape.first().copied().unwrap_or(1);
        return Ok(vec![(count, coord.min()?, coord.max()?, None)]);
    }
    if let [run] = coord.runs() {
        let step = if run.is_grid() {
            Some(run.grid_step(coord.num_dtype())?)
        } else {
            None
        };
        return Ok(vec![(run.len(), coord.min()?, coord.max()?, step)]);
    }
    let mut out = vec![];
    for run in coord.runs() {
        let (ends, step) = if run.is_grid() {
            (
                run.grid_labels(&[0, run.len() as i64 - 1], coord.num_dtype())?,
                Some(run.grid_step(coord.num_dtype())?),
            )
        } else {
            (coord.run_labels(run, None)?, None)
        };
        out.push((
            run.len(),
            ends.nan_extreme(false),
            ends.nan_extreme(true),
            step,
        ));
    }
    Ok(out)
}
