//! Seams: where a coordinate's labels break (`get_discontinuities`), and
//! its segments as run records.

use crate::coords::build::{diffs, median};
use crate::coords::error::Result;
use crate::coords::numeric::{NumericCoord, nan_extreme};
use crate::coords::run::Run;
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
        let mut rows = vec![];
        for (i, d) in spacing.nums().enumerate() {
            if !d.num_eq(expected) {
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

/// The median spacing magnitude, signed with the labels' direction
/// (`_expected_spacing`).
fn expected_spacing(spacing: &Column, sorted: bool) -> Num {
    let out = match spacing {
        Column::Time(v, t) => {
            let mut magnitudes: Vec<i64> = v.iter().map(|x| x.abs()).collect();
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
        Column::Float(v, FloatTy::F32) => {
            let magnitudes: Vec<f64> = v.iter().map(|x| x.abs()).collect();
            Num::Float(median_f32(&magnitudes), FloatTy::F32)
        }
        other => {
            let magnitudes: Vec<f64> = other.nums().map(|x| x.as_f64().abs()).collect();
            Num::f64(median(&magnitudes))
        }
    };
    if sorted { out } else { -out }
}

/// `np.median` of float32 values: the middle two averaged in float32.
fn median_f32(values: &[f64]) -> f64 {
    let mut v: Vec<f32> = values.iter().map(|x| *x as f32).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let out = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    out as f64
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
            nan_extreme(&ends, false),
            nan_extreme(&ends, true),
            step,
        ));
    }
    Ok(out)
}
