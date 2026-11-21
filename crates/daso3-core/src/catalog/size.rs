//! What reading a relation's arrays takes, in bytes, as dascore's
//! `Spool.load` estimates it before reading anything.

use arrow_array::Array;

use crate::relation::{Bounds, Relation};
use crate::values::DType;

/// A row's samples along one dimension, from its envelope: `(max - min) /
/// |step|`, rounded half to even, plus one; NaN where it cannot be told.
fn dim_count(rel: &Relation, dim: &str, i: usize) -> f64 {
    let Some(col) = rel.coords_named(dim).find(|c| c.held(i)) else {
        return f64::NAN;
    };
    let ratio = match (&col.lo, &col.hi, &col.step) {
        (Bounds::Num(lo), Bounds::Num(hi), Bounds::Num(step)) if step.is_valid(i) => {
            (hi.value(i) - lo.value(i)) / step.value(i).abs()
        }
        (Bounds::Ticks(lo), Bounds::Ticks(hi), Bounds::Ticks(step)) if step.is_valid(i) => {
            (hi.value(i) - lo.value(i)) as f64 / (step.value(i) as f64).abs()
        }
        _ => return f64::NAN,
    };
    let count = ratio.round_ties_even() + 1.0;
    if ratio.is_finite() && count > 0.0 {
        count
    } else {
        f64::NAN
    }
}

/// The bytes the rows' arrays take: a row stating its size counts it, one
/// a trim or a plan left without one is counted from its envelopes, and
/// one whose size cannot be told counts nothing. A live patch stating its
/// size is held in memory already, unless `lazy` says its array is not.
pub fn bytes_to_load(rel: &Relation, lazy: &dyn Fn(&str) -> bool) -> i64 {
    let r = &rel.rows;
    let mut total = 0.0;
    for i in 0..rel.len() {
        let known = r.data_size.is_valid(i) && !r.forgot.value(i);
        let samples = if known {
            let path = r.source_path.value(i);
            if path.starts_with("memorypatch://") && !lazy(path) {
                0.0
            } else {
                r.data_size.value(i) as f64
            }
        } else {
            let dims = if r.dims.is_valid(i) {
                r.dims.value(i)
            } else {
                ""
            };
            dims.split(',')
                .filter(|d| !d.is_empty())
                .map(|d| dim_count(rel, d, i))
                .product()
        };
        let itemsize = r
            .dtype
            .is_valid(i)
            .then(|| DType::named(r.dtype.value(i)))
            .flatten()
            .map_or(f64::NAN, |d| d.itemsize() as f64);
        let bytes = samples * itemsize;
        if !bytes.is_nan() {
            total += bytes;
        }
    }
    total as i64
}
