//! What the methods that work a lane at a time share: the engine's
//! operations along an axis, whatever the samples hold, and amounts along
//! a dimension as the engine reads them.

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query;
use dasrust_core::coords::select::Bound;
use dasrust_core::error::Kind;
use dasrust_core::kernels::missing;
use dasrust_core::kernels::ops::Along;
use dasrust_core::units::{self, bounds, num::Num as Number, registry::Reads};
use dasrust_core::values::Num;

use super::amount::Amount;
use super::{PLACED, refused};
use crate::data::Data;
use crate::error::{Error, Result};

/// `op` run along an axis of the data, in the data's float.
pub(super) fn along(data: &Data, axis: usize, op: &Along) -> Result<Data> {
    let (dense, float) = data.floats()?;
    let out = missing::along(op, axis, &dense, float);
    Data::made(out.expect(PLACED), float)
}

/// An amount along a coordinate as the engine reads one counted from its
/// ends: in its units, a duration in nanoseconds along times, or a percent
/// of its span (`_get_compatible_value`, `relative=True`).
pub(super) fn bound(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<Bound> {
    let (number, units) = amount.parts();
    let mut reads = Reads::default();
    let number = match units {
        None => number,
        Some(text) if units::matched(Some(text), Some("percent"), &mut reads) == Some(true) => {
            return Ok(Bound::Percent(number.float()));
        }
        Some(text) => bounds::converted((number, text), coord.units.as_deref(), &mut reads)
            .ok_or_else(|| Error::NeedsDascore {
                why: format!("the units of an amount along {dim} are pint's to read"),
            })??,
    };
    let seconds = number.float();
    Ok(match number {
        _ if seconds.is_nan() => Bound::Open,
        _ if coord.is_time() => Bound::Value(Num::ns(nanoseconds(number)?, true)),
        Number::Int(n) => Bound::Value(Num::PyInt(n)),
        Number::Float(x) => Bound::Value(Num::PyFloat(x)),
    })
}

/// A number as Python's `int` cuts it, refused as it refuses one.
pub(super) fn whole(x: f64) -> Result<i128> {
    match x {
        x if x.is_nan() => Err(refused(Kind::Value, "cannot convert float NaN to integer")),
        x if x.is_infinite() => {
            let message = "cannot convert float infinity to integer";
            Err(refused(Kind::Overflow, message))
        }
        x => Ok(x as i128),
    }
}

/// A number of seconds as whole nanoseconds (`_seconds_to_ns`).
pub(super) fn nanoseconds(seconds: Number) -> Result<i64> {
    let ns = (seconds.float() * 1e9).round_ties_even();
    if ns.abs() >= 2f64.powi(63) {
        let message = format!("{} seconds is past int64 nanoseconds.", seconds.repr());
        return Err(refused(Kind::Overflow, message));
    }
    Ok(ns as i64)
}

/// The samples an amount spans along a dimension, rounded away from zero
/// (`get_sample_count`).
pub(super) fn samples(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<i128> {
    Ok(query::sample_count(
        coord,
        bound(coord, dim, amount)?,
        false,
    )?)
}
