//! What the methods that work a lane at a time share: the engine's
//! operations along an axis, whatever the samples hold, and amounts along
//! a dimension as the engine reads them.

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query;
use dasrust_core::coords::select::{Bound, seconds};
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

/// The number of an amount in percent.
pub(super) fn percent(amount: &Amount) -> Option<f64> {
    let (number, units) = amount.parts();
    let percent = units::matched(Some(units?), Some("percent"), &mut Reads::default());
    (percent == Some(true)).then(|| number.float())
}

/// An amount along a coordinate as a number of its units.
pub(super) fn converted(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<Number> {
    let (number, units) = amount.parts();
    let Some(text) = units else {
        return Ok(number);
    };
    let held = coord.units.as_deref();
    let read = bounds::converted((number, text), held, &mut Reads::default());
    let read = read.ok_or_else(|| Error::NeedsDascore {
        why: format!("the units of an amount along {dim} are pint's to read"),
    });
    Ok(read??)
}

/// An amount along a coordinate as the engine reads one counted from its
/// ends: in its units, a duration in nanoseconds along times, or a percent
/// of its span (`_get_compatible_value`, `relative=True`).
pub(super) fn bound(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<Bound> {
    if let Some(percent) = percent(amount) {
        return Ok(Bound::Percent(percent));
    }
    Ok(match Num::from(converted(coord, dim, amount)?) {
        number if number.is_null() => Bound::Open,
        number if coord.is_time() => Bound::Value(seconds(number)?),
        number => Bound::Value(number),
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

/// The samples an amount spans along a dimension, rounded away from zero
/// (`get_sample_count`).
pub(super) fn samples(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<i128> {
    Ok(query::sample_count(
        coord,
        bound(coord, dim, amount)?,
        false,
    )?)
}
