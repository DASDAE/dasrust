//! What the methods that work a lane at a time share: the engine's
//! operations along an axis, whatever the samples hold, and amounts along
//! a dimension as the engine reads them.

use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::query;
use dasrust_core::coords::select::{Bound, seconds};
use dasrust_core::kernels::missing;
use dasrust_core::kernels::ops::Along;
use dasrust_core::units::{self, bounds, num::Num as Number, registry::Reads};
use dasrust_core::values::Num;

use super::PLACED;
use super::amount::Amount;
use super::call::Call;
use super::units::pints_along;
use crate::attrs::Attrs;
use crate::data::{Data, dtype_of};
use crate::error::Result;
use crate::patch::Patch;

/// `op` run along an axis of the data, in the data's float.
pub(super) fn along(data: &Data, axis: usize, op: &Along) -> Result<Data> {
    let (dense, float) = data.floats()?;
    let out = missing::along(op, axis, &dense, float);
    Data::made(out.expect(PLACED), float)
}

impl Patch {
    /// The patch an operation on each lane of an axis makes of this one, its
    /// coordinates as they are.
    pub(super) fn along(
        &self,
        attrs: &Attrs,
        call: &Call,
        axis: usize,
        op: Along,
    ) -> Result<Patch> {
        let (coords, made) = (self.coords().clone(), dtype_of(self.data().float()?));
        self.processed(attrs, coords, call, made, move |data| {
            along(data, axis, &op)
        })
    }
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
    Ok(read.ok_or_else(|| pints_along("an amount", dim))??)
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

/// The samples an amount spans along a dimension, rounded away from zero
/// (`get_sample_count`).
pub(super) fn samples(coord: &NumericCoord, dim: &str, amount: &Amount) -> Result<i128> {
    Ok(query::sample_count(
        coord,
        bound(coord, dim, amount)?,
        false,
    )?)
}
