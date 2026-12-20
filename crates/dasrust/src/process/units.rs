//! The data units an operation along dimensions leaves.

use dasrust_core::units::{joined, registry::Reads};

use crate::attrs::{Attrs, Value};
use crate::error::{Error, Result};
use crate::patch::Patch;

/// What the core leaves to pint.
pub(super) fn pints(units: &str) -> Error {
    Error::NeedsDascore {
        why: format!("the units {units} are pint's to read"),
    }
}

/// What the core leaves to pint of `what` given along a dimension.
pub(super) fn pints_along(what: &str, dim: &str) -> Error {
    Error::NeedsDascore {
        why: format!("the units of {what} along {dim} are pint's to read"),
    }
}

/// The attrs with their data units, where they have any, over others or
/// times them.
pub(super) fn with_units(attrs: &Attrs, over: bool, others: &[&str]) -> Result<Attrs> {
    match attrs.get("data_units") {
        Some(Value::Str(held)) if !held.is_empty() && !others.is_empty() => {
            let made = joined(held, over, others, &mut Reads::default());
            let made = made.ok_or_else(|| pints(held))?;
            Ok(attrs.restated("data_units", made.into()))
        }
        _ => Ok(attrs.clone()),
    }
}

impl Patch {
    /// The attrs with the data units over those of dimensions, or times
    /// them (`_get_data_units_from_dims`).
    pub(super) fn attrs_along<'a>(
        &self,
        dims: impl Iterator<Item = &'a String>,
        over: bool,
    ) -> Result<Attrs> {
        let mut units = vec![];
        for dim in dims {
            units.extend(self.coords().coord(dim)?.units());
        }
        let units: Vec<&str> = units.iter().map(|units| &***units).collect();
        with_units(self.attrs(), over, &units)
    }
}
