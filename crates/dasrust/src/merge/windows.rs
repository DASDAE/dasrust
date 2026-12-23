//! The windows a merge cuts its stretches into: the length, the overlap and
//! the partial windows of dascore's `chunk(<dim>=length, ...)`, read for the
//! core's planner.

use dasrust_core::coords::select::seconds;
use dasrust_core::error::{Arg, Error as CoreError, Kind, Result as CoreResult};
use dasrust_core::plan::chunk::{Length, PartInfo};
use dasrust_core::units::{self, num::Num as Number, registry::Reads};
use dasrust_core::values::Num;
use dasrust_core::values::text::{py_float, py_repr};

use super::Merge;
use crate::process::Amount;

/// What a merge was asked of its windows.
pub(crate) struct Windows {
    length: Amount,
    overlap: Option<Amount>,
    pub keep_partial: bool,
    pub align: bool,
    /// Whether an amount of units is among them, which each partition reads
    /// in its own.
    pub in_units: bool,
    /// Whether the length is a data size.
    pub data_size: bool,
}

/// Why an amount is no length here.
pub(crate) enum Unread {
    /// dascore's refusal.
    Refused(CoreError),
    /// Units the core leaves to pint.
    Pint(String),
}

impl From<CoreError> for Unread {
    fn from(error: CoreError) -> Unread {
        Unread::Refused(error)
    }
}

impl Windows {
    /// The windows of a merge along `dim`, None where it joins whole
    /// stretches; refused where dascore's `build_chunk_plan` refuses them.
    pub fn of(merge: &Merge, dim: &str) -> CoreResult<Option<Windows>> {
        let refused = |message: String| Err(CoreError::text(Kind::Parameter, message));
        let overlap = merge.overlap.as_ref();
        for (label, given) in [("chunk value", merge.length.as_ref()), ("overlap", overlap)] {
            let Some(amount) = given.filter(|a| a.parts().1.is_some()) else {
                continue;
            };
            if !amount.parts().0.float().is_finite() {
                let (dim, shown) = (py_repr(dim), amount.shown());
                return refused(format!(
                    "The {label} for {dim} must be finite, got {shown}."
                ));
            }
        }
        let Some(length) = merge.length.as_ref().filter(|l| !bare_nan(l)) else {
            let asked = overlap.is_some_and(|o| o.parts().0.float() != 0.0);
            if merge.keep_partial || asked {
                return refused(
                    "When chunk value is None (ie chunking is used for merging) keep_partial \
                     and overlap are not supported."
                        .into(),
                );
            }
            if merge.align {
                return refused("align needs the length of the windows it places.".into());
            }
            return Ok(None);
        };
        if length.parts().0.float() <= 0.0 {
            return refused("Chunk value must be greater than 0.".into());
        }
        let in_units = |amount: &Amount| amount.parts().1.is_some();
        Ok(Some(Windows {
            length: length.clone(),
            overlap: overlap.cloned(),
            keep_partial: merge.keep_partial,
            align: merge.align,
            in_units: in_units(length) || overlap.is_some_and(in_units),
            data_size: length.parts().1.is_some_and(is_data_size),
        }))
    }

    /// The length and the overlap in one partition's units along `dim`.
    pub fn lengths(
        &self,
        dim: &str,
        part: &PartInfo<'_>,
    ) -> Result<(Length, Option<Length>), Unread> {
        let overlap = self.overlap.as_ref().map(|o| length(o, dim, part));
        Ok((length(&self.length, dim, part)?, overlap.transpose()?))
    }

    /// A refusal that names the length asked for, as it was given or in
    /// seconds, with it filled in.
    pub fn named(&self, mut error: CoreError) -> CoreError {
        for arg in &mut error.args {
            match arg {
                Arg::Input(0) => *arg = Arg::Str(self.length.shown()),
                Arg::Input(_) => *arg = Arg::Str(py_float(in_seconds(&self.length))),
                _ => {}
            }
        }
        error
    }
}

/// Whether an amount is a NaN of no units, which dascore reads as none.
fn bare_nan(amount: &Amount) -> bool {
    amount.parts().1.is_none() && amount.is_nan()
}

/// An amount of time in seconds, or a plain number, which is one of seconds.
fn in_seconds(amount: &Amount) -> f64 {
    let (number, text) = amount.parts();
    let scale = text.and_then(|text| scaled(number, text, "s"));
    scale.unwrap_or(number.float())
}

/// Whether units are those of data: bytes, bits and their multiples.
fn is_data_size(text: &str) -> bool {
    let base = units::simplest(Some(text), &mut Reads::default());
    base.flatten().as_deref() == Some("bit")
}

/// A length of units, whose text may hold a number too (`2 s`), as a number
/// of others, one's offset of no account (20 degC are 36 degF); None where
/// they are not of one dimension.
fn scaled(number: Number, from: &str, to: &str) -> Option<f64> {
    let mut reads = Reads::default();
    let (number, from) = units::times(number, from, &mut reads)?;
    Some(match units::factors(Some(&from), Some(to), &mut reads)? {
        None => number.float(),
        Some([mult, _, then]) => number.float() * mult.float() * then.float(),
    })
}

/// A length or an overlap as the planner takes it: nanoseconds along times,
/// where a plain number is one of seconds; a number of the dimension's units
/// along others; a data size in bytes.
fn length(amount: &Amount, dim: &str, part: &PartInfo<'_>) -> Result<Length, Unread> {
    let ticks = |number: Num| -> CoreResult<Length> {
        let Num::Time(ns, _) = seconds(number)? else {
            unreachable!("seconds are read as a duration")
        };
        Ok(Length::Num(Num::i64(ns)))
    };
    let (number, text) = amount.parts();
    let Some(text) = text else {
        return Ok(match part.kind.is_time() {
            true => ticks(number.into())?,
            false => Length::Num(number.into()),
        });
    };
    if is_data_size(text) {
        let bytes = scaled(number, text, "byte").expect("a data size is one of bytes");
        return Ok(Length::Bytes(bytes));
    }
    let (named, shown) = (py_repr(dim), amount.shown());
    let of_kind = |kind, why: String| {
        let message = format!("Cannot chunk {named} by {shown}: {why}");
        Unread::Refused(CoreError::text(kind, message))
    };
    let refused = |why| of_kind(Kind::Unit, why);
    let Some(base) = units::simplest(Some(text), &mut Reads::default()) else {
        return Err(Unread::Pint(format!(
            "a length in {text:?}, which pint reads"
        )));
    };
    if base.is_none() || scaled(number, text, "dimensionless").is_some() {
        return Err(refused(
            "a dimensionless quantity has no meaning as a length. Use a data size (eg '25 MB') \
             or the coordinate's units."
                .into(),
        ));
    }
    if part.kind.is_time() {
        let seconds = scaled(number, text, "s").ok_or_else(|| {
            refused("the coordinate is time-like, so the value must have units of time.".into())
        })?;
        return ticks(Num::f64(seconds)).map_err(|_| {
            let why = "it is too large to express as a time.";
            of_kind(Kind::Parameter, why.into())
        });
    }
    let Some(own) = part.units.filter(|own| !own.is_empty()) else {
        return Err(refused(
            "the coordinate has no units, so a unit-bearing length is ambiguous.".into(),
        ));
    };
    let length = scaled(number, text, own).ok_or_else(|| {
        refused(format!(
            "incompatible with the coordinate's units of {own}."
        ))
    })?;
    Ok(Length::Num(Num::f64(length)))
}
